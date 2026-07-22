# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Async Polarion client on top of ``polarion-rest-api-client``.

The generated library supplies the HTTP transport and typed request/response
models; this module layers back the operational safety Polarion needs and the
library omits: a single serialization lock, request pacing (<=3 req/s),
429/5xx exponential-backoff retry, a post-mutation write delay, byte-stream
size capping, and JSON:API error mapping to :mod:`polarion_mcp.core.exceptions`.

Tools call the generated ``asyncio_detailed`` endpoint functions with
``client.api`` (an ``AuthenticatedClient``) and hand the returned
``Response`` to :meth:`PolarionClient.unwrap`, which maps non-2xx to the
right ``PolarionError`` subclass and returns the typed ``parsed`` model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final, TypeVar

import httpx
from polarion_rest_api_client import PolarionClient as _HighLevelClient
from polarion_rest_api_client import ProjectClient
from polarion_rest_api_client.errors import (
    PolarionApiBaseException,
    PolarionApiException,
    PolarionApiUnexpectedException,
)
from polarion_rest_api_client.open_api_client.client import AuthenticatedClient
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.core.config import PolarionConfig
from polarion_mcp.core.exceptions import (
    PolarionAuthError,
    PolarionError,
    PolarionNotFoundError,
    PolarionResponseTooLargeError,
)

logger: Final = logging.getLogger("polarion_mcp.core.client")

_MAX_RETRIES: Final[int] = 2
_INITIAL_BACKOFF_SECONDS: Final[float] = 1.0
_BACKOFF_MULTIPLIER: Final[float] = 2.0
_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})

# Pause after each mutation (Polarion forbid concurrent writes).
_WRITE_DELAY_SECONDS: Final[float] = 1.5
# Start-based min gap -> <=3 req/s; slow request add no extra wait.
_MIN_REQUEST_INTERVAL_SECONDS: Final[float] = 1.0 / 3.0
_DEFAULT_TIMEOUT_SECONDS: Final[float] = 30.0

_HTTP_OK_MIN: Final[int] = 200
_HTTP_OK_MAX: Final[int] = 299
_HTTP_UNAUTHORIZED: Final[int] = 401
_HTTP_FORBIDDEN: Final[int] = 403
_HTTP_NOT_FOUND: Final[int] = 404

_MAX_ERROR_DETAIL_LEN: Final[int] = 200
_WRITE_METHODS: Final[frozenset[str]] = frozenset({"POST", "PATCH", "PUT", "DELETE"})

# Vendor content endpoint 406 on client-wide JSON-only Accept default.
_BYTES_ACCEPT_HEADER: Final[str] = "application/octet-stream, application/json"

T = TypeVar("T")


def _extract_json_api_detail(body: object) -> str:
    """Detail from JSON:API body: ``errors[*].detail``/``title``, else truncated."""
    if not isinstance(body, dict):
        return str(body)[:_MAX_ERROR_DETAIL_LEN]
    errors = body.get("errors")
    if isinstance(errors, list) and errors:
        details = [
            str(e.get("detail") or e.get("title") or "")
            for e in errors
            if isinstance(e, dict)
        ]
        text = "; ".join(d for d in details if d)
        if text:
            return text[:_MAX_ERROR_DETAIL_LEN]
    return str(body)[:_MAX_ERROR_DETAIL_LEN]


def _sanitize_error_text(raw: str) -> str:
    """Strip HTML tags + truncate for safe display."""
    clean = re.sub(r"<[^>]+>", " ", raw)
    clean = " ".join(clean.split())
    if len(clean) > _MAX_ERROR_DETAIL_LEN:
        return clean[:_MAX_ERROR_DETAIL_LEN] + "\u2026"
    return clean


class _SafetyTransport(httpx.AsyncBaseTransport):
    """Wrap a real httpx transport with Polarion operational safety.

    Every generated endpoint routes ``client.get_async_httpx_client().request``
    through here, so serialization, pacing, retry and the post-mutation delay
    apply uniformly without the endpoints knowing.
    """

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        *,
        write_delay: float,
        min_interval: float,
    ) -> None:
        self._inner = inner
        self._write_delay = write_delay
        self._min_interval = min_interval
        # -inf: first request never wait, any clock epoch.
        self._last_request_monotonic: float = float("-inf")
        # Lazy-bound to running loop; serialize all calls; not reentrant.
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _pace(self) -> None:
        """Block until ``_min_interval`` since previous request (caller hold lock)."""
        loop = asyncio.get_running_loop()
        wait = self._min_interval - (loop.time() - self._last_request_monotonic)
        if wait > 0:
            await asyncio.sleep(wait)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Serialize, pace, retry 429/5xx, then delay after mutations."""
        async with self._get_lock():
            await self._pace()
            loop = asyncio.get_running_loop()
            backoff = _INITIAL_BACKOFF_SECONDS

            for attempt in range(_MAX_RETRIES + 1):
                # Stamp per attempt — next request pace from last sent.
                self._last_request_monotonic = loop.time()
                response = await self._inner.handle_async_request(request)

                retryable = response.status_code in _RETRYABLE_STATUS_CODES
                if not retryable or attempt >= _MAX_RETRIES:
                    if request.method in _WRITE_METHODS and (
                        _HTTP_OK_MIN <= response.status_code <= _HTTP_OK_MAX
                    ):
                        # Cluster propagation before next call.
                        await asyncio.sleep(self._write_delay)
                    return response

                # Drain + close body before retrying the same connection.
                await response.aread()
                await response.aclose()
                logger.warning(
                    "Retryable error %d on %s %s (attempt %d/%d). Backing off %.1f s.",
                    response.status_code,
                    request.method,
                    request.url,
                    attempt + 1,
                    _MAX_RETRIES + 1,
                    backoff,
                )
                await asyncio.sleep(backoff)
                backoff *= _BACKOFF_MULTIPLIER

            raise PolarionError(  # pragma: no cover  # loop always returns
                "Unexpected retry loop exit",
                status_code=0,
            )

    async def aclose(self) -> None:
        await self._inner.aclose()


class PolarionClient:
    """Async Polarion REST client; one instance per server ``lifespan``.

    Holds a configured :class:`AuthenticatedClient` (``.api``) that tools pass
    to generated endpoint functions, plus :meth:`unwrap` / :meth:`get_bytes`
    for the shared response handling.
    """

    def __init__(
        self,
        config: PolarionConfig,
        *,
        write_delay: float = _WRITE_DELAY_SECONDS,
        min_interval: float = _MIN_REQUEST_INTERVAL_SECONDS,
    ) -> None:
        self.base_url: str = config.base_api_url
        self._transport = _SafetyTransport(
            httpx.AsyncHTTPTransport(verify=config.polarion_verify_ssl),
            write_delay=write_delay,
            min_interval=min_interval,
        )
        self.api: AuthenticatedClient = AuthenticatedClient(
            base_url=self.base_url,
            token=config.polarion_token,
            prefix="Bearer",
            timeout=httpx.Timeout(_DEFAULT_TIMEOUT_SECONDS),
            verify_ssl=config.polarion_verify_ssl,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            httpx_args={"transport": self._transport},
        )
        # High-level client shares the same safety transport (pacing, retry,
        # post-write delay) via httpx_args; tools reach it through .project().
        self.hl: _HighLevelClient = _HighLevelClient(
            polarion_api_endpoint=self.base_url,
            polarion_access_token=config.polarion_token,
            verify_ssl=config.polarion_verify_ssl,
            httpx_args={"transport": self._transport},
        )

    def project(self, project_id: str) -> ProjectClient:
        """High-level per-project client (work_items, documents, test_runs,
        links, comments, ...). ``delete_status`` left unset so no delete tool
        can ever soft-delete (AGENTS.md forbids deletion capability).
        """
        return self.hl.generate_project_client(project_id)

    async def __aenter__(self) -> PolarionClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        await self.close()

    @property
    def is_closed(self) -> bool:
        """Whether underlying HTTP transport closed."""
        client = self.api.get_async_httpx_client()
        return client.is_closed

    async def close(self) -> None:
        """Close both httpx clients (low-level ``.api`` and high-level ``.hl``);
        they wrap separate ``httpx.AsyncClient`` instances over the shared
        safety transport.
        """
        await self.api.get_async_httpx_client().aclose()
        await self.hl.client.get_async_httpx_client().aclose()

    def unwrap(self, response: Response[T]) -> T:
        """Return the typed ``parsed`` model, mapping non-2xx to ``PolarionError``.

        Raise ``PolarionAuthError`` (401/403), ``PolarionNotFoundError`` (404),
        ``PolarionError`` (other non-2xx). Assumes the generated endpoint mapped
        error bodies to ``Errors``; falls back to the raw ``content`` for detail.
        """
        status = int(response.status_code)
        if _HTTP_OK_MIN <= status <= _HTTP_OK_MAX:
            if response.parsed is None:
                raise PolarionError(
                    f"Polarion API returned {status} with no parsable body.",
                    status_code=status,
                )
            return response.parsed
        raise self._map_error(status, response.content)

    def check(self, response: Response[object]) -> None:
        """Validate a write response, mapping non-2xx to ``PolarionError``.

        For endpoints that return ``204 No Content`` (no parsable body) on
        success; use :meth:`unwrap` when a typed body is expected.
        """
        status = int(response.status_code)
        if _HTTP_OK_MIN <= status <= _HTTP_OK_MAX:
            return
        raise self._map_error(status, response.content)

    @staticmethod
    def _map_error(status: int, content: bytes) -> PolarionError:
        """Map a non-2xx status + raw body to a ``PolarionError`` subclass."""
        detail = _decode_error_detail(content)
        message = f"Polarion API error {status}: {detail}"
        if status in {_HTTP_UNAUTHORIZED, _HTTP_FORBIDDEN}:
            return PolarionAuthError(message, status_code=status)
        if status == _HTTP_NOT_FOUND:
            return PolarionNotFoundError(message, status_code=status)
        return PolarionError(message, status_code=status)

    async def get_bytes(self, path: str, *, max_bytes: int) -> bytes:
        """Streamed ``GET`` of vendor content; abort + raise
        ``PolarionResponseTooLargeError`` once the body crosses ``max_bytes``.

        Shares the safety transport (pace/retry) via the library httpx client.
        """
        client = self.api.get_async_httpx_client()
        try:
            async with client.stream(
                "GET",
                path,
                headers={"Accept": _BYTES_ACCEPT_HEADER},
            ) as response:
                if response.status_code < _HTTP_OK_MIN or (
                    response.status_code > _HTTP_OK_MAX
                ):
                    body = await response.aread()
                    raise self._map_error(response.status_code, body)
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise PolarionResponseTooLargeError(
                            f"Response from {path} exceeded {max_bytes} byte cap "
                            "before completing.",
                            limit=max_bytes,
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        except httpx.HTTPError as exc:
            raise PolarionError(
                f"HTTP transport error: {exc}",
                status_code=0,
            ) from exc


def _decode_error_detail(content: bytes) -> str:
    """JSON:API detail from raw error body, HTML-stripped fallback."""
    try:
        return _extract_json_api_detail(json.loads(content))
    except (ValueError, UnicodeDecodeError):
        return _sanitize_error_text(content.decode("utf-8", errors="replace"))


def _library_error_status(exc: PolarionApiBaseException) -> int:
    """HTTP status from a library API exception; both ``PolarionApiException``
    and ``PolarionApiUnexpectedException`` carry it as ``args[0]``.
    """
    args = exc.args
    if args and isinstance(args[0], int):
        return args[0]
    return 0


def _library_error_detail(exc: PolarionApiBaseException) -> str:
    """Human-readable detail from a library API exception.

    ``PolarionApiException`` carries ``(status, *(status, detail, pointer))``
    tuples; ``PolarionApiUnexpectedException`` carries ``(status, content)``.
    """
    if isinstance(exc, PolarionApiException):
        details = [
            str(part[1])
            for part in exc.args[1:]
            if isinstance(part, tuple) and len(part) > 1 and part[1]
        ]
        text = "; ".join(details)
        if text:
            return text[:_MAX_ERROR_DETAIL_LEN]
    if isinstance(exc, PolarionApiUnexpectedException) and len(exc.args) > 1:
        body = exc.args[1]
        if isinstance(body, bytes):
            return _decode_error_detail(body)
    return str(exc)[:_MAX_ERROR_DETAIL_LEN]


@contextmanager
def translate_library_errors() -> Iterator[None]:
    """Map high-level ``polarion-rest-api-client`` exceptions to the MCP
    ``PolarionError`` hierarchy so tools keep using ``translate_polarion_errors``
    unchanged: 401/403 -> ``PolarionAuthError``, 404 -> ``PolarionNotFoundError``,
    else -> ``PolarionError``.
    """
    try:
        yield
    except PolarionApiBaseException as exc:
        status = _library_error_status(exc)
        detail = _library_error_detail(exc)
        message = f"Polarion API error {status}: {detail}"
        if status in {_HTTP_UNAUTHORIZED, _HTTP_FORBIDDEN}:
            raise PolarionAuthError(message, status_code=status) from exc
        if status == _HTTP_NOT_FOUND:
            raise PolarionNotFoundError(message, status_code=status) from exc
        raise PolarionError(message, status_code=status) from exc
