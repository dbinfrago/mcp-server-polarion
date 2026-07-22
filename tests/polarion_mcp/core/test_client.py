# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""``PolarionClient`` tests.

The generated library owns the HTTP transport and typed models; this module
verifies the operational safety layered back on top: the ``_SafetyTransport``
(serialization lock, pacing, 429/5xx retry, post-mutation write delay) and the
``unwrap`` / ``check`` / ``get_bytes`` response handling.

Transport behaviour is exercised by driving the library's own
``httpx.AsyncClient`` (``client.api.get_async_httpx_client()``) — the same
seam every generated ``asyncio_detailed`` endpoint uses — against ``respx``.
``unwrap`` / ``check`` are pure status-mapping methods tested with ``Response``
objects directly. ``write_delay=0``/``min_interval=0`` avoid real sleeping.
"""

from __future__ import annotations

import asyncio
from http import HTTPStatus
from unittest.mock import patch

import httpx
import pytest
import respx
from polarion_rest_api_client.errors import (
    PolarionApiException,
    PolarionApiUnexpectedException,
)
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.core.client import (
    _MAX_ERROR_DETAIL_LEN,
    PolarionClient,
    translate_library_errors,
)
from polarion_mcp.core.config import PolarionConfig
from polarion_mcp.core.exceptions import (
    PolarionAuthError,
    PolarionError,
    PolarionNotFoundError,
    PolarionResponseTooLargeError,
)

BASE = "https://polarion.example.com/polarion/rest/v1"


def _config() -> PolarionConfig:
    return PolarionConfig(
        polarion_url="https://polarion.example.com",
        polarion_token="test-token",
    )


def _ok(parsed: object, status: HTTPStatus = HTTPStatus.OK) -> Response[object]:
    """A 2xx ``Response`` carrying a parsed body."""
    return Response(status_code=status, content=b"", headers={}, parsed=parsed)


def _error(status: HTTPStatus, body: bytes) -> Response[object]:
    """A non-2xx ``Response`` carrying a raw error body (no parsed model)."""
    return Response(status_code=status, content=body, headers={}, parsed=None)


class TestAuthentication:
    """The library client sends the configured auth + JSON headers."""

    async def test_bearer_token_sent(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(
                return_value=httpx.Response(200, json={"data": []}),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                await client.api.get_async_httpx_client().request("GET", "/projects")

            request = route.calls.last.request
            assert request.headers["authorization"] == "Bearer test-token"

    async def test_content_type_json(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(
                return_value=httpx.Response(200, json={"data": []}),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                await client.api.get_async_httpx_client().request("GET", "/projects")

            request = route.calls.last.request
            assert request.headers["content-type"] == "application/json"


class TestUnwrap:
    """``unwrap`` returns the typed body on 2xx, else maps to ``PolarionError``."""

    def _client(self) -> PolarionClient:
        return PolarionClient(_config(), write_delay=0, min_interval=0)

    def test_returns_parsed_on_2xx(self) -> None:
        assert self._client().unwrap(_ok({"data": [{"id": "p1"}]})) == {
            "data": [{"id": "p1"}]
        }

    def test_2xx_with_no_parsed_body_raises(self) -> None:
        with pytest.raises(PolarionError):
            self._client().unwrap(_ok(None))

    def test_401_raises_auth_error(self) -> None:
        with pytest.raises(PolarionAuthError) as exc_info:
            self._client().unwrap(_error(HTTPStatus.UNAUTHORIZED, b'{"e":1}'))
        assert exc_info.value.status_code == 401

    def test_403_raises_auth_error(self) -> None:
        with pytest.raises(PolarionAuthError) as exc_info:
            self._client().unwrap(_error(HTTPStatus.FORBIDDEN, b'{"e":1}'))
        assert exc_info.value.status_code == 403

    def test_404_raises_not_found_error(self) -> None:
        with pytest.raises(PolarionNotFoundError) as exc_info:
            self._client().unwrap(_error(HTTPStatus.NOT_FOUND, b'{"e":1}'))
        assert exc_info.value.status_code == 404

    def test_400_raises_generic_error(self) -> None:
        with pytest.raises(PolarionError) as exc_info:
            self._client().unwrap(_error(HTTPStatus.BAD_REQUEST, b'{"e":1}'))
        assert exc_info.value.status_code == 400
        # Not a subclass like AuthError / NotFoundError.
        assert type(exc_info.value) is PolarionError

    def test_error_message_includes_json_api_detail(self) -> None:
        with pytest.raises(PolarionError, match="Internal"):
            self._client().unwrap(
                _error(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    b'{"errors":[{"detail":"Internal"}]}',
                ),
            )

    def test_html_tags_stripped_from_non_json_error(self) -> None:
        with pytest.raises(PolarionError) as exc_info:
            self._client().unwrap(
                _error(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    b"<html><body><h1>Service Unavailable</h1></body></html>",
                ),
            )
        message = str(exc_info.value)
        assert "<html>" not in message
        assert "Service Unavailable" in message

    def test_long_error_detail_truncated(self) -> None:
        with pytest.raises(PolarionError) as exc_info:
            self._client().unwrap(
                _error(HTTPStatus.BAD_REQUEST, b'{"message":"' + b"x" * 500 + b'"}'),
            )
        detail_part = str(exc_info.value).split(": ", 1)[1]
        assert len(detail_part) <= _MAX_ERROR_DETAIL_LEN


class TestCheck:
    """``check`` accepts any 2xx (incl. 204 no-body), else maps to error."""

    def _client(self) -> PolarionClient:
        return PolarionClient(_config(), write_delay=0, min_interval=0)

    def test_204_returns_none(self) -> None:
        assert self._client().check(_ok(None, status=HTTPStatus.NO_CONTENT)) is None

    def test_200_returns_none(self) -> None:
        assert self._client().check(_ok({"ignored": True})) is None

    def test_401_raises_auth_error(self) -> None:
        with pytest.raises(PolarionAuthError):
            self._client().check(_error(HTTPStatus.UNAUTHORIZED, b'{"e":1}'))

    def test_404_raises_not_found_error(self) -> None:
        with pytest.raises(PolarionNotFoundError):
            self._client().check(_error(HTTPStatus.NOT_FOUND, b'{"e":1}'))

    def test_409_raises_generic_error(self) -> None:
        with pytest.raises(PolarionError) as exc_info:
            self._client().check(_error(HTTPStatus.CONFLICT, b'{"e":1}'))
        assert exc_info.value.status_code == 409


class TestRetry:
    """``_SafetyTransport`` retries 429/5xx (bounded), not 4xx."""

    async def test_retries_on_429_then_succeeds(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(
                side_effect=[
                    httpx.Response(429, json={"error": "Too Many Requests"}),
                    httpx.Response(200, json={"data": []}),
                ],
            )
            with patch("polarion_mcp.core.client._INITIAL_BACKOFF_SECONDS", 0):
                async with PolarionClient(
                    _config(), write_delay=0, min_interval=0
                ) as client:
                    response = await client.api.get_async_httpx_client().request(
                        "GET", "/projects"
                    )

            assert response.status_code == 200
            assert route.call_count == 2

    async def test_retries_on_503_then_succeeds(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(
                side_effect=[
                    httpx.Response(503, json={"error": "Unavailable"}),
                    httpx.Response(200, json={"data": ["ok"]}),
                ],
            )
            with patch("polarion_mcp.core.client._INITIAL_BACKOFF_SECONDS", 0):
                async with PolarionClient(
                    _config(), write_delay=0, min_interval=0
                ) as client:
                    response = await client.api.get_async_httpx_client().request(
                        "GET", "/projects"
                    )

            assert response.status_code == 200
            assert route.call_count == 2

    async def test_max_retries_then_returns_last_error(self) -> None:
        """3 consecutive 500s → transport returns the final 500 (initial + 2)."""
        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(
                side_effect=[
                    httpx.Response(500, json={"error": "fail"}),
                    httpx.Response(500, json={"error": "fail"}),
                    httpx.Response(500, json={"error": "fail"}),
                ],
            )
            with patch("polarion_mcp.core.client._INITIAL_BACKOFF_SECONDS", 0):
                async with PolarionClient(
                    _config(), write_delay=0, min_interval=0
                ) as client:
                    response = await client.api.get_async_httpx_client().request(
                        "GET", "/projects"
                    )

            assert response.status_code == 500
            assert route.call_count == 3

    async def test_no_retry_on_4xx(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(
                return_value=httpx.Response(400, json={"error": "Bad Request"}),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                response = await client.api.get_async_httpx_client().request(
                    "GET", "/projects"
                )

            assert response.status_code == 400
            assert route.call_count == 1

    async def test_retry_two_failures_then_success(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(
                side_effect=[
                    httpx.Response(502, json={"error": "Bad Gateway"}),
                    httpx.Response(502, json={"error": "Bad Gateway"}),
                    httpx.Response(200, json={"data": "ok"}),
                ],
            )
            with patch("polarion_mcp.core.client._INITIAL_BACKOFF_SECONDS", 0):
                async with PolarionClient(
                    _config(), write_delay=0, min_interval=0
                ) as client:
                    response = await client.api.get_async_httpx_client().request(
                        "GET", "/projects"
                    )

            assert response.status_code == 200
            assert route.call_count == 3


class TestSerialization:
    """Concurrent callers serialise through the transport lock + pacing."""

    async def test_concurrent_requests_run_sequentially(self) -> None:
        in_flight = 0
        max_in_flight = 0

        async def _record(request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return httpx.Response(200, json={"data": []})

        with respx.mock(base_url=BASE) as mock:
            route = mock.get("/projects").mock(side_effect=_record)
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                hc = client.api.get_async_httpx_client()
                await asyncio.gather(
                    hc.request("GET", "/projects"),
                    hc.request("GET", "/projects"),
                )

            assert route.call_count == 2
            assert max_in_flight == 1

    async def test_write_delay_keeps_lock_held(self) -> None:
        """A GET dispatched with a POST must wait out the POST write delay."""
        post_start: list[float] = []
        get_start: list[float] = []

        async def _on_post(request: httpx.Request) -> httpx.Response:
            post_start.append(asyncio.get_running_loop().time())
            return httpx.Response(201, json={"data": {"id": "MCPT-1"}})

        async def _on_get(request: httpx.Request) -> httpx.Response:
            get_start.append(asyncio.get_running_loop().time())
            return httpx.Response(200, json={"data": []})

        write_delay = 0.2
        with respx.mock(base_url=BASE) as mock:
            mock.post("/projects/p/workitems").mock(side_effect=_on_post)
            mock.get("/projects").mock(side_effect=_on_get)
            async with PolarionClient(
                _config(), write_delay=write_delay, min_interval=0
            ) as client:
                hc = client.api.get_async_httpx_client()
                await asyncio.gather(
                    hc.request("POST", "/projects/p/workitems", json={}),
                    hc.request("GET", "/projects"),
                )

        assert post_start and get_start
        assert get_start[0] - post_start[0] >= write_delay * 0.9, (
            f"GET started {get_start[0] - post_start[0]:.3f}s after POST; "
            f"expected ≥ {write_delay * 0.9:.3f}s (write_delay held by lock)."
        )

    async def test_read_requests_paced_to_min_interval(self) -> None:
        get_start: list[float] = []

        async def _on_get(request: httpx.Request) -> httpx.Response:
            get_start.append(asyncio.get_running_loop().time())
            return httpx.Response(200, json={"data": []})

        min_interval = 0.2
        with respx.mock(base_url=BASE) as mock:
            mock.get("/projects").mock(side_effect=_on_get)
            async with PolarionClient(
                _config(), write_delay=0, min_interval=min_interval
            ) as client:
                hc = client.api.get_async_httpx_client()
                await hc.request("GET", "/projects")
                await hc.request("GET", "/projects")

        assert len(get_start) == 2
        assert get_start[1] - get_start[0] >= min_interval * 0.9, (
            f"second GET started {get_start[1] - get_start[0]:.3f}s after first; "
            f"expected ≥ {min_interval * 0.9:.3f}s (read pacing)."
        )

    async def test_slow_request_adds_no_extra_pacing(self) -> None:
        request_time = 0.4
        min_interval = 0.2
        first_end: list[float] = []
        second_start: list[float] = []
        call = 0

        async def _on_get(request: httpx.Request) -> httpx.Response:
            nonlocal call
            call += 1
            if call == 1:
                await asyncio.sleep(request_time)
                first_end.append(asyncio.get_running_loop().time())
            else:
                second_start.append(asyncio.get_running_loop().time())
            return httpx.Response(200, json={"data": []})

        with respx.mock(base_url=BASE) as mock:
            mock.get("/projects").mock(side_effect=_on_get)
            async with PolarionClient(
                _config(), write_delay=0, min_interval=min_interval
            ) as client:
                hc = client.api.get_async_httpx_client()
                await hc.request("GET", "/projects")
                await hc.request("GET", "/projects")

        assert first_end and second_start
        assert second_start[0] - first_end[0] < min_interval, (
            f"second GET started {second_start[0] - first_end[0]:.3f}s after the "
            f"first ended; expected < {min_interval:.3f}s (no extra pacing)."
        )

    async def test_retry_restamps_pacing(self) -> None:
        """After a retry, pacing tracks the last attempt sent, not the start."""
        starts: list[float] = []

        async def _on_get(request: httpx.Request) -> httpx.Response:
            starts.append(asyncio.get_running_loop().time())
            if len(starts) == 1:
                return httpx.Response(429, json={"error": "Too Many Requests"})
            return httpx.Response(200, json={"data": []})

        min_interval = 0.2
        with respx.mock(base_url=BASE) as mock:
            mock.get("/projects").mock(side_effect=_on_get)
            with patch("polarion_mcp.core.client._INITIAL_BACKOFF_SECONDS", 0.1):
                async with PolarionClient(
                    _config(), write_delay=0, min_interval=min_interval
                ) as client:
                    hc = client.api.get_async_httpx_client()
                    await hc.request("GET", "/projects")  # 429 → retried → 200
                    await hc.request("GET", "/projects")

        assert len(starts) == 3  # first 429, retry 200, follow-up 200
        assert starts[2] - starts[1] >= min_interval * 0.9, (
            f"follow-up GET started {starts[2] - starts[1]:.3f}s after the retry "
            f"attempt; expected ≥ {min_interval * 0.9:.3f}s (re-stamped pacing)."
        )

    async def test_write_delay_only_after_success(self) -> None:
        """A failing (4xx) write must not incur the post-mutation delay."""
        write_delay = 0.3
        with respx.mock(base_url=BASE) as mock:
            mock.post("/projects/p/workitems").mock(
                return_value=httpx.Response(400, json={"error": "Bad Request"}),
            )
            async with PolarionClient(
                _config(), write_delay=write_delay, min_interval=0
            ) as client:
                hc = client.api.get_async_httpx_client()
                start = asyncio.get_running_loop().time()
                await hc.request("POST", "/projects/p/workitems", json={})
                elapsed = asyncio.get_running_loop().time() - start

        assert elapsed < write_delay


class TestGetBytes:
    """``get_bytes`` — streamed binary GET with client-side size cap."""

    _PATH = "/projects/P1/attachments/a1/content"

    async def test_returns_exact_bytes(self) -> None:
        payload = b"\x89PNG\r\n\x1a\n" + b"x" * 50
        with respx.mock(base_url=BASE) as mock:
            mock.get(self._PATH).mock(
                return_value=httpx.Response(200, content=payload),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                result = await client.get_bytes(self._PATH, max_bytes=1024)

            assert result == payload

    async def test_sends_octet_stream_accept_header(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get(self._PATH).mock(
                return_value=httpx.Response(200, content=b"data"),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                await client.get_bytes(self._PATH, max_bytes=1024)

            request = route.calls.last.request
            assert (
                request.headers["accept"]
                == "application/octet-stream, application/json"
            )

    async def test_404_raises_not_found_error(self) -> None:
        path = "/projects/P1/attachments/missing/content"
        with respx.mock(base_url=BASE) as mock:
            mock.get(path).mock(
                return_value=httpx.Response(
                    404,
                    json={"errors": [{"detail": "Attachment not found"}]},
                ),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                with pytest.raises(PolarionNotFoundError) as exc_info:
                    await client.get_bytes(path, max_bytes=1024)

            assert exc_info.value.status_code == 404

    async def test_oversize_body_raises_too_large_error(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            mock.get(self._PATH).mock(
                return_value=httpx.Response(200, content=b"x" * 100),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                with pytest.raises(PolarionResponseTooLargeError) as exc_info:
                    await client.get_bytes(self._PATH, max_bytes=10)

            assert exc_info.value.limit == 10

    async def test_retries_on_429_then_succeeds(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get(self._PATH).mock(
                side_effect=[
                    httpx.Response(429, json={"error": "Too Many Requests"}),
                    httpx.Response(200, content=b"data"),
                ],
            )
            with patch("polarion_mcp.core.client._INITIAL_BACKOFF_SECONDS", 0):
                async with PolarionClient(
                    _config(), write_delay=0, min_interval=0
                ) as client:
                    result = await client.get_bytes(self._PATH, max_bytes=1024)

            assert result == b"data"
            assert route.call_count == 2

    async def test_oversize_body_not_retried(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            route = mock.get(self._PATH).mock(
                return_value=httpx.Response(200, content=b"x" * 100),
            )
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                with pytest.raises(PolarionResponseTooLargeError):
                    await client.get_bytes(self._PATH, max_bytes=10)

            assert route.call_count == 1

    async def test_connection_error_becomes_polarion_error(self) -> None:
        with respx.mock(base_url=BASE) as mock:
            mock.get(self._PATH).mock(side_effect=httpx.ConnectError("refused"))
            async with PolarionClient(
                _config(), write_delay=0, min_interval=0
            ) as client:
                with pytest.raises(PolarionError, match="transport error"):
                    await client.get_bytes(self._PATH, max_bytes=1024)


class TestContextManager:
    """Async context-manager protocol."""

    async def test_context_manager_closes_client(self) -> None:
        async with PolarionClient(_config(), write_delay=0, min_interval=0) as client:
            assert client.base_url.endswith("/polarion/rest/v1")

        assert client.is_closed

    async def test_manual_close(self) -> None:
        client = PolarionClient(_config(), write_delay=0, min_interval=0)
        await client.close()
        assert client.is_closed


class TestConfigWiring:
    """``PolarionConfig`` values wired correctly."""

    def test_base_url_construction(self) -> None:
        config = PolarionConfig(
            polarion_url="https://my-instance.com/",
            polarion_token="t",
        )
        client = PolarionClient(config)
        assert client.base_url == "https://my-instance.com/polarion/rest/v1"

    def test_trailing_slash_stripped(self) -> None:
        config = PolarionConfig(
            polarion_url="https://example.com///",
            polarion_token="t",
        )
        assert config.base_api_url == "https://example.com/polarion/rest/v1"

    def test_verify_ssl_default_true_passed_to_transport(self) -> None:
        with patch("polarion_mcp.core.client.httpx.AsyncHTTPTransport") as spy:
            PolarionClient(_config())
        assert spy.call_args.kwargs["verify"] is True

    def test_verify_ssl_false_passed_to_transport(self) -> None:
        config = PolarionConfig(
            polarion_url="https://polarion.example.com",
            polarion_token="test-token",
            polarion_verify_ssl=False,
        )
        with patch("polarion_mcp.core.client.httpx.AsyncHTTPTransport") as spy:
            PolarionClient(config)
        assert spy.call_args.kwargs["verify"] is False


class TestHighLevelWiring:
    """The high-level ``polarion-rest-api-client`` client is exposed and
    shares the safety transport."""

    def test_high_level_client_present(self) -> None:
        client = PolarionClient(_config(), write_delay=0, min_interval=0)
        assert client.hl is not None

    def test_high_level_shares_safety_transport(self) -> None:
        client = PolarionClient(_config(), write_delay=0, min_interval=0)
        httpx_client = client.hl.client.get_async_httpx_client()
        transport = httpx_client._transport
        assert transport is client._transport

    def test_project_returns_project_client(self) -> None:
        client = PolarionClient(_config(), write_delay=0, min_interval=0)
        project_client = client.project("MYPROJ")
        assert hasattr(project_client, "work_items")
        assert hasattr(project_client, "documents")
        assert hasattr(project_client, "test_runs")


class TestTranslateLibraryErrors:
    """``translate_library_errors`` maps library exceptions to MCP ones."""

    def test_404_maps_to_not_found(self) -> None:
        with (
            pytest.raises(PolarionNotFoundError) as excinfo,
            translate_library_errors(),
        ):
            raise PolarionApiException(404, ("404", "WI not found", "/data"))
        assert excinfo.value.status_code == 404
        assert "WI not found" in excinfo.value.message

    def test_400_maps_to_generic_error(self) -> None:
        with (
            pytest.raises(PolarionError) as excinfo,
            translate_library_errors(),
        ):
            raise PolarionApiException(400, ("400", "Bad body", "/data"))
        assert excinfo.value.status_code == 400
        assert not isinstance(excinfo.value, (PolarionAuthError, PolarionNotFoundError))

    def test_401_unparsed_maps_to_auth(self) -> None:
        with (
            pytest.raises(PolarionAuthError) as excinfo,
            translate_library_errors(),
        ):
            raise PolarionApiUnexpectedException(401, b"<html>nope</html>")
        assert excinfo.value.status_code == 401

    def test_403_unparsed_maps_to_auth(self) -> None:
        with pytest.raises(PolarionAuthError), translate_library_errors():
            raise PolarionApiUnexpectedException(403, b"Forbidden")

    def test_409_maps_to_generic_error(self) -> None:
        with (
            pytest.raises(PolarionError) as excinfo,
            translate_library_errors(),
        ):
            raise PolarionApiException(409, ("409", "Conflict", "/x"))
        assert excinfo.value.status_code == 409
