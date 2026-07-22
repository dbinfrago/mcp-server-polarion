# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Shared fixtures: tools called direct with mock ``PolarionClient``
injected via mock ``Context``.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from polarion_mcp.core.client import PolarionClient
from polarion_mcp.core.exceptions import (
    PolarionAuthError,
    PolarionError,
    PolarionNotFoundError,
)
from polarion_mcp.tools._shared import cache as _cache_mod

_HTTP_OK_MIN = 200
_HTTP_OK_MAX = 299
_HTTP_UNAUTHORIZED = 401
_HTTP_FORBIDDEN = 403
_HTTP_NOT_FOUND = 404


def _fake_unwrap(response: object) -> object:
    """Mirror ``PolarionClient.unwrap``: return ``parsed`` on 2xx, else map to
    the matching ``PolarionError``. Lets tests build ``Response`` objects (or
    simple stand-ins with ``status_code``/``parsed``/``content``) directly.
    """
    status = int(getattr(response, "status_code", 200))
    if _HTTP_OK_MIN <= status <= _HTTP_OK_MAX:
        return getattr(response, "parsed", None)
    content = getattr(response, "content", b"")
    detail = content.decode("utf-8", "replace") if content else str(status)
    message = f"Polarion API error {status}: {detail}"
    if status in {_HTTP_UNAUTHORIZED, _HTTP_FORBIDDEN}:
        raise PolarionAuthError(message, status_code=status)
    if status == _HTTP_NOT_FOUND:
        raise PolarionNotFoundError(message, status_code=status)
    raise PolarionError(message, status_code=status)


def _fake_check(response: object) -> None:
    """Mirror ``PolarionClient.check``: ``None`` on 2xx (tolerates 204 no-body),
    else map to the matching ``PolarionError`` like ``_fake_unwrap``.
    """
    status = int(getattr(response, "status_code", 200))
    if _HTTP_OK_MIN <= status <= _HTTP_OK_MAX:
        return
    content = getattr(response, "content", b"")
    detail = content.decode("utf-8", "replace") if content else str(status)
    message = f"Polarion API error {status}: {detail}"
    if status in {_HTTP_UNAUTHORIZED, _HTTP_FORBIDDEN}:
        raise PolarionAuthError(message, status_code=status)
    if status == _HTTP_NOT_FOUND:
        raise PolarionNotFoundError(message, status_code=status)
    raise PolarionError(message, status_code=status)


def _clear_guard_caches() -> None:
    """Drop enum / custom-field guard caches owned by ``_shared/cache.py``."""
    _cache_mod._enum_option_cache.clear()
    _cache_mod._project_enum_cache.clear()
    _cache_mod._work_item_custom_key_cache.clear()
    _cache_mod._document_type_custom_key_cache.clear()
    _cache_mod._test_run_custom_key_cache.clear()
    _cache_mod._confirmed_work_item_cache.clear()


@pytest.fixture(autouse=True)
def _reset_guard_caches() -> None:
    """Cold guard caches per test — key primed by one test would leak into
    next and mask a missing priming GET.
    """
    _clear_guard_caches()


@pytest.fixture
def mock_client() -> MagicMock:
    """Mock PolarionClient exposing the library facade tools use.

    ``.api`` is the ``AuthenticatedClient`` handed to generated endpoints
    (tests patch the endpoint functions, so this is just an opaque token).
    ``.unwrap`` mirrors the real error-mapping so tests raise the right
    ``PolarionError`` by building ``Response``-like objects. ``get_bytes`` is
    an ``AsyncMock`` for attachment-content tools.
    """
    client = MagicMock(spec=PolarionClient)
    client.api = MagicMock(name="AuthenticatedClient")
    client.unwrap = MagicMock(side_effect=_fake_unwrap)
    client.check = MagicMock(side_effect=_fake_check)
    client.get_bytes = AsyncMock()
    # `.hl` (high-level client facade) is set in __init__, so `spec=` does not
    # expose it; add it explicitly for migrated domains. `.project(id)` returns
    # a per-project sub-client with .work_items/.documents/.test_runs.
    client.hl = MagicMock(name="HighLevelClient")
    client.project = MagicMock(name="project", return_value=MagicMock())
    return client


@pytest.fixture
def mock_ctx(mock_client: AsyncMock) -> MagicMock:
    """Mock FastMCP Context with the mock client."""
    ctx = MagicMock()
    ctx.lifespan_context = {
        "polarion_client": mock_client,
    }
    return ctx
