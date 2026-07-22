# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Request-layer building blocks for guard submodules: fail-closed response
translation + page iteration over typed endpoint calls, kept orthogonal —
call sites compose only what their error semantics need.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol

from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.core.client import PolarionClient
from polarion_mcp.core.exceptions import (
    PolarionAuthError,
    PolarionError,
    PolarionNotFoundError,
)
from polarion_mcp.tools._shared.guard._errors import (
    unauthorized_write_block,
    unreachable_write_block,
)

GUARD_PAGE_SIZE: int = 100


class ToDict(Protocol):
    """Any typed JSON:API response model — all expose ``to_dict()``."""

    def to_dict(self) -> dict[str, object]: ...


# Guard fetches are bound endpoint calls: paged variants take a page number
# (only that varies across a scan); project/ids/query/fields are closed over
# by the caller. Signatures below spell out the Callable inline.


def _translate_error(
    exc: PolarionError, what: str, project_id: str
) -> PermissionError | RuntimeError:
    """Single source of fail-closed mapping (auth → ``PermissionError``,
    else ``RuntimeError``); 404 policy stay at each call site.
    """
    if isinstance(exc, PolarionAuthError):
        return unauthorized_write_block(what, project_id)
    return unreachable_write_block(what, project_id, exc)


async def guarded_get[ResponseT: ToDict](
    client: PolarionClient,
    fetch: Callable[[], Awaitable[Response[ResponseT]]],
    *,
    what: str,
    project_id: str,
) -> dict[str, object]:
    """Run a typed endpoint call with fail-closed translation (auth →
    ``PermissionError``, else ``RuntimeError``), returning the JSON:API dict.
    404 always re-raise — meaning is per-call-site (defer, map to
    ``ValueError``, ...), every caller handle it locally.
    """
    try:
        parsed = client.unwrap(await fetch())
    except PolarionNotFoundError:
        raise
    except PolarionError as exc:
        raise _translate_error(exc, what, project_id) from exc
    return parsed.to_dict()


async def paged_responses[ResponseT: ToDict](
    client: PolarionClient,
    fetch: Callable[[int], Awaitable[Response[ResponseT]]],
) -> AsyncIterator[tuple[list[object], dict[str, object]]]:
    """Yield each page as ``(data, response)`` — ``data`` narrowed to list,
    ``response`` kept whole for ``included`` readers; stop on non-list
    ``data`` or short page. No error translation — compose with
    :func:`guarded_pages` for fail-closed semantics. ``fetch`` must request
    ``GUARD_PAGE_SIZE`` items per page because the short-page stop compares
    against it.
    """
    page_number = 1
    while True:
        response = client.unwrap(await fetch(page_number)).to_dict()
        data = response.get("data", [])
        if not isinstance(data, list):
            return
        page: list[object] = list(data)
        yield page, response
        if len(data) < GUARD_PAGE_SIZE:
            return
        page_number += 1


async def guarded_pages[ResponseT: ToDict](
    client: PolarionClient,
    fetch: Callable[[int], Awaitable[Response[ResponseT]]],
    *,
    what: str,
    project_id: str,
) -> AsyncIterator[tuple[list[object], dict[str, object]]]:
    """:func:`paged_responses` with fail-closed translation around fetches.
    Unlike :func:`guarded_get`, 404 fold into unreachable block: paged
    sampling has no per-site 404 semantics to preserve.
    """
    try:
        async for page in paged_responses(client, fetch):
            yield page
    except PolarionError as exc:
        raise _translate_error(exc, what, project_id) from exc
