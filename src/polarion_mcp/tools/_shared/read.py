# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Read-call plumbing: collapse the ``SparseFields.from_dict`` +
``asyncio_detailed`` + ``UNSET`` ternary boilerplate every list/get tool
repeated. ``read_page`` covers paginated list endpoints, ``get_one`` covers
single-resource gets. Callers pass the endpoint's ``asyncio_detailed`` function
and the positional path segments; both unwrap to the JSON:API dict.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol

from polarion_rest_api_client.open_api_client.models import SparseFields
from polarion_rest_api_client.open_api_client.types import UNSET, Response

from polarion_mcp.core.client import PolarionClient


class _Parsed(Protocol):
    def to_dict(self) -> dict[str, object]: ...


def _sparse(fields: dict[str, str]) -> SparseFields:
    return SparseFields.from_dict(fields)


async def read_page[T: _Parsed](  # noqa: PLR0913
    client: PolarionClient,
    fetch: Callable[..., Awaitable[Response[T]]],
    *path: str,
    fields: dict[str, str],
    page_size: int,
    page_number: int,
    include: str | None = None,
    query: str | None = None,
) -> dict[str, object]:
    """Run a paginated read endpoint and return the unwrapped JSON:API dict.

    ``fetch`` is the endpoint's ``asyncio_detailed``; ``path`` are the
    positional path segments (already encoded by the caller). ``include`` and
    ``query`` map ``None`` to ``UNSET``.
    """
    result = await fetch(
        *path,
        client=client.api,
        fields=_sparse(fields),
        include=include if include is not None else UNSET,
        pagesize=page_size,
        pagenumber=page_number,
        query=query if query is not None else UNSET,
    )
    return client.unwrap(result).to_dict()


async def get_one[T: _Parsed](
    client: PolarionClient,
    fetch: Callable[..., Awaitable[Response[T]]],
    *path: str,
    fields: dict[str, str],
    include: str | None = None,
) -> dict[str, object]:
    """Run a single-resource get endpoint and return the unwrapped JSON:API
    dict. ``fetch`` is the endpoint's ``asyncio_detailed``; ``path`` are the
    positional path segments (already encoded).
    """
    result = await fetch(
        *path,
        client=client.api,
        fields=_sparse(fields),
        include=include if include is not None else UNSET,
    )
    return client.unwrap(result).to_dict()


__all__: list[str] = ["get_one", "read_page"]
