# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Request-layer building blocks: fail-closed error translation in
``guarded_get``/``guarded_pages``, page iteration/termination in
``paged_responses``.
"""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock

import pytest
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.core.exceptions import (
    PolarionError,
    PolarionNotFoundError,
)
from polarion_mcp.tools._shared.guard._http import (
    GUARD_PAGE_SIZE,
    guarded_get,
    guarded_pages,
    paged_responses,
)


class _Model:
    """Minimal typed-response stand-in exposing ``to_dict()``."""

    def __init__(self, body: dict[str, object]) -> None:
        self._body = body

    def to_dict(self) -> dict[str, object]:
        return self._body


def _ok(body: dict[str, object]) -> Response[_Model]:
    return Response(
        status_code=HTTPStatus.OK, content=b"", headers={}, parsed=_Model(body)
    )


def _error(status: HTTPStatus, detail: str) -> Response[_Model]:
    return Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )


def _page(count: int) -> dict[str, object]:
    return {"data": [{"id": f"i{n}"} for n in range(count)]}


class TestGuardedGet:
    async def test_returns_response_on_success(self, mock_client: AsyncMock) -> None:
        fetch = AsyncMock(return_value=_ok({"data": [{"id": "x"}]}))

        response = await guarded_get(mock_client, fetch, what="w", project_id="P")

        assert response == {"data": [{"id": "x"}]}

    async def test_auth_error_becomes_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        fetch = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with pytest.raises(PermissionError, match="POLARION_PAT"):
            await guarded_get(mock_client, fetch, what="w", project_id="P")

    async def test_not_found_propagates(self, mock_client: AsyncMock) -> None:
        # 404 meaning is per-call-site; caller's own handler must see it.
        fetch = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "gone"))

        with pytest.raises(PolarionNotFoundError):
            await guarded_get(mock_client, fetch, what="w", project_id="P")

    async def test_generic_error_becomes_runtime_error(
        self, mock_client: AsyncMock
    ) -> None:
        fetch = AsyncMock(return_value=_error(HTTPStatus.BAD_GATEWAY, "backend down"))

        with pytest.raises(RuntimeError, match="backend down"):
            await guarded_get(mock_client, fetch, what="w", project_id="P")


class TestPagedResponses:
    async def test_short_page_stops_after_yield(self, mock_client: AsyncMock) -> None:
        fetch = AsyncMock(return_value=_ok(_page(3)))

        pages = [page async for page in paged_responses(mock_client, fetch)]

        assert len(pages) == 1
        data, response = pages[0]
        assert data == [{"id": "i0"}, {"id": "i1"}, {"id": "i2"}]
        assert response == _page(3)
        assert fetch.call_count == 1

    async def test_full_page_fetches_next(self, mock_client: AsyncMock) -> None:
        fetch = AsyncMock(side_effect=[_ok(_page(GUARD_PAGE_SIZE)), _ok(_page(1))])

        pages = [page async for page in paged_responses(mock_client, fetch)]

        assert len(pages) == 2
        # Page number is threaded through the fetch callable.
        assert fetch.call_args_list[0].args == (1,)
        assert fetch.call_args_list[1].args == (2,)

    async def test_non_list_data_yields_nothing(self, mock_client: AsyncMock) -> None:
        fetch = AsyncMock(return_value=_ok({"data": {"id": "single"}}))

        pages = [page async for page in paged_responses(mock_client, fetch)]

        assert pages == []

    async def test_errors_propagate_untranslated(self, mock_client: AsyncMock) -> None:
        fetch = AsyncMock(return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "boom"))

        with pytest.raises(PolarionError, match="boom"):
            _ = [p async for p in paged_responses(mock_client, fetch)]


class TestGuardedPages:
    async def test_yields_pages_on_success(self, mock_client: AsyncMock) -> None:
        fetch = AsyncMock(return_value=_ok(_page(2)))

        pages = [
            page
            async for page in guarded_pages(
                mock_client, fetch, what="w", project_id="P"
            )
        ]

        assert len(pages) == 1
        data, response = pages[0]
        assert data == [{"id": "i0"}, {"id": "i1"}]
        assert response == _page(2)

    async def test_auth_error_becomes_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        fetch = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with pytest.raises(PermissionError, match="POLARION_PAT"):
            _ = [
                p
                async for p in guarded_pages(
                    mock_client, fetch, what="w", project_id="P"
                )
            ]

    async def test_not_found_folds_into_unreachable_block(
        self, mock_client: AsyncMock
    ) -> None:
        # Paged sampling has no per-site 404 semantics — fail closed.
        fetch = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "gone"))

        with pytest.raises(RuntimeError, match="Refusing the write"):
            _ = [
                p
                async for p in guarded_pages(
                    mock_client, fetch, what="w", project_id="P"
                )
            ]

    async def test_generic_error_becomes_runtime_error(
        self, mock_client: AsyncMock
    ) -> None:
        fetch = AsyncMock(return_value=_error(HTTPStatus.BAD_GATEWAY, "backend down"))

        with pytest.raises(RuntimeError, match="backend down"):
            _ = [
                p
                async for p in guarded_pages(
                    mock_client, fetch, what="w", project_id="P"
                )
            ]
