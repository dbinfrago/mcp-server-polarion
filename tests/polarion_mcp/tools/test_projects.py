# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""``list_projects`` tool tests."""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models.projects_list_get_response import (
    ProjectsListGetResponse,
)
from polarion_rest_api_client.open_api_client.types import UNSET, Response

from polarion_mcp.models import (
    PaginatedResult,
    ProjectSummary,
)
from polarion_mcp.tools.projects import list_projects

_ENDPOINT = "polarion_mcp.tools.projects.get_projects.asyncio_detailed"


def _ok(body: dict[str, object]) -> Response[ProjectsListGetResponse]:
    """A 200 ``Response`` whose ``parsed`` is the typed model for ``body``."""
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=ProjectsListGetResponse.from_dict(body),
    )


class TestListProjects:
    """``list_projects`` tool."""

    async def test_returns_projects(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "projects",
                    "id": "proj1",
                    "attributes": {"name": "Project One", "active": True},
                },
                {
                    "type": "projects",
                    "id": "proj2",
                    "attributes": {"name": "Project Two", "active": False},
                },
            ],
            "meta": {"totalCount": 2},
        }
        with patch(_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_projects(
                mock_ctx, query=None, page_size=100, page_number=1
            )

        assert isinstance(result, PaginatedResult)
        assert len(result.items) == 2
        assert result.total_count == 2
        assert result.page == 1
        assert result.page_size == 100
        assert result.has_more is False
        assert result.items[0] == ProjectSummary(
            id="proj1", name="Project One", active=True
        )
        assert result.items[1] == ProjectSummary(
            id="proj2", name="Project Two", active=False
        )

    async def test_active_defaults_true_when_missing(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "projects",
                    "id": "proj1",
                    "attributes": {"name": "No Active Field"},
                },
                {
                    "type": "projects",
                    "id": "proj2",
                    "attributes": {"name": "Non-bool Active", "active": "yes"},
                },
            ],
            "meta": {"totalCount": 2},
        }
        with patch(_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_projects(
                mock_ctx, query=None, page_size=100, page_number=1
            )

        assert result.items[0].active is True
        assert result.items[1].active is True

    async def test_requests_active_field(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body: dict[str, object] = {"data": [], "meta": {"totalCount": 0}}
        endpoint = AsyncMock(return_value=_ok(body))
        with patch(_ENDPOINT, new=endpoint):
            await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        _, kwargs = endpoint.call_args
        sparse = kwargs["fields"].to_dict()
        assert "active" in sparse["fields[projects]"].split(",")

    async def test_empty_projects(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body: dict[str, object] = {"data": [], "meta": {"totalCount": 0}}
        with patch(_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_projects(
                mock_ctx, query=None, page_size=100, page_number=1
            )

        assert result.items == []
        assert result.total_count == 0
        assert result.has_more is False

    async def test_pagination_params_forwarded(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "projects",
                    "id": "proj2",
                    "attributes": {"name": "Project 2"},
                },
                {
                    "type": "projects",
                    "id": "proj3",
                    "attributes": {"name": "Project 3"},
                },
            ],
            "meta": {"totalCount": 5},
        }
        endpoint = AsyncMock(return_value=_ok(body))
        with patch(_ENDPOINT, new=endpoint):
            result = await list_projects(
                mock_ctx, query=None, page_size=2, page_number=2
            )

        assert result.total_count == 5
        assert len(result.items) == 2
        assert result.page == 2
        assert result.has_more is True
        assert result.items[0].id == "proj2"
        assert result.items[1].id == "proj3"

        _, kwargs = endpoint.call_args
        assert kwargs["pagesize"] == 2
        assert kwargs["pagenumber"] == 2

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        unauthorized = Response(
            status_code=HTTPStatus.UNAUTHORIZED,
            content=b'{"errors":[{"detail":"Unauthorized"}]}',
            headers={},
            parsed=None,
        )
        with (
            patch(_ENDPOINT, new=AsyncMock(return_value=unauthorized)),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

    async def test_generic_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        server_error = Response(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content=b'{"errors":[{"detail":"Server error"}]}',
            headers={},
            parsed=None,
        )
        with (
            patch(_ENDPOINT, new=AsyncMock(return_value=server_error)),
            pytest.raises(RuntimeError, match="Failed to list"),
        ):
            await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

    async def test_query_param_forwarded(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body: dict[str, object] = {"data": [], "meta": {"totalCount": 0}}
        endpoint = AsyncMock(return_value=_ok(body))
        with patch(_ENDPOINT, new=endpoint):
            await list_projects(
                mock_ctx, query="name:ILCU*", page_size=100, page_number=1
            )

        _, kwargs = endpoint.call_args
        assert kwargs["query"] == "name:ILCU*"

    async def test_query_none_omits_param(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body: dict[str, object] = {"data": [], "meta": {"totalCount": 0}}
        endpoint = AsyncMock(return_value=_ok(body))
        with patch(_ENDPOINT, new=endpoint):
            await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        _, kwargs = endpoint.call_args
        # None maps to UNSET so the endpoint drops the query param.
        assert kwargs["query"] is UNSET

    async def test_query_returns_matching_items(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "projects",
                    "id": "proj1",
                    "attributes": {"name": "ILCU Main"},
                },
            ],
            "meta": {"totalCount": 1},
        }
        with patch(_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_projects(
                mock_ctx, query="name:ILCU*", page_size=100, page_number=1
            )

        assert isinstance(result, PaginatedResult)
        assert len(result.items) == 1
        assert result.items[0].id == "proj1"

    async def test_total_count_floor_when_api_returns_zero(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        """totalCount=0 with items present use item count."""
        body = {
            "data": [
                {
                    "type": "projects",
                    "id": "proj1",
                    "attributes": {"name": "Project One"},
                },
            ],
            "meta": {"totalCount": 0},
        }
        with patch(_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_projects(
                mock_ctx, query=None, page_size=100, page_number=1
            )

        assert result.total_count >= 1
