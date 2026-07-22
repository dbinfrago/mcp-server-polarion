# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""``list_projects`` tool tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from polarion_rest_api_client import data_models as dm
from polarion_rest_api_client.errors import (
    PolarionApiException,
    PolarionApiUnexpectedException,
)

from polarion_mcp.models import (
    PaginatedResult,
    ProjectSummary,
)
from polarion_mcp.tools.projects import list_projects


def _projects_result(
    mock_client: MagicMock,
    projects: list[dm.Project],
    *,
    has_more: bool = False,
) -> AsyncMock:
    """Wire ``client.hl.projects.async_get_multi`` -> ``(projects, has_more)``."""
    endpoint = AsyncMock(return_value=(projects, has_more))
    mock_client.hl.projects.async_get_multi = endpoint
    return endpoint


class TestListProjects:
    """``list_projects`` tool."""

    async def test_returns_projects(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        _projects_result(
            mock_client,
            [
                dm.Project(id="proj1", name="Project One", active=True),
                dm.Project(id="proj2", name="Project Two", active=False),
            ],
        )
        result = await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        assert isinstance(result, PaginatedResult)
        assert len(result.items) == 2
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
        # ``dm.Project.active`` is ``None`` when the API omits the field.
        _projects_result(
            mock_client,
            [dm.Project(id="proj1", name="No Active Field", active=None)],
        )
        result = await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        assert result.items[0].active is True

    async def test_requests_active_field(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        endpoint = _projects_result(mock_client, [])
        await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        _, kwargs = endpoint.call_args
        assert "active" in kwargs["fields"]["projects"].split(",")

    async def test_empty_projects(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        _projects_result(mock_client, [])
        result = await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        assert result.items == []
        assert result.total_count == 0
        assert result.has_more is False

    async def test_pagination_params_forwarded(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        endpoint = _projects_result(
            mock_client,
            [
                dm.Project(id="proj2", name="Project 2"),
                dm.Project(id="proj3", name="Project 3"),
            ],
            has_more=True,
        )
        result = await list_projects(mock_ctx, query=None, page_size=2, page_number=2)

        assert len(result.items) == 2
        assert result.page == 2
        assert result.has_more is True
        assert result.items[0].id == "proj2"
        assert result.items[1].id == "proj3"

        _args, kwargs = endpoint.call_args
        assert kwargs["page_size"] == 2
        assert kwargs["page_number"] == 2

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        mock_client.hl.projects.async_get_multi = AsyncMock(
            side_effect=PolarionApiUnexpectedException(401, b"Unauthorized")
        )
        with pytest.raises(PermissionError, match="POLARION_PAT"):
            await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

    async def test_generic_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        mock_client.hl.projects.async_get_multi = AsyncMock(
            side_effect=PolarionApiException(500, ("500", "Server error", None))
        )
        with pytest.raises(RuntimeError, match="Failed to list"):
            await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

    async def test_query_param_forwarded(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        endpoint = _projects_result(mock_client, [])
        await list_projects(mock_ctx, query="name:ILCU*", page_size=100, page_number=1)

        args, _ = endpoint.call_args
        assert args[0] == "name:ILCU*"

    async def test_query_none_maps_to_empty(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        endpoint = _projects_result(mock_client, [])
        await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        # None becomes "" so the library maps it to UNSET (dropped) server-side.
        args, _ = endpoint.call_args
        assert args[0] == ""

    async def test_query_returns_matching_items(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        _projects_result(mock_client, [dm.Project(id="proj1", name="ILCU Main")])
        result = await list_projects(
            mock_ctx, query="name:ILCU*", page_size=100, page_number=1
        )

        assert isinstance(result, PaginatedResult)
        assert len(result.items) == 1
        assert result.items[0].id == "proj1"

    async def test_total_count_estimate_with_items(
        self, mock_ctx: MagicMock, mock_client: MagicMock
    ) -> None:
        """Offset estimate uses item count when the page is the last one."""
        _projects_result(mock_client, [dm.Project(id="proj1", name="Project One")])
        result = await list_projects(mock_ctx, query=None, page_size=100, page_number=1)

        assert result.total_count == 1
