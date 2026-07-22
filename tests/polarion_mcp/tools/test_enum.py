# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Enum option tool tests (work item + document)."""

from __future__ import annotations

import inspect
from http import HTTPStatus
from typing import Annotated, get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    EnumOptionsActionResponseBody,
)
from polarion_rest_api_client.open_api_client.types import Response
from pydantic import TypeAdapter, ValidationError

from polarion_mcp.models import EnumOption, PaginatedResult
from polarion_mcp.tools.enum import (
    list_document_enum_options,
    list_work_item_enum_options,
)

_WORK_ITEM_ENDPOINT = (
    "polarion_mcp.tools.enum."
    "get_available_enum_options_for_work_item_type.asyncio_detailed"
)
_DOCUMENT_ENDPOINT = (
    "polarion_mcp.tools.enum."
    "get_available_enum_options_for_document_type.asyncio_detailed"
)

_STATUS_DATA: list[dict[str, object]] = [
    {
        "id": "draft",
        "name": "Draft",
        "description": "Initial state",
        "default": True,
        "hidden": False,
        "terminal": False,
    },
    {
        "id": "inreview",
        "name": "In Review",
        "default": False,
        "hidden": False,
        "terminal": False,
    },
    {
        "id": "approved",
        "name": "Approved",
        "default": False,
        "hidden": False,
        "terminal": True,
    },
]


def _ok(body: dict[str, object]) -> Response[EnumOptionsActionResponseBody]:
    """A 200 ``Response`` whose ``parsed`` is the typed enum-options model."""
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=EnumOptionsActionResponseBody.from_dict(body),
    )


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    body = f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode()
    return Response(status_code=status, content=body, headers={}, parsed=None)


class TestListWorkItemEnumOptions:
    """``list_work_item_enum_options`` tool."""

    async def test_returns_enum_options(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": _STATUS_DATA,
            "meta": {"totalCount": 3},
        }

        with patch(_WORK_ITEM_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                work_item_type="task",
                page_size=100,
                page_number=1,
            )

        assert isinstance(result, PaginatedResult)
        assert len(result.items) == 3
        assert result.total_count == 3
        assert result.has_more is False
        first = result.items[0]
        assert isinstance(first, EnumOption)
        assert first.id == "draft"
        assert first.name == "Draft"
        assert first.description == "Initial state"
        assert first.default is True
        assert first.terminal is False
        assert result.items[2].terminal is True

    async def test_request_path_and_params(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body: dict[str, object] = {
            "data": [],
            "meta": {"totalCount": 0},
        }
        endpoint = AsyncMock(return_value=_ok(body))

        with patch(_WORK_ITEM_ENDPOINT, new=endpoint):
            await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                work_item_type="task",
                page_size=50,
                page_number=2,
            )

        args = endpoint.call_args.args
        kwargs = endpoint.call_args.kwargs
        assert args == ("MCP_Test_Project", "status")
        assert kwargs["type_"] == "task"
        assert kwargs["pagesize"] == 50
        assert kwargs["pagenumber"] == 2

    async def test_type_agnostic_tilde_passes_through(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body: dict[str, object] = {
            "data": [],
            "meta": {"totalCount": 0},
        }
        endpoint = AsyncMock(return_value=_ok(body))

        with patch(_WORK_ITEM_ENDPOINT, new=endpoint):
            await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="type",
                work_item_type="~",
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.kwargs["type_"] == "~"

    async def test_missing_optional_fields_default(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [{"id": "open", "name": "Open"}],
            "meta": {"totalCount": 1},
        }

        with patch(_WORK_ITEM_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                work_item_type="task",
                page_size=100,
                page_number=1,
            )

        opt = result.items[0]
        assert opt.id == "open"
        assert opt.description == ""
        assert opt.default is False
        assert opt.hidden is False
        assert opt.terminal is False

    async def test_non_bool_flag_falls_back_to_false(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [
                {
                    "id": "weird",
                    "name": "Weird",
                    "default": "true",
                    "hidden": 1,
                    "terminal": None,
                }
            ],
            "meta": {"totalCount": 1},
        }

        with patch(_WORK_ITEM_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                work_item_type="task",
                page_size=100,
                page_number=1,
            )

        opt = result.items[0]
        assert opt.default is False
        assert opt.hidden is False
        assert opt.terminal is False

    async def test_pagination_has_more(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": _STATUS_DATA * 34,
            "meta": {"totalCount": 150},
        }

        with patch(_WORK_ITEM_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                work_item_type="task",
                page_size=100,
                page_number=1,
            )

        assert result.total_count == 150
        assert result.has_more is True

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "Not found"))

        with (
            patch(_WORK_ITEM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match=r"No enum options.*not enum-typed"),
        ):
            await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="nope",
                work_item_type="task",
                page_size=100,
                page_number=1,
            )

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.UNAUTHORIZED, "Unauthorized")
        )

        with (
            patch(_WORK_ITEM_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                work_item_type="task",
                page_size=100,
                page_number=1,
            )

    async def test_generic_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Server error")
        )

        with (
            patch(_WORK_ITEM_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Failed to list enum options"),
        ):
            await list_work_item_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                work_item_type="task",
                page_size=100,
                page_number=1,
            )


class TestListWorkItemEnumOptionsFieldValidation:
    """Field constraints on ``list_work_item_enum_options`` parameters."""

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(list_work_item_enum_options)
        sig = inspect.signature(list_work_item_enum_options)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_page_size_rejects_above_max(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("page_size").validate_python(101)

    def test_page_size_accepts_max(self) -> None:
        assert self._adapter_for("page_size").validate_python(100) == 100

    def test_page_size_rejects_zero(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("page_size").validate_python(0)

    def test_page_number_rejects_zero(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("page_number").validate_python(0)


class TestListDocumentEnumOptions:
    """``list_document_enum_options`` tool."""

    async def test_returns_enum_options(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": _STATUS_DATA,
            "meta": {"totalCount": 3},
        }

        with patch(_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="systemReqSpecification",
                page_size=100,
                page_number=1,
            )

        assert isinstance(result, PaginatedResult)
        assert len(result.items) == 3
        assert result.total_count == 3
        assert result.has_more is False
        first = result.items[0]
        assert isinstance(first, EnumOption)
        assert first.id == "draft"
        assert first.name == "Draft"
        assert first.description == "Initial state"
        assert first.default is True
        assert first.terminal is False
        assert result.items[2].terminal is True

    async def test_request_path_and_params(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body: dict[str, object] = {
            "data": [],
            "meta": {"totalCount": 0},
        }
        endpoint = AsyncMock(return_value=_ok(body))

        with patch(_DOCUMENT_ENDPOINT, new=endpoint):
            await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="systemReqSpecification",
                page_size=50,
                page_number=2,
            )

        args = endpoint.call_args.args
        kwargs = endpoint.call_args.kwargs
        assert args == ("MCP_Test_Project", "status")
        assert kwargs["type_"] == "systemReqSpecification"
        assert kwargs["pagesize"] == 50
        assert kwargs["pagenumber"] == 2

    async def test_type_agnostic_tilde_passes_through(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body: dict[str, object] = {
            "data": [],
            "meta": {"totalCount": 0},
        }
        endpoint = AsyncMock(return_value=_ok(body))

        with patch(_DOCUMENT_ENDPOINT, new=endpoint):
            await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="~",
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.kwargs["type_"] == "~"

    async def test_missing_optional_fields_default(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [{"id": "open", "name": "Open"}],
            "meta": {"totalCount": 1},
        }

        with patch(_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="systemReqSpecification",
                page_size=100,
                page_number=1,
            )

        opt = result.items[0]
        assert opt.id == "open"
        assert opt.description == ""
        assert opt.default is False
        assert opt.hidden is False
        assert opt.terminal is False

    async def test_non_bool_flag_falls_back_to_false(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [
                {
                    "id": "weird",
                    "name": "Weird",
                    "default": "true",
                    "hidden": 1,
                    "terminal": None,
                }
            ],
            "meta": {"totalCount": 1},
        }

        with patch(_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="systemReqSpecification",
                page_size=100,
                page_number=1,
            )

        opt = result.items[0]
        assert opt.default is False
        assert opt.hidden is False
        assert opt.terminal is False

    async def test_pagination_has_more(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": _STATUS_DATA * 34,
            "meta": {"totalCount": 150},
        }

        with patch(_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_ok(body))):
            result = await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="systemReqSpecification",
                page_size=100,
                page_number=1,
            )

        assert result.total_count == 150
        assert result.has_more is True

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "Not found"))

        with (
            patch(_DOCUMENT_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match=r"No enum options.*not enum-typed"),
        ):
            await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="nope",
                document_type="systemReqSpecification",
                page_size=100,
                page_number=1,
            )

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.UNAUTHORIZED, "Unauthorized")
        )

        with (
            patch(_DOCUMENT_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="systemReqSpecification",
                page_size=100,
                page_number=1,
            )

    async def test_generic_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Server error")
        )

        with (
            patch(_DOCUMENT_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Failed to list enum options"),
        ):
            await list_document_enum_options(
                mock_ctx,
                project_id="MCP_Test_Project",
                field_id="status",
                document_type="systemReqSpecification",
                page_size=100,
                page_number=1,
            )


class TestListDocumentEnumOptionsFieldValidation:
    """Field constraints on ``list_document_enum_options`` parameters."""

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(list_document_enum_options)
        sig = inspect.signature(list_document_enum_options)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_page_size_rejects_above_max(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("page_size").validate_python(101)

    def test_page_size_accepts_max(self) -> None:
        assert self._adapter_for("page_size").validate_python(100) == 100

    def test_page_size_rejects_zero(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("page_size").validate_python(0)

    def test_page_number_rejects_zero(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("page_number").validate_python(0)
