# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Work item document-membership move tool tests."""

from __future__ import annotations

import inspect
from http import HTTPStatus
from typing import Annotated, get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from polarion_rest_api_client.open_api_client.types import Response
from pydantic import TypeAdapter, ValidationError

from polarion_mcp.models import (
    WorkItemMoveResult,
)
from polarion_mcp.tools.moves import (
    _build_move_to_document_payload,
    move_work_item_from_document,
    move_work_item_to_document,
)

_TO_ENDPOINT = "polarion_mcp.tools.moves.move_to_document.asyncio_detailed"
_FROM_ENDPOINT = "polarion_mcp.tools.moves.move_from_document.asyncio_detailed"


def _no_content() -> Response[object]:
    """A 204 No Content response (move endpoints return empty body)."""
    return Response(
        status_code=HTTPStatus.NO_CONTENT, content=b"", headers={}, parsed=None
    )


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    body = f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode()
    return Response(status_code=status, content=body, headers={}, parsed=None)


class TestBuildMoveToDocumentPayload:
    """Private ``_build_move_to_document_payload`` helper."""

    def test_minimal_payload_with_previous_part(self) -> None:
        payload = _build_move_to_document_payload(
            project_id="MyProj",
            target_space_id="Requirements",
            target_document_name="SRS",
            previous_part_id="workitem_MCPT-001",
            next_part_id=None,
        )

        # NOT JSON:API — flat object with two top-level keys.
        assert payload == {
            "targetDocument": "MyProj/Requirements/SRS",
            "previousPart": "MyProj/Requirements/SRS/workitem_MCPT-001",
        }

    def test_minimal_payload_with_next_part(self) -> None:
        payload = _build_move_to_document_payload(
            project_id="MyProj",
            target_space_id="_default",
            target_document_name="My Doc",
            previous_part_id=None,
            next_part_id="heading_MCPT-9",
        )

        assert payload == {
            "targetDocument": "MyProj/_default/My Doc",
            "nextPart": "MyProj/_default/My Doc/heading_MCPT-9",
        }
        # previousPart and nextPart mutually exclusive in body.
        assert "previousPart" not in payload

    def test_document_name_with_slashes_preserved_verbatim(self) -> None:
        # JSON body IDs must NOT be URL-encoded — only URL paths are.
        payload = _build_move_to_document_payload(
            project_id="MyProj",
            target_space_id="Design",
            target_document_name="Folder/Sub Doc",
            previous_part_id="workitem_MCPT-2",
            next_part_id=None,
        )

        assert payload["targetDocument"] == "MyProj/Design/Folder/Sub Doc"
        assert payload["previousPart"] == "MyProj/Design/Folder/Sub Doc/workitem_MCPT-2"

    def test_payload_omits_position_keys_when_both_none(self) -> None:
        # Omit both position keys = append at end of target document.
        payload = _build_move_to_document_payload(
            project_id="MyProj",
            target_space_id="S",
            target_document_name="D",
            previous_part_id=None,
            next_part_id=None,
        )

        assert payload == {"targetDocument": "MyProj/S/D"}
        assert "previousPart" not in payload
        assert "nextPart" not in payload

    def test_helper_rejects_both_positions(self) -> None:
        with pytest.raises(ValueError, match="at most one"):
            _build_move_to_document_payload(
                project_id="MyProj",
                target_space_id="S",
                target_document_name="D",
                previous_part_id="workitem_MCPT-2",
                next_part_id="workitem_MCPT-3",
            )


class TestMoveWorkItemToDocumentPositionValidation:
    """At-most-one-of-position rule."""

    async def test_neither_position_appends_at_end(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_TO_ENDPOINT, new=endpoint):
            result = await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                target_space_id="S",
                target_document_name="D",
                previous_part_id=None,
                next_part_id=None,
                dry_run=True,
            )
        assert result.dry_run is True
        assert result.payload_preview is not None
        assert "previousPart" not in result.payload_preview
        assert "nextPart" not in result.payload_preview
        endpoint.assert_not_called()

    async def test_both_positions_raise_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with (
            patch(_TO_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="at most one"),
        ):
            await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                target_space_id="S",
                target_document_name="D",
                previous_part_id="workitem_MCPT-2",
                next_part_id="workitem_MCPT-3",
                dry_run=False,
            )
        endpoint.assert_not_called()

    async def test_previous_only_passes_validation(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await move_work_item_to_document(
            mock_ctx,
            project_id="MyProj",
            work_item_id="MCPT-1",
            target_space_id="S",
            target_document_name="D",
            previous_part_id="workitem_MCPT-2",
            next_part_id=None,
            dry_run=True,
        )
        assert result.dry_run is True

    async def test_next_only_passes_validation(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await move_work_item_to_document(
            mock_ctx,
            project_id="MyProj",
            work_item_id="MCPT-1",
            target_space_id="S",
            target_document_name="D",
            previous_part_id=None,
            next_part_id="workitem_MCPT-2",
            dry_run=True,
        )
        assert result.dry_run is True


class TestMoveWorkItemToDocumentDryRun:
    """``move_work_item_to_document`` with ``dry_run=True``."""

    async def test_dry_run_returns_payload_without_calling_endpoint(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_TO_ENDPOINT, new=endpoint):
            result = await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-42",
                target_space_id="Requirements",
                target_document_name="SRS",
                previous_part_id="workitem_MCPT-1",
                next_part_id=None,
                dry_run=True,
            )

        endpoint.assert_not_called()
        assert isinstance(result, WorkItemMoveResult)
        assert result.moved is False
        assert result.dry_run is True
        assert result.payload_preview is not None
        assert isinstance(result.payload_preview, dict)
        assert result.payload_preview["targetDocument"] == "MyProj/Requirements/SRS"


class TestMoveWorkItemToDocumentHappyPath:
    """Successful ``move_work_item_to_document`` call."""

    async def test_returns_moved_true_on_204(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_TO_ENDPOINT, new=endpoint):
            result = await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-42",
                target_space_id="Requirements",
                target_document_name="SRS",
                previous_part_id="workitem_MCPT-1",
                next_part_id=None,
                dry_run=False,
            )

        assert isinstance(result, WorkItemMoveResult)
        assert result.moved is True
        assert result.dry_run is False
        assert result.payload_preview is None

    async def test_endpoint_called_with_encoded_ids_and_body(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_TO_ENDPOINT, new=endpoint):
            await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-42",
                target_space_id="Requirements",
                target_document_name="My Doc",
                previous_part_id="workitem_MCPT-1",
                next_part_id=None,
                dry_run=False,
            )

        args = endpoint.call_args.args
        # Positional path ids are URL-encoded segments.
        assert args == ("MyProj", "MCPT-42")
        body = endpoint.call_args.kwargs["body"].to_dict()
        assert body == {
            "targetDocument": "MyProj/Requirements/My Doc",
            "previousPart": "MyProj/Requirements/My Doc/workitem_MCPT-1",
        }

    async def test_path_url_encodes_special_chars_in_project_id(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_TO_ENDPOINT, new=endpoint):
            await move_work_item_to_document(
                mock_ctx,
                project_id="My Proj",
                work_item_id="MCPT-1",
                target_space_id="S",
                target_document_name="D",
                previous_part_id="workitem_MCPT-2",
                next_part_id=None,
                dry_run=False,
            )

        args = endpoint.call_args.args
        assert args == ("My%20Proj", "MCPT-1")


class TestMoveWorkItemToDocumentErrorMapping:
    """Domain exceptions mapped at tool layer."""

    async def test_401_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.UNAUTHORIZED, "auth"))
        with patch(_TO_ENDPOINT, new=endpoint), pytest.raises(PermissionError):
            await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                target_space_id="S",
                target_document_name="D",
                previous_part_id="workitem_MCPT-2",
                next_part_id=None,
                dry_run=False,
            )

    async def test_404_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "not found"))
        with (
            patch(_TO_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="not found"),
        ):
            await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-ghost",
                target_space_id="S",
                target_document_name="D",
                previous_part_id="workitem_MCPT-2",
                next_part_id=None,
                dry_run=False,
            )

    async def test_other_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "boom")
        )
        with (
            patch(_TO_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Failed to move"),
        ):
            await move_work_item_to_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                target_space_id="S",
                target_document_name="D",
                previous_part_id="workitem_MCPT-2",
                next_part_id=None,
                dry_run=False,
            )


class TestMoveWorkItemToDocumentFieldValidation:
    """``min_length=1`` constraints on required parameters."""

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(move_work_item_to_document)
        sig = inspect.signature(move_work_item_to_document)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_work_item_id_rejects_empty_string(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("work_item_id").validate_python("")

    def test_target_space_id_rejects_empty_string(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("target_space_id").validate_python("")

    def test_target_document_name_rejects_empty_string(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("target_document_name").validate_python("")

    def test_work_item_id_accepts_non_empty(self) -> None:
        assert self._adapter_for("work_item_id").validate_python("MCPT-1") == "MCPT-1"


class TestMoveWorkItemFromDocumentDryRun:
    """``move_work_item_from_document`` with ``dry_run=True``."""

    async def test_dry_run_returns_empty_payload_without_calling_endpoint(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_FROM_ENDPOINT, new=endpoint):
            result = await move_work_item_from_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-42",
                dry_run=True,
            )

        endpoint.assert_not_called()
        assert isinstance(result, WorkItemMoveResult)
        assert result.moved is False
        assert result.dry_run is True
        # moveFromDocument has no body — payload preview = empty dict.
        assert result.payload_preview == {}


class TestMoveWorkItemFromDocumentHappyPath:
    """Successful ``move_work_item_from_document`` call."""

    async def test_returns_moved_true_on_204(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_FROM_ENDPOINT, new=endpoint):
            result = await move_work_item_from_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-42",
                dry_run=False,
            )

        assert isinstance(result, WorkItemMoveResult)
        assert result.moved is True
        assert result.dry_run is False
        assert result.payload_preview is None

    async def test_endpoint_called_with_encoded_ids_and_no_body(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_FROM_ENDPOINT, new=endpoint):
            await move_work_item_from_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-42",
                dry_run=False,
            )

        args = endpoint.call_args.args
        assert args == ("MyProj", "MCPT-42")
        # moveFromDocument takes no request body.
        assert "body" not in endpoint.call_args.kwargs

    async def test_path_url_encodes_special_chars(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_no_content())
        with patch(_FROM_ENDPOINT, new=endpoint):
            await move_work_item_from_document(
                mock_ctx,
                project_id="My Proj",
                work_item_id="MCPT-1",
                dry_run=False,
            )

        args = endpoint.call_args.args
        assert args == ("My%20Proj", "MCPT-1")


class TestMoveWorkItemFromDocumentErrorMapping:
    """Domain exceptions mapped at tool layer."""

    async def test_401_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.UNAUTHORIZED, "auth"))
        with patch(_FROM_ENDPOINT, new=endpoint), pytest.raises(PermissionError):
            await move_work_item_from_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                dry_run=False,
            )

    async def test_404_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "not found"))
        with (
            patch(_FROM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="not found"),
        ):
            await move_work_item_from_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-ghost",
                dry_run=False,
            )

    async def test_other_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "boom")
        )
        with (
            patch(_FROM_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Failed to detach"),
        ):
            await move_work_item_from_document(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                dry_run=False,
            )


class TestMoveWorkItemFromDocumentFieldValidation:
    """``min_length=1`` on required ``work_item_id`` parameter."""

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(move_work_item_from_document)
        sig = inspect.signature(move_work_item_from_document)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_work_item_id_rejects_empty_string(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("work_item_id").validate_python("")

    def test_work_item_id_accepts_non_empty(self) -> None:
        assert self._adapter_for("work_item_id").validate_python("MCPT-1") == "MCPT-1"
