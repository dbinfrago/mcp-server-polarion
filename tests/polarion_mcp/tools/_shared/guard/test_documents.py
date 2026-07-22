# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Document guard tests: enum args and custom-field keys/values."""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    DocumentAttachmentsListGetResponse,
    EnumOptionsActionResponseBody,
    WorkitemsListGetResponse,
)
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.tools._shared import cache as cache_mod
from polarion_mcp.tools._shared.cache import (
    store_document_type_custom_keys,
)
from polarion_mcp.tools._shared.guard import (
    guard_document_attachment_refs,
    guard_document_comment_attachment_refs,
    guard_document_custom_fields,
    guard_document_enums,
)
from polarion_mcp.tools._shared.guard.documents import (
    _check_document_custom_keys,
)
from tests.polarion_mcp.tools._shared.guard._builders import (
    attachments_response,
    enum_response,
)

_DOCUMENT_ENUM_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums."
    "get_available_enum_options_for_document_type.asyncio_detailed"
)
_WORKITEMS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.documents.get_work_items.asyncio_detailed"
)
_ATTACHMENTS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.documents."
    "get_document_attachments.asyncio_detailed"
)


def _ok[ModelT](model: ModelT) -> Response[ModelT]:
    return Response(status_code=HTTPStatus.OK, content=b"", headers={}, parsed=model)


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    return Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )


def _enum_endpoint(ids: list[str]) -> AsyncMock:
    model = EnumOptionsActionResponseBody.from_dict(enum_response(ids))
    return AsyncMock(return_value=_ok(model))


def _workitems_endpoint(body: dict[str, object]) -> AsyncMock:
    return AsyncMock(return_value=_ok(WorkitemsListGetResponse.from_dict(body)))


def _attachments_body(short_ids: list[str]) -> dict[str, object]:
    body = attachments_response(short_ids, meta=False)
    data = body["data"]
    assert isinstance(data, list)
    for entry in data:
        assert isinstance(entry, dict)
        entry["type"] = "document_attachments"
    return body


def _attachments_endpoint(short_ids: list[str]) -> AsyncMock:
    model = DocumentAttachmentsListGetResponse.from_dict(_attachments_body(short_ids))
    return AsyncMock(return_value=_ok(model))


def _endpoint_error(status: HTTPStatus, detail: str) -> AsyncMock:
    return AsyncMock(return_value=_error(status, detail))


def _assert_no_client_get(mock_client: MagicMock) -> None:
    assert not hasattr(mock_client, "get")


class TestGuardDocumentEnums:
    """Validation of document type / status."""

    async def test_listed_value_passes(self, mock_client: MagicMock) -> None:
        endpoint = _enum_endpoint(["systemRequirementSpecification"])

        with patch(_DOCUMENT_ENUM_ENDPOINT, new=endpoint):
            await guard_document_enums(
                mock_client,
                "P",
                "systemRequirementSpecification",
                type="systemRequirementSpecification",
            )

    async def test_unlisted_value_raises(self, mock_client: MagicMock) -> None:
        endpoint = _enum_endpoint(["systemRequirementSpecification"])

        with (
            patch(_DOCUMENT_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError) as exc,
        ):
            await guard_document_enums(
                mock_client,
                "P",
                "systemRequirementSpecification",
                type="productRequirementSpecification",
            )

        assert "productRequirementSpecification" in str(exc.value)


def _docs_list(*docs: tuple[str, dict[str, object]]) -> dict[str, object]:
    """Heading + ``include=module`` sample: one module per document in ``included``.

    ``data`` rows = bare heading placeholders, only drive pagination;
    document type + customs ride in ``included`` module resources.
    """
    return {
        "data": [{"type": "workitems"} for _ in docs],
        "included": [
            {
                "type": "documents",
                "id": f"P/_default/D{i}",
                "attributes": {"title": "t", "type": dtype, **customs},
            }
            for i, (dtype, customs) in enumerate(docs)
        ],
        "meta": {"totalCount": len(docs)},
    }


class TestGuardDocumentCustomFieldKeys:
    """Validation of ``custom_fields`` keys via the project-wide document sample."""

    async def test_no_custom_fields_short_circuits(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = AsyncMock()

        with patch(_WORKITEMS_ENDPOINT, new=endpoint):
            await guard_document_custom_fields(mock_client, "P", "generic", {})

        endpoint.assert_not_called()
        _assert_no_client_get(mock_client)

    async def test_cached_schema_passes_without_sample(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = AsyncMock()
        store_document_type_custom_keys("P", "generic", frozenset({"doc_risk"}))

        with patch(_WORKITEMS_ENDPOINT, new=endpoint):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"doc_risk": 3}
            )

        endpoint.assert_not_called()
        _assert_no_client_get(mock_client)

    async def test_sample_primes_schema_and_passes(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _workitems_endpoint(
            _docs_list(
                ("generic", {"doc_risk": 3}),
                ("generic", {"owner": "x"}),
                ("systemReqSpecification", {"version": "1.0"}),
            )
        )

        with patch(_WORKITEMS_ENDPOINT, new=endpoint):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"doc_risk": 9, "owner": "y"}
            )

        endpoint.assert_awaited_once()
        assert endpoint.call_args.args == ("P",)
        kwargs = endpoint.call_args.kwargs
        assert kwargs["query"].startswith("SQL:(")
        assert kwargs["include"] == "module"
        fields = kwargs["fields"].to_dict()
        assert fields["fields[workitems]"] == "module"
        assert fields["fields[documents]"] == "@all"
        assert kwargs["pagesize"] == 100
        assert kwargs["pagenumber"] == 1
        assert cache_mod._document_type_custom_key_cache.get(
            ("P", "systemReqSpecification")
        ) == frozenset({"version"})

    async def test_non_list_included_is_skipped_and_fails_closed(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _workitems_endpoint({"data": [{"type": "workitems"}]})

        with (
            patch(_WORKITEMS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Cannot verify custom_fields"),
        ):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"doc_risk": 1}
            )

    async def test_non_document_included_entries_are_skipped(
        self, mock_client: MagicMock
    ) -> None:
        response = _docs_list(("generic", {"doc_risk": 3}))
        included = response["included"]
        assert isinstance(included, list)
        included[:0] = [
            {"type": "workitems", "id": "P/W-1"},
            {"type": "documents", "attributes": "stray"},
            {"type": "documents", "attributes": {"title": "untyped", "ghost": 1}},
        ]
        endpoint = _workitems_endpoint(response)

        with patch(_WORKITEMS_ENDPOINT, new=endpoint):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"doc_risk": 9}
            )

    async def test_unknown_key_against_fresh_sample_rejects_without_retry(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _workitems_endpoint(_docs_list(("generic", {"doc_risk": 3})))

        with patch(_WORKITEMS_ENDPOINT, new=endpoint), pytest.raises(ValueError) as exc:
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"ghost_key": 1}
            )

        msg = str(exc.value)
        assert "ghost_key" in msg
        assert "doc_risk" in msg
        endpoint.assert_awaited_once()

    async def test_cached_schema_unknown_key_refetches_then_passes(
        self, mock_client: MagicMock
    ) -> None:
        store_document_type_custom_keys("P", "generic", frozenset({"doc_risk"}))
        endpoint = _workitems_endpoint(
            _docs_list(("generic", {"doc_risk": 3, "new_field": 1}))
        )

        with patch(_WORKITEMS_ENDPOINT, new=endpoint):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"new_field": 1}
            )

        endpoint.assert_awaited_once()

    async def test_empty_sample_fails_closed(self, mock_client: MagicMock) -> None:
        endpoint = _workitems_endpoint(_docs_list(("systemReqSpecification", {"v": 1})))

        with (
            patch(_WORKITEMS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write") as exc,
        ):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"doc_risk": 3}
            )

        msg = str(exc.value)
        assert "doc_risk" in msg
        assert "ask the user" in msg.lower()
        assert "save one" not in msg.lower()
        assert "retry" not in msg.lower()

    async def test_sample_error_blocks_write(self, mock_client: MagicMock) -> None:
        endpoint = _endpoint_error(HTTPStatus.BAD_GATEWAY, "backend down")

        with (
            patch(_WORKITEMS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"ghost_key": 1}
            )

    async def test_sample_auth_error_raises_permission_error(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _endpoint_error(HTTPStatus.FORBIDDEN, "forbidden")

        with (
            patch(_WORKITEMS_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await _check_document_custom_keys(
                mock_client, "P", "generic", {"ghost_key": 1}
            )


class TestGuardDocumentCustomFieldEnums:
    """Document-axis mirror; shared enum core exercised above."""

    @pytest.fixture(autouse=True)
    def _prime_key_schemas(self, _reset_guard_caches: None) -> None:
        store_document_type_custom_keys(
            "P", "generic", frozenset({"docRisk", "freeText"})
        )

    async def test_valid_option_id_passes(self, mock_client: MagicMock) -> None:
        endpoint = _enum_endpoint(["high", "moderate", "low"])

        with patch(_DOCUMENT_ENUM_ENDPOINT, new=endpoint):
            await guard_document_custom_fields(
                mock_client, "P", "generic", {"docRisk": "low"}
            )

    async def test_unknown_option_id_raises(self, mock_client: MagicMock) -> None:
        endpoint = _enum_endpoint(["high", "moderate", "low"])

        with (
            patch(_DOCUMENT_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match=r"'docRisk'.*'severe'"),
        ):
            await guard_document_custom_fields(
                mock_client, "P", "generic", {"docRisk": "severe"}
            )

    async def test_queries_documents_fields_endpoint(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _enum_endpoint(["high"])

        with patch(_DOCUMENT_ENUM_ENDPOINT, new=endpoint):
            await guard_document_custom_fields(
                mock_client, "P", "generic", {"docRisk": "high"}
            )

        assert endpoint.call_args.args == ("P", "docRisk")
        assert endpoint.call_args.kwargs["type_"] == "generic"
        assert endpoint.call_args.kwargs["pagesize"] == 100
        assert endpoint.call_args.kwargs["pagenumber"] == 1

    async def test_non_enum_field_defers_on_404(self, mock_client: MagicMock) -> None:
        endpoint = _endpoint_error(HTTPStatus.NOT_FOUND, "not enum")

        with patch(_DOCUMENT_ENUM_ENDPOINT, new=endpoint):
            await guard_document_custom_fields(
                mock_client, "P", "generic", {"freeText": "anything"}
            )


class TestGuardDocumentAttachmentRefs:
    """Update-path guard on ``home_page_content_html`` attachment refs."""

    async def test_no_refs_returns_without_get(self, mock_client: MagicMock) -> None:
        endpoint = AsyncMock()

        with patch(_ATTACHMENTS_ENDPOINT, new=endpoint):
            await guard_document_attachment_refs(
                mock_client, "P", "S", "D", "<p>no refs here</p>"
            )

        endpoint.assert_not_called()
        _assert_no_client_get(mock_client)

    async def test_matching_raw_ref_passes(self, mock_client: MagicMock) -> None:
        endpoint = _attachments_endpoint(["1-x.png"])

        with patch(_ATTACHMENTS_ENDPOINT, new=endpoint):
            await guard_document_attachment_refs(
                mock_client, "P", "S", "D", '<img src="attachment:1-x.png"/>'
            )

    async def test_url_encoded_token_matches_raw_id(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _attachments_endpoint(["1-test file.txt"])

        with patch(_ATTACHMENTS_ENDPOINT, new=endpoint):
            await guard_document_attachment_refs(
                mock_client,
                "P",
                "S",
                "D",
                '<img src="attachment:1-test%20file.txt"/>',
            )

    async def test_dangling_ref_rejects_naming_list_tool(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _attachments_endpoint(["1-real.png"])

        with (
            patch(_ATTACHMENTS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="list_document_attachments") as exc,
        ):
            await guard_document_attachment_refs(
                mock_client, "P", "S", "D", '<img src="attachment:1-ghost.png"/>'
            )

        assert "1-ghost.png" in str(exc.value)

    async def test_wrong_scheme_rejects_before_any_get(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = AsyncMock()

        with (
            patch(_ATTACHMENTS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="attachment") as exc,
        ):
            await guard_document_attachment_refs(
                mock_client, "P", "S", "D", '<img src="workitemimg:1-x.png"/>'
            )

        assert "workitemimg" in str(exc.value)
        endpoint.assert_not_called()
        _assert_no_client_get(mock_client)

    async def test_get_failure_blocks_write(self, mock_client: MagicMock) -> None:
        endpoint = _endpoint_error(HTTPStatus.BAD_GATEWAY, "backend down")

        with (
            patch(_ATTACHMENTS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await guard_document_attachment_refs(
                mock_client, "P", "S", "D", '<img src="attachment:1-x.png"/>'
            )

    async def test_auth_error_raises_permission_error(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _endpoint_error(HTTPStatus.FORBIDDEN, "forbidden")

        with (
            patch(_ATTACHMENTS_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await guard_document_attachment_refs(
                mock_client, "P", "S", "D", '<img src="attachment:1-x.png"/>'
            )

    async def test_get_uses_encoded_path_and_basic_fieldset(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _attachments_endpoint(["1-x.png"])

        with patch(_ATTACHMENTS_ENDPOINT, new=endpoint):
            await guard_document_attachment_refs(
                mock_client, "P", "My Space", "D", '<img src="attachment:1-x.png"/>'
            )

        assert endpoint.call_args.args == ("P", "My%20Space", "D")
        fields = endpoint.call_args.kwargs["fields"].to_dict()
        assert fields["fields[document_attachments]"] == "@basic"
        assert endpoint.call_args.kwargs["pagesize"] == 100
        assert endpoint.call_args.kwargs["pagenumber"] == 1


class TestGuardDocumentCommentAttachmentRefs:
    """Create-path guard on document comment ``text`` attachment refs."""

    async def test_matching_ref_passes_via_attachments_path(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _attachments_endpoint(["1-x.png"])

        with patch(_ATTACHMENTS_ENDPOINT, new=endpoint):
            await guard_document_comment_attachment_refs(
                mock_client, "P", "S", "D", ['<img src="attachment:1-x.png"/>']
            )

        assert endpoint.call_args.args == ("P", "S", "D")
        fields = endpoint.call_args.kwargs["fields"].to_dict()
        assert fields["fields[document_attachments]"] == "@basic"

    async def test_dangling_ref_rejects_naming_list_tool(
        self, mock_client: MagicMock
    ) -> None:
        endpoint = _attachments_endpoint(["1-real.png"])

        with (
            patch(_ATTACHMENTS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="list_document_attachments") as exc,
        ):
            await guard_document_comment_attachment_refs(
                mock_client, "P", "S", "D", ['<img src="attachment:1-ghost.png"/>']
            )

        assert "1-ghost.png" in str(exc.value)
        assert "Comment(s) on" in str(exc.value)
