# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Cross-tool invariant: every read tool URL-encodes each path segment."""

from __future__ import annotations

from collections.abc import Iterator
from http import HTTPStatus
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    DocumentCommentsListGetResponse,
    DocumentPartsListGetResponse,
    DocumentsSingleGetResponse,
    LinkedworkitemsListGetResponse,
    WorkitemsListGetResponse,
    WorkitemsSingleGetResponse,
)
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.tools._shared import cache as _cache_mod
from polarion_mcp.tools.comments import list_document_comments
from polarion_mcp.tools.documents import (
    get_document,
    list_documents,
    read_document_parts,
)
from polarion_mcp.tools.links import list_work_item_links
from polarion_mcp.tools.work_items import (
    get_work_item,
    list_work_items,
)

_DOC_LIST_ENDPOINT = "polarion_mcp.tools.documents.get_work_items.asyncio_detailed"
_DOC_GET_ENDPOINT = (
    "polarion_mcp.tools.documents.get_document_endpoint.asyncio_detailed"
)
_DOC_PARTS_ENDPOINT = "polarion_mcp.tools.documents.get_document_parts.asyncio_detailed"
_WORK_ITEM_LIST_ENDPOINT = (
    "polarion_mcp.tools.work_items.get_work_items_endpoint.asyncio_detailed"
)
_WORK_ITEM_GET_ENDPOINT = (
    "polarion_mcp.tools.work_items.get_work_item_endpoint.asyncio_detailed"
)
_LINKS_FORWARD_ENDPOINT = (
    "polarion_mcp.tools.links.get_linked_work_items.asyncio_detailed"
)
_LINKS_BACK_ENDPOINT = "polarion_mcp.tools.links.get_work_items.asyncio_detailed"
_DOC_COMMENTS_ENDPOINT = (
    "polarion_mcp.tools.comments.get_document_comments.asyncio_detailed"
)


def _ok(model_obj: object) -> Response[object]:
    return Response(
        status_code=HTTPStatus.OK, content=b"", headers={}, parsed=model_obj
    )


def _work_items_ok(body: dict[str, object]) -> Response[object]:
    return _ok(WorkitemsListGetResponse.from_dict(body))


def _work_item_ok(body: dict[str, object]) -> Response[object]:
    return _ok(WorkitemsSingleGetResponse.from_dict(body))


def _document_ok(body: dict[str, object]) -> Response[object]:
    return _ok(DocumentsSingleGetResponse.from_dict(body))


def _document_parts_ok(body: dict[str, object]) -> Response[object]:
    return _ok(DocumentPartsListGetResponse.from_dict(body))


def _links_ok(body: dict[str, object]) -> Response[object]:
    return _ok(LinkedworkitemsListGetResponse.from_dict(body))


def _doc_comments_ok(body: dict[str, object]) -> Response[object]:
    return _ok(DocumentCommentsListGetResponse.from_dict(body))


class TestReadPathEncoding:
    """Every read tool must URL-encode each path segment — unencoded reserved
    chars malform URL or allow ``../`` traversal. Pin ``encode_path_segment()``
    so a refactor cannot silently drop it.
    """

    @pytest.fixture(autouse=True)
    def _clear_doc_cache(self) -> Iterator[None]:
        _cache_mod._document_list_cache.clear()
        yield
        _cache_mod._document_list_cache.clear()

    async def test_list_documents_encodes_project_id(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_work_items_ok({"data": [], "meta": {"totalCount": 0}})
        )

        with patch(_DOC_LIST_ENDPOINT, new=endpoint):
            await list_documents(
                mock_ctx,
                project_id="My Proj",
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.args == ("My%20Proj",)

    async def test_get_document_encodes_all_segments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_document_ok(
                {"data": {"type": "documents", "attributes": {"title": "T"}}}
            )
        )

        with patch(_DOC_GET_ENDPOINT, new=endpoint):
            await get_document(
                mock_ctx,
                project_id="My Proj",
                space_id="My Space",
                document_name="My Doc",
            )

        assert endpoint.call_args.args == ("My%20Proj", "My%20Space", "My%20Doc")

    async def test_read_document_parts_encodes_all_segments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_document_parts_ok({"data": [], "meta": {"totalCount": 0}})
        )

        with patch(_DOC_PARTS_ENDPOINT, new=endpoint):
            await read_document_parts(
                mock_ctx,
                project_id="My Proj",
                space_id="My Space",
                document_name="My Doc",
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.args == ("My%20Proj", "My%20Space", "My%20Doc")

    async def test_list_work_items_encodes_project_id(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_work_items_ok({"data": [], "meta": {"totalCount": 0}})
        )

        with patch(_WORK_ITEM_LIST_ENDPOINT, new=endpoint):
            await list_work_items(
                mock_ctx,
                project_id="My Proj",
                query=None,
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.args == ("My%20Proj",)

    async def test_get_work_item_encodes_project_id_and_work_item_id(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_work_item_ok(
                {
                    "data": {
                        "type": "workitems",
                        "id": "My Proj/MCPT-1",
                        "attributes": {
                            "title": "T",
                            "type": "requirement",
                            "status": "draft",
                        },
                        "relationships": {},
                    }
                }
            )
        )

        with patch(_WORK_ITEM_GET_ENDPOINT, new=endpoint):
            await get_work_item(
                mock_ctx,
                project_id="My Proj",
                work_item_id="MCPT 1",
            )

        assert endpoint.call_args.args == ("My%20Proj", "MCPT%201")

    async def test_list_work_item_links_forward_encodes_all_segments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_links_ok({"data": [], "meta": {"totalCount": 0}})
        )

        with patch(_LINKS_FORWARD_ENDPOINT, new=endpoint):
            await list_work_item_links(
                mock_ctx,
                project_id="My Proj",
                work_item_id="MCPT 1",
                direction="forward",
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.args == ("My%20Proj", "MCPT%201")

    async def test_list_work_item_links_back_encodes_project_id(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        # work_item_id rejected by Lucene allowlist before encoding; use
        # safe id and verify only project_id encoded.
        endpoint = AsyncMock(
            return_value=_work_items_ok({"data": [], "meta": {"totalCount": 0}})
        )

        with patch(_LINKS_BACK_ENDPOINT, new=endpoint):
            await list_work_item_links(
                mock_ctx,
                project_id="My Proj",
                work_item_id="MCPT-1",
                direction="back",
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.args == ("My%20Proj",)

    async def test_list_document_comments_encodes_all_segments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_doc_comments_ok({"data": [], "meta": {"totalCount": 0}})
        )

        with patch(_DOC_COMMENTS_ENDPOINT, new=endpoint):
            await list_document_comments(
                mock_ctx,
                project_id="My Proj",
                space_id="My Space",
                document_name="My Doc",
                page_size=100,
                page_number=1,
            )

        assert endpoint.call_args.args == ("My%20Proj", "My%20Space", "My%20Doc")
