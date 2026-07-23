# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Comment tool tests."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from datetime import datetime
from http import HTTPStatus
from typing import Annotated, cast, get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from polarion_rest_api_client import data_models as dm
from polarion_rest_api_client.open_api_client.models import (
    DocumentAttachmentsListGetResponse,
    DocumentCommentsListGetResponse,
    DocumentCommentsListPostResponse,
    WorkitemAttachmentsListGetResponse,
    WorkitemCommentsListGetResponse,
    WorkitemCommentsListPostResponse,
)
from polarion_rest_api_client.open_api_client.types import Response
from pydantic import TypeAdapter, ValidationError

from polarion_mcp.core.exceptions import (
    PolarionAuthError,
    PolarionError,
    PolarionNotFoundError,
)
from polarion_mcp.models import (
    Comment,
    CommentSpec,
    CommentUpdateResult,
    PaginatedResult,
    WorkItemCommentSpec,
)
from polarion_mcp.tools.comments import (
    _build_document_comment_update_payload,
    _build_document_comments_payload,
    _build_work_item_comment_update_payload,
    _build_work_item_comments_payload,
    create_document_comments,
    create_work_item_comments,
    list_document_comments,
    list_work_item_comments,
    update_document_comment,
    update_work_item_comment,
)
from tests.polarion_mcp.tools._shared.guard._builders import (
    attachments_response,
)

_LIST_DOCUMENT_ENDPOINT = _POST_DOCUMENT_ENDPOINT = (
    "polarion_mcp.tools.comments.post_document_comments.asyncio_detailed"
)
_LIST_WORK_ITEM_ENDPOINT = _POST_WORK_ITEM_ENDPOINT = (
    "polarion_mcp.tools.comments.post_comments.asyncio_detailed"
)
_POST_DOCUMENT_ENDPOINT = (
    "polarion_mcp.tools.comments.post_document_comments.asyncio_detailed"
)
_POST_WORK_ITEM_ENDPOINT = "polarion_mcp.tools.comments.post_comments.asyncio_detailed"
_PATCH_DOCUMENT_ENDPOINT = (
    "polarion_mcp.tools.comments.patch_document_comment.asyncio_detailed"
)
_PATCH_WORK_ITEM_ENDPOINT = "polarion_mcp.tools.comments.patch_comment.asyncio_detailed"
_DOCUMENT_ATTACHMENTS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.documents."
    "get_document_attachments.asyncio_detailed"
)
_WORK_ITEM_ATTACHMENTS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.work_items."
    "get_work_item_attachments.asyncio_detailed"
)
_COMMENT_READ_RESPONSE: object = {"data": []}


def _doc_list_ok(
    body: Mapping[str, object],
) -> Response[DocumentCommentsListGetResponse]:
    global _COMMENT_READ_RESPONSE  # noqa: PLW0603
    _COMMENT_READ_RESPONSE = body
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=DocumentCommentsListGetResponse.from_dict(dict(body)),
    )


def _work_item_list_ok(
    body: Mapping[str, object],
) -> Response[WorkitemCommentsListGetResponse]:
    global _COMMENT_READ_RESPONSE  # noqa: PLW0603
    _COMMENT_READ_RESPONSE = body
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=WorkitemCommentsListGetResponse.from_dict(dict(body)),
    )


def _doc_post_ok(
    body: Mapping[str, object],
) -> Response[DocumentCommentsListPostResponse]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=DocumentCommentsListPostResponse.from_dict(dict(body)),
    )


def _work_item_post_ok(
    body: Mapping[str, object],
) -> Response[WorkitemCommentsListPostResponse]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=WorkitemCommentsListPostResponse.from_dict(dict(body)),
    )


def _doc_attachments_ok(
    body: Mapping[str, object],
) -> Response[DocumentAttachmentsListGetResponse]:
    fixed = _attachment_body_with_type(body, "document_attachments")
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=DocumentAttachmentsListGetResponse.from_dict(fixed),
    )


def _work_item_attachments_ok(
    body: Mapping[str, object],
) -> Response[WorkitemAttachmentsListGetResponse]:
    fixed = _attachment_body_with_type(body, "workitem_attachments")
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=WorkitemAttachmentsListGetResponse.from_dict(fixed),
    )


def _no_content() -> Response[object]:
    return Response(
        status_code=HTTPStatus.NO_CONTENT, content=b"", headers={}, parsed=None
    )


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    global _COMMENT_READ_RESPONSE  # noqa: PLW0603
    response = Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )
    _COMMENT_READ_RESPONSE = response
    return response


def _attachment_body_with_type(
    body: Mapping[str, object], comment_type: str
) -> dict[str, object]:
    fixed = dict(body)
    data = fixed.get("data")
    if isinstance(data, list):
        fixed["data"] = [
            {**item, "type": comment_type} if isinstance(item, dict) else item
            for item in data
        ]
    return fixed


def _comments_from_body(body: Mapping[str, object]) -> tuple[list[dm.Comment], bool]:
    comments: list[dm.Comment] = []
    included = body.get("included")
    users = (
        {
            str(item.get("id")): str(
                cast(Mapping[str, object], item.get("attributes") or {}).get("name", "")
            )
            for item in included
            if isinstance(item, dict) and item.get("type") == "users"
        }
        if isinstance(included, list)
        else {}
    )
    data = body.get("data", [])
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        attrs = cast(Mapping[str, object], item.get("attributes") or {})
        rels = cast(Mapping[str, object], item.get("relationships") or {})
        text = attrs.get("text") if isinstance(attrs, dict) else None
        author = None
        parent = None
        children: list[str] = []
        if isinstance(rels, dict):
            author_rel = cast(Mapping[str, object], rels.get("author") or {})
            parent_rel = cast(Mapping[str, object], rels.get("parentComment") or {})
            children_rel = cast(Mapping[str, object], rels.get("childComments") or {})
            author = cast(Mapping[str, object], author_rel.get("data") or {}).get("id")
            parent = cast(Mapping[str, object], parent_rel.get("data") or {}).get("id")
            child_data = children_rel.get("data") or []
            children = [str(c.get("id", "")) for c in child_data if isinstance(c, dict)]
        comments.append(
            dm.Comment(
                id=str(item.get("id", "")),
                title=str(attrs.get("title", "")) if isinstance(attrs, dict) else "",
                resolved=bool(attrs.get("resolved", False))
                if isinstance(attrs, dict)
                else False,
                text=dm.TextContent(text.get("type"), text.get("value"))
                if isinstance(text, dict)
                else None,
                created=datetime.fromisoformat(
                    str(attrs.get("created", "")).replace("Z", "+00:00")
                )
                if isinstance(attrs, dict) and attrs.get("created")
                else None,
                author=str(author) if author else None,
                parent_comment=str(parent) if parent else None,
                child_comments=children,
                additional_attributes={"author_name": users.get(str(author), "")},
            )
        )
    total = (
        (body.get("meta") or {}).get("totalCount")
        if isinstance(body.get("meta"), dict)
        else None
    )
    return comments, isinstance(total, int) and total > len(comments)


@pytest.fixture(autouse=True)
def _patch_comment_endpoints(mock_client: MagicMock):  # type: ignore[no-untyped-def]
    """Bridge old client-mock assertions to generated endpoints used by the tool."""

    mock_client.get = AsyncMock()
    mock_client.post = AsyncMock()
    mock_client.patch = AsyncMock()

    async def get_comments(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        body = await mock_client.get("/comments")
        if not isinstance(body, Mapping):
            body = _COMMENT_READ_RESPONSE
        if isinstance(body, Response):
            mock_client.unwrap(body)
            return [], False
        return _comments_from_body(body)

    project = MagicMock()
    global _COMMENT_READ_RESPONSE  # noqa: PLW0603
    _COMMENT_READ_RESPONSE = {"data": []}
    project.documents.comments.async_get_multi = AsyncMock(side_effect=get_comments)
    project.work_items.comments.async_get_multi = AsyncMock(side_effect=get_comments)
    mock_client.project = MagicMock(return_value=project)

    async def post_document(
        project_id: str, space_id: str, document_name: str, **kwargs: object
    ):  # type: ignore[no-untyped-def]
        body = await mock_client.post(
            f"/projects/{project_id}/spaces/{space_id}/documents/{document_name}/comments",
            json=kwargs["body"].to_dict(),
        )
        return _doc_post_ok(body)

    async def post_work_item(project_id: str, work_item_id: str, **kwargs: object):  # type: ignore[no-untyped-def]
        body = await mock_client.post(
            f"/projects/{project_id}/workitems/{work_item_id}/comments",
            json=kwargs["body"].to_dict(),
        )
        return _work_item_post_ok(body)

    async def patch_document(
        project_id: str,
        space_id: str,
        document_name: str,
        comment_id: str,
        **kwargs: object,
    ):  # type: ignore[no-untyped-def]
        await mock_client.patch(
            f"/projects/{project_id}/spaces/{space_id}/documents/{document_name}/comments/{comment_id}",
            json=kwargs["body"].to_dict(),
        )
        return _no_content()

    async def patch_work_item(
        project_id: str, work_item_id: str, comment_id: str, **kwargs: object
    ):  # type: ignore[no-untyped-def]
        await mock_client.patch(
            f"/projects/{project_id}/workitems/{work_item_id}/comments/{comment_id}",
            json=kwargs["body"].to_dict(),
        )
        return _no_content()

    async def get_document_attachments(*args: str, **kwargs: object):  # type: ignore[no-untyped-def]
        body = await mock_client.get("/guard/document-attachments")
        return _doc_attachments_ok(body)

    async def get_work_item_attachments(*args: str, **kwargs: object):  # type: ignore[no-untyped-def]
        body = await mock_client.get("/guard/work-item-attachments")
        return _work_item_attachments_ok(body)

    with (
        patch(_POST_DOCUMENT_ENDPOINT, new=AsyncMock(side_effect=post_document)),
        patch(_POST_WORK_ITEM_ENDPOINT, new=AsyncMock(side_effect=post_work_item)),
        patch(_PATCH_DOCUMENT_ENDPOINT, new=AsyncMock(side_effect=patch_document)),
        patch(_PATCH_WORK_ITEM_ENDPOINT, new=AsyncMock(side_effect=patch_work_item)),
        patch(
            _DOCUMENT_ATTACHMENTS_ENDPOINT,
            new=AsyncMock(side_effect=get_document_attachments),
        ),
        patch(
            _WORK_ITEM_ATTACHMENTS_ENDPOINT,
            new=AsyncMock(side_effect=get_work_item_attachments),
        ),
    ):
        yield


class TestListDocumentComments:
    """``list_document_comments`` tool."""

    async def test_returns_paginated_result(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "document_comments",
                    "id": "proj1/Design/SRS/cmt-1",
                    "attributes": {
                        "id": "cmt-1",
                        "created": "2026-04-01T12:00:00Z",
                        "resolved": False,
                        "text": {"type": "text/html", "value": "<p>Review me</p>"},
                    },
                    "relationships": {
                        "author": {
                            "data": {"type": "users", "id": "alice"},
                        },
                    },
                },
            ],
            "included": [
                {"type": "users", "id": "alice", "attributes": {"name": "Alice A"}}
            ],
            "meta": {"totalCount": 1},
        }

        with patch(
            _LIST_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_doc_list_ok(body))
        ):
            result = await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=100,
                page_number=1,
            )

        assert isinstance(result, PaginatedResult)
        assert result.total_count == 1
        assert result.page == 1
        assert result.page_size == 100
        assert result.has_more is False
        assert len(result.items) == 1

        comment = result.items[0]
        assert isinstance(comment, Comment)
        assert comment.id == "cmt-1"
        assert comment.created == "2026-04-01T12:00:00+00:00"
        assert comment.resolved is False
        assert comment.text == "<p>Review me</p>"
        assert comment.text_format == "text/html"
        assert comment.author_name == "Alice A"
        assert comment.parent_comment_id is None
        assert comment.child_comment_ids == []

    async def test_extracts_thread_relationships(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "document_comments",
                    "id": "proj1/Design/SRS/cmt-reply",
                    "attributes": {
                        "id": "cmt-reply",
                        "created": "2026-04-02T09:00:00Z",
                        "resolved": True,
                        "text": {"type": "text/html", "value": "<p>thanks</p>"},
                    },
                    "relationships": {
                        "author": {"data": {"type": "users", "id": "bob"}},
                        "parentComment": {
                            "data": {
                                "type": "document_comments",
                                "id": "proj1/Design/SRS/cmt-root",
                            },
                        },
                        "childComments": {
                            "data": [
                                {
                                    "type": "document_comments",
                                    "id": "proj1/Design/SRS/cmt-grand-1",
                                },
                                {
                                    "type": "document_comments",
                                    "id": "proj1/Design/SRS/cmt-grand-2",
                                },
                            ],
                        },
                    },
                },
            ],
            "meta": {"totalCount": 1},
        }

        with patch(
            _LIST_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_doc_list_ok(body))
        ):
            result = await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=100,
                page_number=1,
            )

        comment = result.items[0]
        assert comment.resolved is True
        assert comment.parent_comment_id == "cmt-root"
        assert comment.child_comment_ids == ["cmt-grand-1", "cmt-grand-2"]

    async def test_handles_plain_text_format(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "document_comments",
                    "id": "proj1/Design/SRS/cmt-plain",
                    "attributes": {
                        "id": "cmt-plain",
                        "created": "2026-04-03T00:00:00Z",
                        "resolved": False,
                        "text": {
                            "type": "text/plain",
                            "value": "raw <not html> text",
                        },
                    },
                    "relationships": {},
                },
            ],
            "meta": {"totalCount": 1},
        }

        with patch(
            _LIST_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_doc_list_ok(body))
        ):
            result = await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=100,
                page_number=1,
            )

        comment = result.items[0]
        assert comment.text_format == "text/plain"
        assert comment.text == "raw <not html> text"

    async def test_missing_relationships_default_to_none(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "document_comments",
                    "id": "proj1/Design/SRS/cmt-empty",
                    "attributes": {
                        "id": "cmt-empty",
                        "created": "2026-04-04T00:00:00Z",
                        "resolved": False,
                    },
                },
            ],
            "meta": {"totalCount": 1},
        }

        with patch(
            _LIST_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_doc_list_ok(body))
        ):
            result = await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=100,
                page_number=1,
            )

        comment = result.items[0]
        assert comment.parent_comment_id is None
        assert comment.child_comment_ids == []
        assert comment.text == ""
        assert comment.text_format == "text/html"

    async def test_signals_has_more_when_total_exceeds_page(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        body = {
            "data": [
                {
                    "type": "document_comments",
                    "id": f"proj1/Design/SRS/cmt-{i}",
                    "attributes": {
                        "id": f"cmt-{i}",
                        "created": "2026-04-01T00:00:00Z",
                        "resolved": False,
                        "text": {"type": "text/html", "value": "<p>x</p>"},
                    },
                    "relationships": {},
                }
                for i in range(2)
            ],
            "meta": {"totalCount": 5},
        }

        with patch(
            _LIST_DOCUMENT_ENDPOINT, new=AsyncMock(return_value=_doc_list_ok(body))
        ):
            result = await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=2,
                page_number=1,
            )

        assert result.total_count == 3
        assert result.has_more is True
        assert len(result.items) == 2

    async def test_passes_pagination_and_fieldset_params(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_doc_list_ok({"data": []}))

        with patch(_LIST_DOCUMENT_ENDPOINT, new=endpoint):
            await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="_default",
                document_name="SRS",
                page_size=25,
                page_number=3,
            )

        method = mock_client.project.return_value.documents.comments.async_get_multi
        assert method.call_count == 1
        assert method.call_args.args == ("_default", "SRS")
        fields = method.call_args.kwargs["fields"]
        assert fields["document_comments"] == (
            "created,resolved,text,author,parentComment,childComments"
        )
        assert method.call_args.kwargs["include"] == "childComments,author"
        assert fields["users"] == "name"
        assert method.call_args.kwargs["page_size"] == 25
        assert method.call_args.kwargs["page_number"] == 3

    async def test_url_encodes_space_and_document_name(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_doc_list_ok({"data": []}))

        with patch(_LIST_DOCUMENT_ENDPOINT, new=endpoint):
            await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="My Space",
                document_name="A/B Doc",
                page_size=100,
                page_number=1,
            )

        method = mock_client.project.return_value.documents.comments.async_get_multi
        assert mock_client.project.call_args.args == ("proj1",)
        assert method.call_args.args == ("My Space", "A/B Doc")

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "Not found"))

        with (
            patch(_LIST_DOCUMENT_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="Design/SRS"),
        ):
            await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=100,
                page_number=1,
            )

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "Forbidden"))

        with (
            patch(_LIST_DOCUMENT_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=100,
                page_number=1,
            )

    async def test_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Boom")
        )

        with (
            patch(_LIST_DOCUMENT_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Failed to list comments"),
        ):
            await list_document_comments(
                mock_ctx,
                project_id="proj1",
                space_id="Design",
                document_name="SRS",
                page_size=100,
                page_number=1,
            )


class TestListWorkItemComments:
    """``list_work_item_comments`` tool."""

    async def test_returns_paginated_result(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = {
            "data": [
                {
                    "type": "workitem_comments",
                    "id": "proj1/MCPT-1/cmt-1",
                    "attributes": {
                        "id": "cmt-1",
                        "created": "2026-04-01T12:00:00Z",
                        "resolved": False,
                        "title": "Needs review",
                        "text": {"type": "text/html", "value": "<p>Review me</p>"},
                    },
                    "relationships": {
                        "author": {
                            "data": {"type": "users", "id": "alice"},
                        },
                    },
                },
            ],
            "included": [
                {"type": "users", "id": "alice", "attributes": {"name": "Alice A"}}
            ],
            "meta": {"totalCount": 1},
        }

        result = await list_work_item_comments(
            mock_ctx,
            project_id="proj1",
            work_item_id="MCPT-1",
            page_size=100,
            page_number=1,
        )

        assert isinstance(result, PaginatedResult)
        assert result.total_count == 1
        assert result.page == 1
        assert result.page_size == 100
        assert result.has_more is False
        assert len(result.items) == 1

        comment = result.items[0]
        assert isinstance(comment, Comment)
        assert comment.id == "cmt-1"
        assert comment.created == "2026-04-01T12:00:00+00:00"
        assert comment.resolved is False
        assert comment.title == "Needs review"
        assert comment.text == "<p>Review me</p>"
        assert comment.text_format == "text/html"
        assert comment.author_name == "Alice A"
        assert comment.parent_comment_id is None
        assert comment.child_comment_ids == []

    async def test_extracts_thread_relationships(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = {
            "data": [
                {
                    "type": "workitem_comments",
                    "id": "proj1/MCPT-1/cmt-reply",
                    "attributes": {
                        "id": "cmt-reply",
                        "created": "2026-04-02T09:00:00Z",
                        "resolved": True,
                        "text": {"type": "text/html", "value": "<p>thanks</p>"},
                    },
                    "relationships": {
                        "author": {"data": {"type": "users", "id": "bob"}},
                        "parentComment": {
                            "data": {
                                "type": "workitem_comments",
                                "id": "proj1/MCPT-1/cmt-root",
                            },
                        },
                        "childComments": {
                            "data": [
                                {
                                    "type": "workitem_comments",
                                    "id": "proj1/MCPT-1/cmt-grand-1",
                                },
                                {
                                    "type": "workitem_comments",
                                    "id": "proj1/MCPT-1/cmt-grand-2",
                                },
                            ],
                        },
                    },
                },
            ],
            "meta": {"totalCount": 1},
        }

        result = await list_work_item_comments(
            mock_ctx,
            project_id="proj1",
            work_item_id="MCPT-1",
            page_size=100,
            page_number=1,
        )

        comment = result.items[0]
        assert comment.resolved is True
        assert comment.parent_comment_id == "cmt-root"
        assert comment.child_comment_ids == ["cmt-grand-1", "cmt-grand-2"]

    async def test_handles_plain_text_format(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = {
            "data": [
                {
                    "type": "workitem_comments",
                    "id": "proj1/MCPT-1/cmt-plain",
                    "attributes": {
                        "id": "cmt-plain",
                        "created": "2026-04-03T00:00:00Z",
                        "resolved": False,
                        "text": {
                            "type": "text/plain",
                            "value": "raw <not html> text",
                        },
                    },
                    "relationships": {},
                },
            ],
            "meta": {"totalCount": 1},
        }

        result = await list_work_item_comments(
            mock_ctx,
            project_id="proj1",
            work_item_id="MCPT-1",
            page_size=100,
            page_number=1,
        )

        comment = result.items[0]
        assert comment.text_format == "text/plain"
        assert comment.text == "raw <not html> text"

    async def test_missing_relationships_default_to_none(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = {
            "data": [
                {
                    "type": "workitem_comments",
                    "id": "proj1/MCPT-1/cmt-empty",
                    "attributes": {
                        "id": "cmt-empty",
                        "created": "2026-04-04T00:00:00Z",
                        "resolved": False,
                    },
                },
            ],
            "meta": {"totalCount": 1},
        }

        result = await list_work_item_comments(
            mock_ctx,
            project_id="proj1",
            work_item_id="MCPT-1",
            page_size=100,
            page_number=1,
        )

        comment = result.items[0]
        assert comment.parent_comment_id is None
        assert comment.child_comment_ids == []
        assert comment.title == ""
        assert comment.text == ""
        assert comment.text_format == "text/html"

    async def test_signals_has_more_when_total_exceeds_page(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = {
            "data": [
                {
                    "type": "workitem_comments",
                    "id": f"proj1/MCPT-1/cmt-{i}",
                    "attributes": {
                        "id": f"cmt-{i}",
                        "created": "2026-04-01T00:00:00Z",
                        "resolved": False,
                        "text": {"type": "text/html", "value": "<p>x</p>"},
                    },
                    "relationships": {},
                }
                for i in range(2)
            ],
            "meta": {"totalCount": 5},
        }

        result = await list_work_item_comments(
            mock_ctx,
            project_id="proj1",
            work_item_id="MCPT-1",
            page_size=2,
            page_number=1,
        )

        assert result.total_count == 3
        assert result.has_more is True
        assert len(result.items) == 2

    async def test_passes_pagination_and_fieldset_params(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = {"data": []}

        await list_work_item_comments(
            mock_ctx,
            project_id="proj1",
            work_item_id="MCPT-1",
            page_size=25,
            page_number=3,
        )

        method = mock_client.project.return_value.work_items.comments.async_get_multi
        assert method.call_count == 1
        assert method.call_args.args == ("MCPT-1",)
        fields = method.call_args.kwargs["fields"]
        assert fields["workitem_comments"] == (
            "created,resolved,title,text,author,parentComment,childComments"
        )
        assert method.call_args.kwargs["include"] == "childComments,author"
        assert fields["users"] == "name"
        assert method.call_args.kwargs["page_size"] == 25
        assert method.call_args.kwargs["page_number"] == 3

    async def test_url_encodes_work_item_id(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = {"data": []}

        await list_work_item_comments(
            mock_ctx,
            project_id="proj1",
            work_item_id="MCPT 1/2",
            page_size=100,
            page_number=1,
        )

        method = mock_client.project.return_value.work_items.comments.async_get_multi
        assert method.call_args.args == ("MCPT 1/2",)

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.side_effect = PolarionNotFoundError(
            "Not found",
            status_code=404,
        )

        with pytest.raises(ValueError, match="MCPT-1"):
            await list_work_item_comments(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-1",
                page_size=100,
                page_number=1,
            )

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.side_effect = PolarionAuthError(
            "Forbidden",
            status_code=403,
        )

        with pytest.raises(PermissionError, match="POLARION_PAT"):
            await list_work_item_comments(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-1",
                page_size=100,
                page_number=1,
            )

    async def test_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.side_effect = PolarionError(
            "Boom",
            status_code=500,
        )

        with pytest.raises(RuntimeError, match="Failed to list comments"):
            await list_work_item_comments(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-1",
                page_size=100,
                page_number=1,
            )


class TestBuildDocumentCommentsPayload:
    """Private ``_build_document_comments_payload`` helper."""

    def test_single_plain_text_spec(self) -> None:
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="hello")],
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
        )
        data = payload["data"]
        assert isinstance(data, list)
        assert len(data) == 1
        item = data[0]
        assert isinstance(item, dict)
        assert item["type"] == "document_comments"
        attrs = item["attributes"]
        assert isinstance(attrs, dict)
        assert attrs["text"] == {"type": "text/plain", "value": "hello"}
        assert "resolved" not in attrs
        assert "relationships" not in item

    def test_multiple_specs_produce_multiple_items(self) -> None:
        payload = _build_document_comments_payload(
            specs=[
                CommentSpec(text="first"),
                CommentSpec(text="second"),
            ],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        assert len(payload["data"]) == 2  # type: ignore[arg-type]

    def test_resolved_true_in_attributes(self) -> None:
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="t", resolved=True)],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert attrs["resolved"] is True  # type: ignore[index]

    def test_resolved_false_in_attributes(self) -> None:
        """Explicit False must be sent, not silently omitted like None."""
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="t", resolved=False)],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert attrs["resolved"] is False  # type: ignore[index]

    def test_resolved_none_omits_key(self) -> None:
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="t", resolved=None)],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert "resolved" not in attrs  # type: ignore[operator]

    def test_author_id_rejected(self) -> None:
        """author_id dropped: impersonation blocked; extra=forbid rejects key."""
        with pytest.raises(ValidationError):
            CommentSpec(text="t", author_id="alice")  # type: ignore[call-arg]

    def test_no_author_relationship_emitted(self) -> None:
        """Payload never carry author: comment author = token user always."""
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="t")],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        item = payload["data"][0]  # type: ignore[index]
        assert isinstance(item, dict)
        assert "author" not in item.get("relationships", {})  # type: ignore[operator]

    def test_parent_comment_full_path_composed(self) -> None:
        """Short parent_comment_id expanded to full 4-segment path."""
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="t", parent_comment_id="c1")],
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
        )
        item = payload["data"][0]  # type: ignore[index]
        assert isinstance(item, dict)
        rel = item["relationships"]["parentComment"]  # type: ignore[index]
        assert rel == {"data": {"id": "Proj/Space/Doc/c1", "type": "document_comments"}}

    def test_html_format_preserved(self) -> None:
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="<b>bold</b>", text_format="text/html")],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        text_field = payload["data"][0]["attributes"]["text"]  # type: ignore[index]
        assert text_field["type"] == "text/html"  # type: ignore[index]

    def test_payload_wrapped_in_array(self) -> None:
        payload = _build_document_comments_payload(
            specs=[CommentSpec(text="t")],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        assert isinstance(payload["data"], list)
        assert len(payload["data"]) == 1  # type: ignore[arg-type]

    def test_no_title_for_documents(self) -> None:
        """Base CommentSpec has no title field — never reach attributes."""
        spec = CommentSpec(text="t")
        assert not hasattr(spec, "title")
        payload = _build_document_comments_payload(
            specs=[spec],
            project_id="P",
            space_id="S",
            document_name="D",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert "title" not in attrs  # type: ignore[operator]


class TestCreateDocumentCommentsDryRun:
    """dry_run return preview without calling Polarion."""

    async def test_dry_run_no_post_call(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[CommentSpec(text="hello")],
            dry_run=True,
        )
        mock_client.post.assert_not_called()
        assert result.dry_run is True
        assert result.created is False
        assert result.comment_ids == []

    async def test_dry_run_payload_preview_populated(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[
                CommentSpec(text="first"),
                CommentSpec(text="second"),
            ],
            dry_run=True,
        )
        assert result.payload_preview is not None
        assert isinstance(result.payload_preview["data"], list)
        assert len(result.payload_preview["data"]) == 2  # type: ignore[arg-type]

    async def test_dry_run_with_relationships(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[CommentSpec(text="reply", parent_comment_id="c5")],
            dry_run=True,
        )
        assert result.payload_preview is not None
        item = result.payload_preview["data"][0]  # type: ignore[index]
        assert isinstance(item, dict)
        assert "parentComment" in item["relationships"]  # type: ignore[index]
        assert "author" not in item["relationships"]  # type: ignore[index]


class TestCreateDocumentCommentsHappyPath:
    """Successful creation extract and return short comment IDs."""

    async def test_returns_short_comment_ids(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [
                {"type": "document_comments", "id": "p/s/d/c42"},
                {"type": "document_comments", "id": "p/s/d/c43"},
            ]
        }
        result = await create_document_comments(
            mock_ctx,
            project_id="p",
            space_id="s",
            document_name="d",
            comments=[
                CommentSpec(text="first"),
                CommentSpec(text="second"),
            ],
            dry_run=False,
        )
        assert result.created is True
        assert result.dry_run is False
        assert result.comment_ids == ["c42", "c43"]
        assert result.payload_preview is None

    async def test_post_called_with_correct_path(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "document_comments", "id": "Proj/_default/Doc/c1"}]
        }
        await create_document_comments(
            mock_ctx,
            project_id="Proj",
            space_id="_default",
            document_name="Doc",
            comments=[CommentSpec(text="hello")],
            dry_run=False,
        )
        call_args = mock_client.post.call_args
        expected_path = "/projects/Proj/spaces/_default/documents/Doc/comments"
        assert call_args[0][0] == expected_path

    async def test_path_url_encodes_spaces(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "document_comments", "id": "P/My%20Space/My%20Doc/c1"}]
        }
        await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="My Space",
            document_name="My Doc",
            comments=[CommentSpec(text="hi")],
            dry_run=False,
        )
        call_args = mock_client.post.call_args
        assert "My%20Space" in call_args[0][0]
        assert "My%20Doc" in call_args[0][0]

    async def test_post_body_multiple_items(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [
                {"type": "document_comments", "id": "P/S/D/c1"},
                {"type": "document_comments", "id": "P/S/D/c2"},
            ]
        }
        await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[
                CommentSpec(text="one"),
                CommentSpec(text="two"),
            ],
            dry_run=False,
        )
        body = mock_client.post.call_args[1]["json"]  # type: ignore[index]
        assert len(body["data"]) == 2  # type: ignore[index]

    async def test_resolved_true_sent_in_payload(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "document_comments", "id": "P/S/D/c1"}]
        }
        await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[CommentSpec(text="done", resolved=True)],
            dry_run=False,
        )
        body = mock_client.post.call_args[1]["json"]
        assert body["data"][0]["attributes"]["resolved"] is True


class TestCreateDocumentCommentsErrors:
    """Domain exceptions map to correct public exceptions."""

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.side_effect = PolarionAuthError("auth", status_code=401)
        with pytest.raises(PermissionError, match="POLARION_PAT"):
            await create_document_comments(
                mock_ctx,
                project_id="P",
                space_id="S",
                document_name="D",
                comments=[CommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.side_effect = PolarionNotFoundError(
            "not found", status_code=404
        )
        with pytest.raises(ValueError, match="list_documents"):
            await create_document_comments(
                mock_ctx,
                project_id="P",
                space_id="S",
                document_name="D",
                comments=[CommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_other_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.side_effect = PolarionError("boom", status_code=500)
        with pytest.raises(RuntimeError, match="boom"):
            await create_document_comments(
                mock_ctx,
                project_id="P",
                space_id="S",
                document_name="D",
                comments=[CommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_empty_response_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        """201 with no IDs must raise, not silently return created=True."""
        mock_client.post.return_value = {}
        with pytest.raises(
            RuntimeError, match=r"0 ids for 1 submitted.*list_document_comments"
        ):
            await create_document_comments(
                mock_ctx,
                project_id="P",
                space_id="S",
                document_name="D",
                comments=[CommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_short_id_echo_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        """201 echoing fewer ids than submitted must raise, not short list."""
        mock_client.post.return_value = {
            "data": [{"type": "document_comments", "id": "P/S/D/1"}]
        }
        with pytest.raises(
            RuntimeError, match=r"1 ids for 2 submitted.*list_document_comments"
        ):
            await create_document_comments(
                mock_ctx,
                project_id="P",
                space_id="S",
                document_name="D",
                comments=[CommentSpec(text="hi"), CommentSpec(text="ho")],
                dry_run=False,
            )


class TestCreateDocumentCommentsAttachmentRefGuard:
    """``create_document_comments`` verify text/html refs vs live attachment
    list pre-POST; text/plain specs never guarded.
    """

    async def test_dangling_ref_raises_before_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)

        with pytest.raises(ValueError, match="list_document_attachments"):
            await create_document_comments(
                mock_ctx,
                project_id="P",
                space_id="S",
                document_name="D",
                comments=[
                    CommentSpec(
                        text='<img src="attachment:ghost.png"/>',
                        text_format="text/html",
                    )
                ],
                dry_run=False,
            )
        mock_client.post.assert_not_called()

    async def test_wrong_scheme_ref_raises_before_get(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        with pytest.raises(ValueError, match="workitemimg"):
            await create_document_comments(
                mock_ctx,
                project_id="P",
                space_id="S",
                document_name="D",
                comments=[
                    CommentSpec(
                        text='<img src="workitemimg:ghost.png"/>',
                        text_format="text/html",
                    )
                ],
                dry_run=False,
            )
        mock_client.get.assert_not_awaited()
        mock_client.post.assert_not_called()

    async def test_matching_ref_allows_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)
        mock_client.post.return_value = {
            "data": [{"type": "document_comments", "id": "P/S/D/c1"}]
        }

        result = await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[
                CommentSpec(
                    text='<img src="attachment:1-real.png"/>',
                    text_format="text/html",
                )
            ],
            dry_run=False,
        )

        assert result.created is True
        mock_client.post.assert_awaited_once()

    async def test_plain_text_ref_lookalike_skips_guard(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        """text/plain renders escaped -- scheme string never resolves,
        format filter skip the GET entirely.
        """
        mock_client.post.return_value = {
            "data": [{"type": "document_comments", "id": "P/S/D/c1"}]
        }

        result = await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[
                CommentSpec(text='<img src="attachment:ghost.png"/>'),
            ],
            dry_run=False,
        )

        assert result.created is True
        mock_client.get.assert_not_awaited()
        mock_client.post.assert_awaited_once()

    async def test_no_ref_html_spec_skips_get(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "document_comments", "id": "P/S/D/c1"}]
        }

        result = await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[
                CommentSpec(text="<p>No refs here</p>", text_format="text/html"),
            ],
            dry_run=False,
        )

        assert result.created is True
        mock_client.get.assert_not_awaited()
        mock_client.post.assert_awaited_once()

    async def test_batch_of_two_html_specs_issues_one_get(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)
        mock_client.post.return_value = {
            "data": [
                {"type": "document_comments", "id": "P/S/D/c1"},
                {"type": "document_comments", "id": "P/S/D/c2"},
            ]
        }

        await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[
                CommentSpec(
                    text='<img src="attachment:1-real.png"/>',
                    text_format="text/html",
                ),
                CommentSpec(
                    text='<img src="attachment:1-real.png"/> again',
                    text_format="text/html",
                ),
            ],
            dry_run=False,
        )

        mock_client.get.assert_awaited_once()

    async def test_dry_run_still_queries_attachments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)

        result = await create_document_comments(
            mock_ctx,
            project_id="P",
            space_id="S",
            document_name="D",
            comments=[
                CommentSpec(
                    text='<img src="attachment:1-real.png"/>',
                    text_format="text/html",
                )
            ],
            dry_run=True,
        )

        assert result.dry_run is True
        mock_client.get.assert_awaited()
        mock_client.post.assert_not_called()


class TestCreateDocumentCommentsAttachmentRefDocstringClause:
    """Lock attachment-ref validation clause into public docstring."""

    def test_docstring_names_list_document_attachments(self) -> None:
        document = create_document_comments.__doc__ or ""
        assert "list_document_attachments" in document


class TestCreateDocumentCommentsFieldValidation:
    """Field constraints on create_document_comments / CommentSpec — direct
    calls bypass FastMCP JSON Schema gate; rebuild ``TypeAdapter`` per
    parameter to prove constraint wired.
    """

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(create_document_comments)
        sig = inspect.signature(create_document_comments)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_space_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("space_id").validate_python("")

    def test_space_id_accepts_non_empty(self) -> None:
        assert self._adapter_for("space_id").validate_python("_default") == "_default"

    def test_document_name_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("document_name").validate_python("")

    def test_document_name_accepts_non_empty(self) -> None:
        assert self._adapter_for("document_name").validate_python("MySRS") == "MySRS"

    def test_spec_text_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            CommentSpec(text="")

    def test_spec_text_accepts_non_empty(self) -> None:
        spec = CommentSpec(text="hello")
        assert spec.text == "hello"

    def test_spec_default_text_format_is_plain(self) -> None:
        spec = CommentSpec(text="hello")
        assert spec.text_format == "text/plain"

    def test_comments_rejects_empty_list(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("comments").validate_python([])

    def test_comments_accepts_non_empty_list(self) -> None:
        specs = [{"text": "hello"}]
        result = self._adapter_for("comments").validate_python(specs)
        assert isinstance(result, list)
        assert len(result) == 1


class TestBuildWorkItemCommentsPayload:
    """Private ``_build_work_item_comments_payload`` helper."""

    def test_single_plain_text_spec(self) -> None:
        payload = _build_work_item_comments_payload(
            specs=[WorkItemCommentSpec(text="hello")],
            project_id="Proj",
            work_item_id="MCPT-1",
        )
        data = payload["data"]
        assert isinstance(data, list)
        assert len(data) == 1
        item = data[0]
        assert isinstance(item, dict)
        assert item["type"] == "workitem_comments"
        attrs = item["attributes"]
        assert isinstance(attrs, dict)
        assert attrs["text"] == {"type": "text/plain", "value": "hello"}
        assert "title" not in attrs
        assert "resolved" not in attrs
        assert "relationships" not in item

    def test_title_in_attributes(self) -> None:
        payload = _build_work_item_comments_payload(
            specs=[WorkItemCommentSpec(text="t", title="Heads up")],
            project_id="P",
            work_item_id="MCPT-1",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert attrs["title"] == "Heads up"  # type: ignore[index]

    def test_empty_title_omitted(self) -> None:
        """Empty title dropped, not sent as blank heading."""
        payload = _build_work_item_comments_payload(
            specs=[WorkItemCommentSpec(text="t", title="")],
            project_id="P",
            work_item_id="MCPT-1",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert "title" not in attrs  # type: ignore[operator]

    def test_resolved_false_in_attributes(self) -> None:
        """Explicit False must be sent, not silently omitted like None."""
        payload = _build_work_item_comments_payload(
            specs=[WorkItemCommentSpec(text="t", resolved=False)],
            project_id="P",
            work_item_id="MCPT-1",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert attrs["resolved"] is False  # type: ignore[index]

    def test_resolved_none_omits_key(self) -> None:
        payload = _build_work_item_comments_payload(
            specs=[WorkItemCommentSpec(text="t", resolved=None)],
            project_id="P",
            work_item_id="MCPT-1",
        )
        attrs = payload["data"][0]["attributes"]  # type: ignore[index]
        assert "resolved" not in attrs  # type: ignore[operator]

    def test_author_id_rejected(self) -> None:
        """Inherited from CommentSpec: author_id key rejected, no impersonation."""
        with pytest.raises(ValidationError):
            WorkItemCommentSpec(text="t", author_id="alice")  # type: ignore[call-arg]

    def test_parent_comment_full_path_composed(self) -> None:
        """Short parent_comment_id expanded to full 3-segment path."""
        payload = _build_work_item_comments_payload(
            specs=[WorkItemCommentSpec(text="t", parent_comment_id="c1")],
            project_id="Proj",
            work_item_id="MCPT-1",
        )
        item = payload["data"][0]  # type: ignore[index]
        assert isinstance(item, dict)
        rel = item["relationships"]["parentComment"]  # type: ignore[index]
        assert rel == {"data": {"id": "Proj/MCPT-1/c1", "type": "workitem_comments"}}

    def test_multiple_specs_produce_multiple_items(self) -> None:
        payload = _build_work_item_comments_payload(
            specs=[
                WorkItemCommentSpec(text="first"),
                WorkItemCommentSpec(text="second"),
            ],
            project_id="P",
            work_item_id="MCPT-1",
        )
        assert len(payload["data"]) == 2  # type: ignore[arg-type]


class TestCreateWorkItemCommentsDryRun:
    """dry_run return preview without calling Polarion."""

    async def test_dry_run_no_post_call(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[WorkItemCommentSpec(text="hello")],
            dry_run=True,
        )
        mock_client.post.assert_not_called()
        assert result.dry_run is True
        assert result.created is False
        assert result.comment_ids == []

    async def test_dry_run_payload_preview_populated(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[
                WorkItemCommentSpec(text="first", title="T"),
                WorkItemCommentSpec(text="second"),
            ],
            dry_run=True,
        )
        assert result.payload_preview is not None
        assert isinstance(result.payload_preview["data"], list)
        assert len(result.payload_preview["data"]) == 2  # type: ignore[arg-type]


class TestCreateWorkItemCommentsHappyPath:
    """Successful creation extract and return short comment IDs."""

    async def test_returns_short_comment_ids(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [
                {"type": "workitem_comments", "id": "p/MCPT-1/c42"},
                {"type": "workitem_comments", "id": "p/MCPT-1/c43"},
            ]
        }
        result = await create_work_item_comments(
            mock_ctx,
            project_id="p",
            work_item_id="MCPT-1",
            comments=[
                WorkItemCommentSpec(text="first"),
                WorkItemCommentSpec(text="second"),
            ],
            dry_run=False,
        )
        assert result.created is True
        assert result.dry_run is False
        assert result.comment_ids == ["c42", "c43"]
        assert result.payload_preview is None

    async def test_post_called_with_correct_path(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "workitem_comments", "id": "Proj/MCPT-1/c1"}]
        }
        await create_work_item_comments(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-1",
            comments=[WorkItemCommentSpec(text="hello")],
            dry_run=False,
        )
        call_args = mock_client.post.call_args
        assert call_args[0][0] == "/projects/Proj/workitems/MCPT-1/comments"

    async def test_path_url_encodes_special_chars(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "workitem_comments", "id": "P/MY%20WI/c1"}]
        }
        await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MY WI",
            comments=[WorkItemCommentSpec(text="hi")],
            dry_run=False,
        )
        assert "MY%20WI" in mock_client.post.call_args[0][0]

    async def test_title_sent_in_payload(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "workitem_comments", "id": "P/MCPT-1/c1"}]
        }
        await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[WorkItemCommentSpec(text="t", title="Heads up")],
            dry_run=False,
        )
        body = mock_client.post.call_args[1]["json"]
        assert body["data"][0]["attributes"]["title"] == "Heads up"


class TestCreateWorkItemCommentsErrors:
    """Domain exceptions map to correct public exceptions."""

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.side_effect = PolarionAuthError("auth", status_code=401)
        with pytest.raises(PermissionError, match="POLARION_PAT"):
            await create_work_item_comments(
                mock_ctx,
                project_id="P",
                work_item_id="MCPT-1",
                comments=[WorkItemCommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.side_effect = PolarionNotFoundError(
            "not found", status_code=404
        )
        with pytest.raises(ValueError, match="list_work_items"):
            await create_work_item_comments(
                mock_ctx,
                project_id="P",
                work_item_id="MCPT-1",
                comments=[WorkItemCommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_other_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.side_effect = PolarionError("boom", status_code=500)
        with pytest.raises(RuntimeError, match="boom"):
            await create_work_item_comments(
                mock_ctx,
                project_id="P",
                work_item_id="MCPT-1",
                comments=[WorkItemCommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_empty_response_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        """201 with no IDs must raise, not silently return created=True."""
        mock_client.post.return_value = {}
        with pytest.raises(
            RuntimeError, match=r"0 ids for 1 submitted.*list_work_item_comments"
        ):
            await create_work_item_comments(
                mock_ctx,
                project_id="P",
                work_item_id="MCPT-1",
                comments=[WorkItemCommentSpec(text="hi")],
                dry_run=False,
            )

    async def test_short_id_echo_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        """201 echoing fewer ids than submitted must raise, not short list."""
        mock_client.post.return_value = {
            "data": [{"type": "workitem_comments", "id": "P/MCPT-1/1"}]
        }
        with pytest.raises(
            RuntimeError, match=r"1 ids for 2 submitted.*list_work_item_comments"
        ):
            await create_work_item_comments(
                mock_ctx,
                project_id="P",
                work_item_id="MCPT-1",
                comments=[
                    WorkItemCommentSpec(text="hi"),
                    WorkItemCommentSpec(text="ho"),
                ],
                dry_run=False,
            )


class TestCreateWorkItemCommentsFieldValidation:
    """Field constraints on create_work_item_comments — direct calls bypass
    FastMCP JSON Schema gate; rebuild ``TypeAdapter`` per parameter to
    prove constraint wired.
    """

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(create_work_item_comments)
        sig = inspect.signature(create_work_item_comments)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_project_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("project_id").validate_python("")

    def test_work_item_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("work_item_id").validate_python("")

    def test_work_item_id_accepts_non_empty(self) -> None:
        assert self._adapter_for("work_item_id").validate_python("MCPT-1") == "MCPT-1"

    def test_comments_rejects_empty_list(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("comments").validate_python([])

    def test_comments_accepts_non_empty_list(self) -> None:
        result = self._adapter_for("comments").validate_python([{"text": "hello"}])
        assert isinstance(result, list)
        assert len(result) == 1


class TestCreateWorkItemCommentsAttachmentRefGuard:
    """``create_work_item_comments`` verify text/html refs vs live attachment
    list pre-POST; text/plain specs never guarded.
    """

    async def test_dangling_ref_raises_before_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)

        with pytest.raises(ValueError, match="list_work_item_attachments"):
            await create_work_item_comments(
                mock_ctx,
                project_id="P",
                work_item_id="MCPT-1",
                comments=[
                    WorkItemCommentSpec(
                        text='<img src="workitemimg:ghost.png"/>',
                        text_format="text/html",
                    )
                ],
                dry_run=False,
            )
        mock_client.post.assert_not_called()

    async def test_wrong_scheme_ref_raises_before_get(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        with pytest.raises(ValueError, match="attachment"):
            await create_work_item_comments(
                mock_ctx,
                project_id="P",
                work_item_id="MCPT-1",
                comments=[
                    WorkItemCommentSpec(
                        text='<img src="attachment:ghost.png"/>',
                        text_format="text/html",
                    )
                ],
                dry_run=False,
            )
        mock_client.get.assert_not_awaited()
        mock_client.post.assert_not_called()

    async def test_matching_ref_allows_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)
        mock_client.post.return_value = {
            "data": [{"type": "workitem_comments", "id": "P/MCPT-1/c1"}]
        }

        result = await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[
                WorkItemCommentSpec(
                    text='<img src="workitemimg:1-real.png"/>',
                    text_format="text/html",
                )
            ],
            dry_run=False,
        )

        assert result.created is True
        mock_client.post.assert_awaited_once()

    async def test_plain_text_ref_lookalike_skips_guard(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        """text/plain renders escaped -- scheme string never resolves,
        format filter skip the GET entirely.
        """
        mock_client.post.return_value = {
            "data": [{"type": "workitem_comments", "id": "P/MCPT-1/c1"}]
        }

        result = await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[
                WorkItemCommentSpec(text='<img src="workitemimg:ghost.png"/>'),
            ],
            dry_run=False,
        )

        assert result.created is True
        mock_client.get.assert_not_awaited()
        mock_client.post.assert_awaited_once()

    async def test_no_ref_html_spec_skips_get(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.post.return_value = {
            "data": [{"type": "workitem_comments", "id": "P/MCPT-1/c1"}]
        }

        result = await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[
                WorkItemCommentSpec(
                    text="<p>No refs here</p>", text_format="text/html"
                ),
            ],
            dry_run=False,
        )

        assert result.created is True
        mock_client.get.assert_not_awaited()
        mock_client.post.assert_awaited_once()

    async def test_batch_of_two_html_specs_issues_one_get(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)
        mock_client.post.return_value = {
            "data": [
                {"type": "workitem_comments", "id": "P/MCPT-1/c1"},
                {"type": "workitem_comments", "id": "P/MCPT-1/c2"},
            ]
        }

        await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[
                WorkItemCommentSpec(
                    text='<img src="workitemimg:1-real.png"/>',
                    text_format="text/html",
                ),
                WorkItemCommentSpec(
                    text='<img src="workitemimg:1-real.png"/> again',
                    text_format="text/html",
                ),
            ],
            dry_run=False,
        )

        mock_client.get.assert_awaited_once()

    async def test_dry_run_still_queries_attachments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.get.return_value = attachments_response(["1-real.png"], meta=False)

        result = await create_work_item_comments(
            mock_ctx,
            project_id="P",
            work_item_id="MCPT-1",
            comments=[
                WorkItemCommentSpec(
                    text='<img src="workitemimg:1-real.png"/>',
                    text_format="text/html",
                )
            ],
            dry_run=True,
        )

        assert result.dry_run is True
        mock_client.get.assert_awaited()
        mock_client.post.assert_not_called()


class TestCreateWorkItemCommentsAttachmentRefDocstringClause:
    """Lock attachment-ref validation clause into public docstring."""

    def test_docstring_names_list_work_item_attachments(self) -> None:
        document = create_work_item_comments.__doc__ or ""
        assert "list_work_item_attachments" in document


class TestBuildDocumentCommentUpdatePayload:
    """_build_document_comment_update_payload (no I/O)."""

    def _build(
        self,
        *,
        project_id: str = "Proj",
        space_id: str = "Space",
        document_name: str = "Doc",
        comment_id: str = "c42",
        resolved: bool = True,
    ) -> dict:  # type: ignore[type-arg]
        return _build_document_comment_update_payload(
            project_id=project_id,
            space_id=space_id,
            document_name=document_name,
            comment_id=comment_id,
            resolved=resolved,
        )

    def test_payload_is_dict_not_list(self) -> None:
        payload = self._build()
        assert isinstance(payload["data"], dict)
        assert not isinstance(payload["data"], list)

    def test_type_is_document_comments(self) -> None:
        payload = self._build()
        assert payload["data"]["type"] == "document_comments"  # type: ignore[index]

    def test_resolved_true_included(self) -> None:
        payload = self._build(resolved=True)
        assert payload["data"]["attributes"]["resolved"] is True  # type: ignore[index]

    def test_resolved_false_included(self) -> None:
        payload = self._build(resolved=False)
        assert payload["data"]["attributes"]["resolved"] is False  # type: ignore[index]

    def test_full_id_composed_from_four_segments(self) -> None:
        payload = self._build(
            project_id="P",
            space_id="S",
            document_name="D",
            comment_id="c42",
        )
        assert payload["data"]["id"] == "P/S/D/c42"  # type: ignore[index]

    def test_space_default_value_in_id(self) -> None:
        payload = self._build(space_id="_default")
        assert "_default" in str(payload["data"]["id"])  # type: ignore[index]


class TestUpdateDocumentCommentDryRun:
    """Dry-run path must not call client.patch."""

    async def test_dry_run_skips_patch(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        mock_client.patch.assert_not_called()

    async def test_dry_run_result_flags(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        assert isinstance(result, CommentUpdateResult)
        assert result.dry_run is True
        assert result.updated is False

    async def test_dry_run_comment_id_is_none(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        assert result.comment_id is None

    async def test_dry_run_payload_preview_populated(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        assert result.payload_preview is not None
        data = result.payload_preview["data"]
        assert data["type"] == "document_comments"  # type: ignore[index]
        assert data["attributes"]["resolved"] is True  # type: ignore[index]
        assert data["id"] == "Proj/Space/Doc/c42"  # type: ignore[index]

    async def test_dry_run_resolved_echoed_true(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        assert result.resolved is True

    async def test_dry_run_resolved_echoed_false(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=False,
            dry_run=True,
        )
        assert result.resolved is False


class TestUpdateDocumentCommentHappyPath:
    """Successful PATCH path (204 No Content)."""

    async def test_patch_called_with_correct_path(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=False,
        )
        path = mock_client.patch.call_args[0][0]
        assert path == "/projects/Proj/spaces/Space/documents/Doc/comments/c42"

    async def test_patch_body_resolved_true(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=False,
        )
        body = mock_client.patch.call_args[1]["json"]
        assert body["data"]["attributes"]["resolved"] is True

    async def test_patch_body_resolved_false(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=False,
            dry_run=False,
        )
        body = mock_client.patch.call_args[1]["json"]
        assert body["data"]["attributes"]["resolved"] is False

    async def test_returns_updated_true(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        result = await update_document_comment(
            mock_ctx,
            project_id="Proj",
            space_id="Space",
            document_name="Doc",
            comment_id="c42",
            resolved=True,
            dry_run=False,
        )
        assert isinstance(result, CommentUpdateResult)
        assert result.updated is True
        assert result.dry_run is False
        assert result.comment_id == "c42"
        assert result.resolved is True
        assert result.payload_preview is None

    async def test_path_url_encodes_segments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        await update_document_comment(
            mock_ctx,
            project_id="My Proj",
            space_id="My Space",
            document_name="My Doc",
            comment_id="c 1",
            resolved=True,
            dry_run=False,
        )
        path = mock_client.patch.call_args[0][0]
        assert "My%20Proj" in path
        assert "My%20Space" in path
        assert "My%20Doc" in path
        assert "c%201" in path


class TestUpdateDocumentCommentErrors:
    """Exception mapping for PATCH failures."""

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.side_effect = PolarionAuthError("auth", status_code=401)
        with pytest.raises(PermissionError, match="POLARION_PAT"):
            await update_document_comment(
                mock_ctx,
                project_id="Proj",
                space_id="Space",
                document_name="Doc",
                comment_id="c42",
                resolved=True,
                dry_run=False,
            )

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.side_effect = PolarionNotFoundError(
            "not found", status_code=404
        )
        with pytest.raises(ValueError, match="list_document_comments"):
            await update_document_comment(
                mock_ctx,
                project_id="Proj",
                space_id="Space",
                document_name="Doc",
                comment_id="c42",
                resolved=True,
                dry_run=False,
            )

    async def test_other_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.side_effect = PolarionError("boom", status_code=500)
        with pytest.raises(RuntimeError, match="boom"):
            await update_document_comment(
                mock_ctx,
                project_id="Proj",
                space_id="Space",
                document_name="Doc",
                comment_id="c42",
                resolved=True,
                dry_run=False,
            )


class TestBuildWorkItemCommentUpdatePayload:
    """_build_work_item_comment_update_payload (no I/O)."""

    def _build(
        self,
        *,
        project_id: str = "Proj",
        work_item_id: str = "MCPT-001",
        comment_id: str = "c42",
        resolved: bool = True,
    ) -> dict:  # type: ignore[type-arg]
        return _build_work_item_comment_update_payload(
            project_id=project_id,
            work_item_id=work_item_id,
            comment_id=comment_id,
            resolved=resolved,
        )

    def test_payload_is_dict_not_list(self) -> None:
        payload = self._build()
        assert isinstance(payload["data"], dict)
        assert not isinstance(payload["data"], list)

    def test_type_is_workitem_comments(self) -> None:
        payload = self._build()
        assert payload["data"]["type"] == "workitem_comments"  # type: ignore[index]

    def test_resolved_true_included(self) -> None:
        payload = self._build(resolved=True)
        assert payload["data"]["attributes"]["resolved"] is True  # type: ignore[index]

    def test_resolved_false_included(self) -> None:
        payload = self._build(resolved=False)
        assert payload["data"]["attributes"]["resolved"] is False  # type: ignore[index]

    def test_full_id_composed_from_three_segments(self) -> None:
        payload = self._build(
            project_id="P",
            work_item_id="W",
            comment_id="c42",
        )
        assert payload["data"]["id"] == "P/W/c42"  # type: ignore[index]


class TestUpdateWorkItemCommentDryRun:
    """Dry-run path must not call client.patch."""

    async def test_dry_run_skips_patch(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        await update_work_item_comment(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-001",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        mock_client.patch.assert_not_called()

    async def test_dry_run_result_flags(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_work_item_comment(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-001",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        assert isinstance(result, CommentUpdateResult)
        assert result.dry_run is True
        assert result.updated is False

    async def test_dry_run_comment_id_is_none(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_work_item_comment(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-001",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        assert result.comment_id is None

    async def test_dry_run_payload_preview_populated(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        result = await update_work_item_comment(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-001",
            comment_id="c42",
            resolved=True,
            dry_run=True,
        )
        assert result.payload_preview is not None
        data = result.payload_preview["data"]
        assert data["type"] == "workitem_comments"  # type: ignore[index]
        assert data["attributes"]["resolved"] is True  # type: ignore[index]
        assert data["id"] == "Proj/MCPT-001/c42"  # type: ignore[index]


class TestUpdateWorkItemCommentHappyPath:
    """Successful PATCH path (204 No Content)."""

    async def test_patch_called_with_correct_path(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        await update_work_item_comment(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-001",
            comment_id="c42",
            resolved=True,
            dry_run=False,
        )
        path = mock_client.patch.call_args[0][0]
        assert path == "/projects/Proj/workitems/MCPT-001/comments/c42"

    async def test_patch_body_three_segment_id_and_type(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        await update_work_item_comment(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-001",
            comment_id="c42",
            resolved=True,
            dry_run=False,
        )
        body = mock_client.patch.call_args[1]["json"]
        assert body["data"]["id"] == "Proj/MCPT-001/c42"
        assert body["data"]["type"] == "workitem_comments"

    async def test_returns_updated_true(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        result = await update_work_item_comment(
            mock_ctx,
            project_id="Proj",
            work_item_id="MCPT-001",
            comment_id="c42",
            resolved=False,
            dry_run=False,
        )
        assert isinstance(result, CommentUpdateResult)
        assert result.updated is True
        assert result.dry_run is False
        assert result.comment_id == "c42"
        assert result.resolved is False
        assert result.payload_preview is None

    async def test_path_url_encodes_segments(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.return_value = {}
        await update_work_item_comment(
            mock_ctx,
            project_id="My Proj",
            work_item_id="WI 1",
            comment_id="c 1",
            resolved=True,
            dry_run=False,
        )
        path = mock_client.patch.call_args[0][0]
        assert "My%20Proj" in path
        assert "WI%201" in path
        assert "c%201" in path


class TestUpdateWorkItemCommentErrors:
    """Exception mapping for PATCH failures."""

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.side_effect = PolarionAuthError("auth", status_code=401)
        with pytest.raises(PermissionError, match="POLARION_PAT"):
            await update_work_item_comment(
                mock_ctx,
                project_id="Proj",
                work_item_id="MCPT-001",
                comment_id="c42",
                resolved=True,
                dry_run=False,
            )

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.side_effect = PolarionNotFoundError(
            "not found", status_code=404
        )
        with pytest.raises(ValueError, match="list_work_item_comments"):
            await update_work_item_comment(
                mock_ctx,
                project_id="Proj",
                work_item_id="MCPT-001",
                comment_id="c42",
                resolved=True,
                dry_run=False,
            )

    async def test_other_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        mock_client.patch.side_effect = PolarionError("boom", status_code=500)
        with pytest.raises(RuntimeError, match="boom"):
            await update_work_item_comment(
                mock_ctx,
                project_id="Proj",
                work_item_id="MCPT-001",
                comment_id="c42",
                resolved=True,
                dry_run=False,
            )
