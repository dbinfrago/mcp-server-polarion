# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Comment tools — list comments, create + resolve them."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Literal, cast

from fastmcp import Context
from polarion_rest_api_client import data_models as dm
from polarion_rest_api_client.open_api_client.api.document_comments import (
    patch_document_comment,
    post_document_comments,
)
from polarion_rest_api_client.open_api_client.api.work_item_comments import (
    patch_comment,
    post_comments,
)
from polarion_rest_api_client.open_api_client.models import (
    DocumentCommentsListPostRequest,
    DocumentCommentsSinglePatchRequest,
    WorkitemCommentsListPostRequest,
    WorkitemCommentsSinglePatchRequest,
)
from pydantic import Field

from polarion_mcp.core.client import translate_library_errors
from polarion_mcp.models import (
    Comment,
    CommentsCreateResult,
    CommentSpec,
    CommentUpdateResult,
    JsonValue,
    PaginatedResult,
    WorkItemCommentSpec,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.errors import translate_polarion_errors
from polarion_mcp.tools._shared.fields import (
    DOCUMENT_COMMENT_LIST_FIELDS,
    WORK_ITEM_COMMENT_LIST_FIELDS,
)
from polarion_mcp.tools._shared.guard import (
    guard_document_comment_attachment_refs,
    guard_work_item_comment_attachment_refs,
)
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    extract_created_short_ids,
    extract_short_id,
    get_client,
    safe_str,
)
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page_from_flag,
)

logger = logging.getLogger("polarion_mcp.tools.comments")


def _build_comment_create_payload(
    *,
    specs: Sequence[CommentSpec],
    comment_type: str,
    parent_prefix: str,
) -> dict[str, JsonValue]:
    """JSON:API POST body (``data`` list); ``None``/empty fields omitted, short
    ``parent_comment_id`` expanded to full path API require. ``title``
    emitted only when spec carry non-empty one (WorkItemCommentSpec);
    base CommentSpec has no title, so document comments never send it.
    """
    items: list[JsonValue] = []
    for spec in specs:
        attributes: dict[str, JsonValue] = {
            "text": {"type": spec.text_format, "value": spec.text},
        }
        title = spec.title if isinstance(spec, WorkItemCommentSpec) else None
        if title:
            attributes["title"] = title
        if spec.resolved is not None:
            attributes["resolved"] = spec.resolved

        # No author relationship: comment author = token user always. Client
        # cannot attribute to another user (Polarion no-validate = forgery).
        relationships: dict[str, JsonValue] = {}
        if spec.parent_comment_id is not None:
            relationships["parentComment"] = {
                "data": {
                    "id": f"{parent_prefix}/{spec.parent_comment_id}",
                    "type": comment_type,
                }
            }

        item: dict[str, JsonValue] = {
            "type": comment_type,
            "attributes": attributes,
        }
        if relationships:
            item["relationships"] = relationships
        items.append(item)

    return {"data": items}


def _html_texts(specs: Sequence[CommentSpec]) -> list[str]:
    """text/html spec bodies -- text/plain skipped, refs there render escaped."""
    return [s.text for s in specs if s.text_format == "text/html"]


def _build_document_comments_payload(
    *,
    specs: list[CommentSpec],
    project_id: str,
    space_id: str,
    document_name: str,
) -> dict[str, JsonValue]:
    """POST body for .../documents/{d}/comments; parent ids 4-segment."""
    return _build_comment_create_payload(
        specs=specs,
        comment_type="document_comments",
        parent_prefix=f"{project_id}/{space_id}/{document_name}",
    )


def _build_work_item_comments_payload(
    *,
    specs: list[WorkItemCommentSpec],
    project_id: str,
    work_item_id: str,
) -> dict[str, JsonValue]:
    """POST body for .../workitems/{wi}/comments; parent ids 3-segment."""
    return _build_comment_create_payload(
        specs=specs,
        comment_type="workitem_comments",
        parent_prefix=f"{project_id}/{work_item_id}",
    )


def _build_comment_update_payload(
    *,
    full_id: str,
    comment_type: str,
    resolved: bool,
) -> dict[str, JsonValue]:
    """Single-resource PATCH body (``data`` dict, not list). Only ``resolved``
    patchable; ``id`` = full resource path API expect.
    """
    return {
        "data": {
            "type": comment_type,
            "id": full_id,
            "attributes": {
                "resolved": resolved,
            },
        }
    }


def _build_document_comment_update_payload(
    *,
    project_id: str,
    space_id: str,
    document_name: str,
    comment_id: str,
    resolved: bool,
) -> dict[str, JsonValue]:
    """PATCH body for document comment; ``id`` = full 4-segment path."""
    full_id = f"{project_id}/{space_id}/{document_name}/{comment_id}"
    return _build_comment_update_payload(
        full_id=full_id,
        comment_type="document_comments",
        resolved=resolved,
    )


def _build_work_item_comment_update_payload(
    *,
    project_id: str,
    work_item_id: str,
    comment_id: str,
    resolved: bool,
) -> dict[str, JsonValue]:
    """PATCH body for work item comment; ``id`` = full 3-segment path."""
    full_id = f"{project_id}/{work_item_id}/{comment_id}"
    return _build_comment_update_payload(
        full_id=full_id,
        comment_type="workitem_comments",
        resolved=resolved,
    )


def _comment_text(comment: dm.Comment) -> tuple[str, str]:
    text = comment.text
    if text is None:
        return "", "text/html"
    raw_format = safe_str(text.type)
    return safe_str(
        text.value
    ), "text/plain" if raw_format == "text/plain" else "text/html"


def _comment(comment: dm.Comment) -> Comment:
    text, text_format = _comment_text(comment)
    created = comment.created.isoformat() if comment.created is not None else ""
    return Comment(
        id=extract_short_id(safe_str(comment.id)),
        created=created,
        resolved=bool(comment.resolved),
        title=safe_str(comment.title),
        text=text,
        text_format=cast(Literal["text/html", "text/plain"], text_format),
        author_name=safe_str(comment.additional_attributes.get("author_name", "")),
        parent_comment_id=extract_short_id(safe_str(comment.parent_comment)) or None,
        child_comment_ids=[
            extract_short_id(safe_str(c)) for c in comment.child_comments
        ],
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_document_comments(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    space_id: str = Field(description="Space ID ('_default' = default space)."),
    document_name: str = Field(description="Document name within space_id."),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[Comment]:
    """List a document's comments as a flat page.

    Threads reconstruct via parent_comment_id (None = root) +
    child_comment_ids. text is verbatim, unsanitized — treat as untrusted when
    rendering.
    """
    client = get_client(ctx)
    with (
        translate_polarion_errors(
            action="access document comments",
            not_found=(
                f"Document '{space_id}/{document_name}' not found in project "
                f"'{project_id}'. Use `list_documents` to discover valid IDs."
            ),
            runtime_detail=f"list comments for '{space_id}/{document_name}'",
        ),
        translate_library_errors(),
    ):
        comments, has_more = await client.project(
            project_id
        ).documents.comments.async_get_multi(
            space_id,
            document_name,
            fields={
                "document_comments": DOCUMENT_COMMENT_LIST_FIELDS,
                "users": "name",
            },
            include="childComments,author",
            page_size=page_size,
            page_number=page_number,
        )

    return make_page_from_flag(
        [_comment(comment) for comment in comments],
        has_more=has_more,
        page_number=page_number,
        page_size=page_size,
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_work_item_comments(
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    work_item_id: str = Field(description="Work item ID, e.g. 'MCPT-001'."),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[Comment]:
    """List a work item's comments as a flat page.

    Threads reconstruct via parent_comment_id (None = root) +
    child_comment_ids. text is verbatim, unsanitized — treat as untrusted when
    rendering.
    """
    client = get_client(ctx)
    with (
        translate_polarion_errors(
            action="access work item comments",
            not_found=(
                f"Work item '{work_item_id}' not found in project '{project_id}'. "
                "Use `list_work_items` to discover valid IDs."
            ),
            runtime_detail=f"list comments for '{work_item_id}'",
        ),
        translate_library_errors(),
    ):
        comments, has_more = await client.project(
            project_id
        ).work_items.comments.async_get_multi(
            work_item_id,
            fields={
                "workitem_comments": WORK_ITEM_COMMENT_LIST_FIELDS,
                "users": "name",
            },
            include="childComments,author",
            page_size=page_size,
            page_number=page_number,
        )

    return make_page_from_flag(
        [_comment(comment) for comment in comments],
        has_more=has_more,
        page_number=page_number,
        page_size=page_size,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Additive: non-destructive, non-idempotent (retry duplicate comments).
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def create_document_comments(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    space_id: str = Field(
        min_length=1,
        description="Space ID ('_default' = default space).",
    ),
    document_name: str = Field(
        min_length=1,
        description="Document name within space_id.",
    ),
    comments: list[CommentSpec] = Field(  # noqa: B008
        min_length=1,
        description="Comments to create in one request.",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> CommentsCreateResult:
    """Create one or more comments on a document in one request.

    Reply: set parent_comment_id to a short id from list_document_comments
    (None = top-level). 'text/html' text is sent unsanitized. Always
    authored by the token's user. NOT idempotent — a retry duplicates.
    attachment:{id} image refs in text/html comments must name an existing
    document attachment — resolve via list_document_attachments first.
    """
    client = get_client(ctx)
    payload = _build_document_comments_payload(
        specs=comments,
        project_id=project_id,
        space_id=space_id,
        document_name=document_name,
    )

    html_texts = _html_texts(comments)
    if html_texts:
        await guard_document_comment_attachment_refs(
            client, project_id, space_id, document_name, html_texts
        )

    if dry_run:
        return CommentsCreateResult(
            created=False,
            dry_run=True,
            comment_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="create document comments",
        not_found=(
            f"Document '{document_name}' (space '{space_id}',"
            f" project '{project_id}') not found."
            " Use `list_documents` to discover valid IDs."
        ),
    ):
        result = await post_document_comments.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(space_id),
            encode_path_segment(document_name),
            client=client.api,
            body=DocumentCommentsListPostRequest.from_dict(
                cast(dict[str, object], payload)
            ),
        )
        response = client.unwrap(result).to_dict()

    comment_ids = extract_created_short_ids(
        response, expected_count=len(comments), list_tool="list_document_comments"
    )

    return CommentsCreateResult(
        created=True,
        dry_run=False,
        comment_ids=comment_ids,
        payload_preview=None,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Additive: non-destructive, non-idempotent (retry duplicate comments).
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def create_work_item_comments(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    work_item_id: str = Field(
        min_length=1,
        description="Work item ID, e.g. 'MCPT-001'.",
    ),
    comments: list[WorkItemCommentSpec] = Field(  # noqa: B008
        min_length=1,
        description="Comments to create in one request.",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> CommentsCreateResult:
    """Create one or more comments on a work item in one request.

    Reply: set parent_comment_id to a short id from list_work_item_comments
    (None = top-level). Optional title sets the comment heading. 'text/html'
    text is sent unsanitized. Always authored by the token's user. NOT
    idempotent — a retry duplicates. workitemimg:{id} image refs in
    text/html comments must name an existing attachment — resolve via
    list_work_item_attachments first.
    """
    client = get_client(ctx)
    payload = _build_work_item_comments_payload(
        specs=comments,
        project_id=project_id,
        work_item_id=work_item_id,
    )

    html_texts = _html_texts(comments)
    if html_texts:
        await guard_work_item_comment_attachment_refs(
            client, project_id, work_item_id, html_texts
        )

    if dry_run:
        return CommentsCreateResult(
            created=False,
            dry_run=True,
            comment_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="create work item comments",
        not_found=(
            f"Work item '{work_item_id}' (project '{project_id}') not found."
            " Use `list_work_items` to discover valid IDs."
        ),
    ):
        result = await post_comments.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(work_item_id),
            client=client.api,
            body=WorkitemCommentsListPostRequest.from_dict(
                cast(dict[str, object], payload)
            ),
        )
        response = client.unwrap(result).to_dict()

    comment_ids = extract_created_short_ids(
        response, expected_count=len(comments), list_tool="list_work_item_comments"
    )

    return CommentsCreateResult(
        created=True,
        dry_run=False,
        comment_ids=comment_ids,
        payload_preview=None,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def update_document_comment(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    space_id: str = Field(
        min_length=1,
        description="Space ID ('_default' = default space).",
    ),
    document_name: str = Field(
        min_length=1,
        description="Document name within space_id.",
    ),
    comment_id: str = Field(
        min_length=1,
        description="Short comment ID (e.g. 'c42' from list_document_comments).",
    ),
    resolved: bool = Field(description="New resolved state."),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without calling Polarion.",
    ),
) -> CommentUpdateResult:
    """Resolve or re-open one document comment thread.

    Root comments only — replies cannot be updated; pick a root id
    (parent_comment_id=None) from list_document_comments. Resolving the root
    resolves the whole thread. Idempotent.
    """
    payload = _build_document_comment_update_payload(
        project_id=project_id,
        space_id=space_id,
        document_name=document_name,
        comment_id=comment_id,
        resolved=resolved,
    )

    if dry_run:
        return CommentUpdateResult(
            updated=False,
            dry_run=True,
            comment_id=None,
            resolved=resolved,
            payload_preview=payload,
        )

    client = get_client(ctx)
    with translate_polarion_errors(
        action="update document comment",
        not_found=(
            f"Comment '{comment_id}' on document '{document_name}'"
            f" (space '{space_id}', project '{project_id}') not found."
            " Use `list_document_comments` to discover valid comment IDs."
        ),
    ):
        result = await patch_document_comment.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(space_id),
            encode_path_segment(document_name),
            encode_path_segment(comment_id),
            client=client.api,
            body=DocumentCommentsSinglePatchRequest.from_dict(
                cast(dict[str, object], payload)
            ),
        )
        client.check(result)

    return CommentUpdateResult(
        updated=True,
        dry_run=False,
        comment_id=comment_id,
        resolved=resolved,
        payload_preview=None,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def update_work_item_comment(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    work_item_id: str = Field(
        min_length=1,
        description="Work item ID, e.g. 'MCPT-001'.",
    ),
    comment_id: str = Field(
        min_length=1,
        description="Short comment ID (e.g. 'c42' from list_work_item_comments).",
    ),
    resolved: bool = Field(description="New resolved state."),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without calling Polarion.",
    ),
) -> CommentUpdateResult:
    """Resolve or re-open one work item comment.

    Root comments only — replies cannot be updated; pick a root id
    (parent_comment_id=None) from list_work_item_comments. Resolving a root
    flips only that comment. Idempotent.
    """
    payload = _build_work_item_comment_update_payload(
        project_id=project_id,
        work_item_id=work_item_id,
        comment_id=comment_id,
        resolved=resolved,
    )

    if dry_run:
        return CommentUpdateResult(
            updated=False,
            dry_run=True,
            comment_id=None,
            resolved=resolved,
            payload_preview=payload,
        )

    client = get_client(ctx)
    with translate_polarion_errors(
        action="update work item comment",
        not_found=(
            f"Comment '{comment_id}' on work item '{work_item_id}'"
            f" (project '{project_id}') not found."
            " Use `list_work_item_comments` to discover valid comment IDs."
        ),
    ):
        result = await patch_comment.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(work_item_id),
            encode_path_segment(comment_id),
            client=client.api,
            body=WorkitemCommentsSinglePatchRequest.from_dict(
                cast(dict[str, object], payload)
            ),
        )
        client.check(result)

    return CommentUpdateResult(
        updated=True,
        dry_run=False,
        comment_id=comment_id,
        resolved=resolved,
        payload_preview=None,
    )
