# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Work item link tools — list, create, delete, and update links."""

from __future__ import annotations

import logging
from typing import Literal, cast

from fastmcp import Context
from polarion_rest_api_client import data_models as dm
from polarion_rest_api_client.open_api_client.api.linked_work_items import (
    delete_linked_work_items,
    patch_linked_work_item,
    post_linked_work_items,
)
from polarion_rest_api_client.open_api_client.models import (
    LinkedworkitemsListDeleteRequest,
    LinkedworkitemsListPostRequest,
    LinkedworkitemsSinglePatchRequest,
)
from pydantic import Field

from polarion_mcp.core.client import PolarionClient, translate_library_errors
from polarion_mcp.models import (
    JsonValue,
    PaginatedResult,
    WorkItemLink,
    WorkItemLinkRef,
    WorkItemLinksCreateResult,
    WorkItemLinksDeleteResult,
    WorkItemLinkSpec,
    WorkItemLinkUpdateResult,
    WorkItemLinkUpdateSpec,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.errors import translate_polarion_errors
from polarion_mcp.tools._shared.fields import (
    MAX_BULK_ITEMS,
    WORK_ITEM_LIST_FIELDS,
)
from polarion_mcp.tools._shared.guard import (
    guard_work_item_link_roles,
    guard_work_item_link_targets,
    partition_delete_links,
)
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    extract_created_full_ids,
    get_client,
    safe_str,
    split_module_id,
)
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page_from_flag,
)

logger = logging.getLogger("polarion_mcp.tools.links")


def _build_create_links_payload(
    *,
    source_project_id: str,
    links: list[WorkItemLinkSpec],
) -> dict[str, JsonValue]:
    """JSON:API body for bulk create-link POST; ``revision`` skipped when
    unset, ``target_project_id`` default to source.
    """
    data: list[JsonValue] = []
    for spec in links:
        tgt_proj = (
            spec.target_project_id
            if spec.target_project_id is not None
            else source_project_id
        )
        attributes: dict[str, JsonValue] = {"role": spec.role, "suspect": spec.suspect}
        if spec.revision:
            attributes["revision"] = spec.revision
        data.append(
            {
                "type": "linkedworkitems",
                "attributes": attributes,
                "relationships": {
                    "workItem": {
                        "data": {
                            "type": "workitems",
                            "id": f"{tgt_proj}/{spec.target_work_item_id}",
                        }
                    }
                },
            }
        )
    return {"data": data}


def _build_delete_links_payload(
    *,
    source_project_id: str,
    source_work_item_id: str,
    links: list[WorkItemLinkRef],
) -> tuple[list[str], dict[str, JsonValue]]:
    """(composite id list, JSON:API body) for bulk delete-link DELETE; each
    5-segment id ``<srcProj>/<srcWI>/<role>/<tgtProj>/<tgtWI>`` built from the
    structured ref.
    """
    link_ids: list[str] = []
    data: list[JsonValue] = []
    for ref in links:
        tgt_proj = (
            ref.target_project_id
            if ref.target_project_id is not None
            else source_project_id
        )
        link_id = (
            f"{source_project_id}/{source_work_item_id}/{ref.role}/"
            f"{tgt_proj}/{ref.target_work_item_id}"
        )
        link_ids.append(link_id)
        data.append({"type": "linkedworkitems", "id": link_id})
    return link_ids, {"data": data}


def _build_update_link_payload(
    *,
    source_project_id: str,
    source_work_item_id: str,
    spec: WorkItemLinkUpdateSpec,
) -> tuple[str, str, dict[str, JsonValue]]:
    """(composite id, target project id, body) for one link PATCH;
    ``suspect``/``revision`` attached only when set (omit-preserve).
    ``tgt_proj`` shared between id and endpoint path coords.
    """
    tgt_proj = (
        spec.target_project_id
        if spec.target_project_id is not None
        else source_project_id
    )
    link_id = (
        f"{source_project_id}/{source_work_item_id}/{spec.role}/"
        f"{tgt_proj}/{spec.target_work_item_id}"
    )
    attributes: dict[str, JsonValue] = {}
    if spec.revision is not None:
        attributes["revision"] = spec.revision
    if spec.suspect is not None:
        attributes["suspect"] = spec.suspect
    payload: dict[str, JsonValue] = {
        "data": {
            "type": "linkedworkitems",
            "id": link_id,
            "attributes": attributes,
        }
    }
    return link_id, tgt_proj, payload


def _work_item_link(
    link: dm.WorkItemLink,
    *,
    direction: Literal["forward", "back"],
) -> WorkItemLink:
    work_item_id = (
        link.primary_work_item_id
        if direction == "back"
        else link.secondary_work_item_id
    )
    attrs = link.additional_attributes
    space_id, document_name = split_module_id(safe_str(attrs.get("module", "")))
    return WorkItemLink(
        id=safe_str(work_item_id),
        title=safe_str(attrs.get("title", "")),
        role=safe_str(link.role) or None,
        direction=direction,
        suspect=bool(link.suspect),
        type=safe_str(attrs.get("type", "")),
        status=safe_str(attrs.get("status", "")),
        space_id=space_id,
        document_name=document_name,
    )


async def _get_forward_link_page(
    client: PolarionClient,
    *,
    project_id: str,
    work_item_id: str,
    page_size: int,
    page_number: int,
) -> PaginatedResult[WorkItemLink]:
    """Fetch one page of forward (outgoing) links."""
    with (
        translate_polarion_errors(
            action="access linked work items",
            not_found=(
                f"Work item '{work_item_id}' not found in project "
                f"'{project_id}'. "
                "Use `list_work_items` to discover valid IDs."
            ),
            runtime_detail=f"get linked work items for '{work_item_id}'",
        ),
        translate_library_errors(),
    ):
        links, has_more = await client.project(
            project_id
        ).work_items.links.async_get_multi(
            work_item_id,
            fields={
                "linkedworkitems": "@all",
                "workitems": WORK_ITEM_LIST_FIELDS,
            },
            include="workItem",
            page_size=page_size,
            page_number=page_number,
        )

    return make_page_from_flag(
        [_work_item_link(link, direction="forward") for link in links],
        has_more=has_more,
        page_number=page_number,
        page_size=page_size,
    )


async def _get_back_link_page(
    client: PolarionClient,
    *,
    project_id: str,
    work_item_id: str,
    page_size: int,
    page_number: int,
) -> PaginatedResult[WorkItemLink]:
    """Fetch one page of back (incoming) links."""
    with (
        translate_polarion_errors(
            action="access linked work items",
            not_found=(
                f"Work item '{work_item_id}' not found in project "
                f"'{project_id}'. "
                "Use `list_work_items` to discover valid IDs."
            ),
            runtime_detail=f"get backlinks for work item '{work_item_id}'",
        ),
        translate_library_errors(),
    ):
        links, has_more = await client.project(
            project_id
        ).work_items.links.async_get_backlinks(
            work_item_id,
            fields={
                "linkedworkitems": "@all",
                "workitems": WORK_ITEM_LIST_FIELDS,
            },
            include="workItem",
            page_size=page_size,
            page_number=page_number,
        )

    return make_page_from_flag(
        [_work_item_link(link, direction="back") for link in links],
        has_more=has_more,
        page_number=page_number,
        page_size=page_size,
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_work_item_links(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    work_item_id: str = Field(description="Work item ID (e.g. 'MCPT-001')."),
    direction: Literal["forward", "back"] = "forward",
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[WorkItemLink]:
    """List a work item's links, one direction per call.

    Forward links name outgoing targets; back links name source work items that
    point at this item. Target metadata fields stay empty; fetch the work item
    details when needed.
    """
    client = get_client(ctx)

    if direction == "forward":
        return await _get_forward_link_page(
            client,
            project_id=project_id,
            work_item_id=work_item_id,
            page_size=page_size,
            page_number=page_number,
        )
    return await _get_back_link_page(
        client,
        project_id=project_id,
        work_item_id=work_item_id,
        page_size=page_size,
        page_number=page_number,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Additive: non-destructive, non-idempotent (duplicate role+target 409s).
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def create_work_item_links(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Source work item's project ID."),
    work_item_id: str = Field(
        min_length=1,
        description="Source work item ID.",
    ),
    links: list[WorkItemLinkSpec] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description="Links to create under the source work item (1-50).",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> WorkItemLinksCreateResult:
    """Create 1-50 outgoing links from one source work item, atomically.

    Role and target existence are validated before writing. Per spec:
    target_project_id defaults to the source, revision pins (else HEAD),
    suspect flags re-review. A duplicate role+target rolls back the whole
    batch — re-query list_work_item_links before retrying. link_ids are the
    delete-path ids, input order.

    Phantom success: a document-attached source already has an auto-created
    heading link; a NEW same-role link reports created but is NOT
    persisted — verify with list_work_item_links.
    """
    payload = _build_create_links_payload(
        source_project_id=project_id,
        links=links,
    )

    client = get_client(ctx)
    await guard_work_item_link_targets(client, project_id, links)
    await guard_work_item_link_roles(client, project_id, [spec.role for spec in links])

    if dry_run:
        return WorkItemLinksCreateResult(
            created=False,
            dry_run=True,
            link_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="create work item links",
        not_found=(
            f"Work item '{work_item_id}' not found in project '{project_id}'. "
            "Use `list_work_items` to discover valid IDs."
        ),
    ):
        result = await post_linked_work_items.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(work_item_id),
            client=client.api,
            body=LinkedworkitemsListPostRequest.from_dict(
                cast(dict[str, object], payload)
            ),
        )
        response = client.unwrap(result).to_dict()

    # Composite link ids verbatim = path ids for later PATCH / DELETE.
    link_ids = extract_created_full_ids(
        response, expected_count=len(links), list_tool="list_work_item_links"
    )

    return WorkItemLinksCreateResult(
        created=True,
        dry_run=False,
        link_ids=link_ids,
        payload_preview=None,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Destructive but idempotent: unmatched ids ignored, 204 regardless.
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def delete_work_item_links(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Source work item's project ID."),
    work_item_id: str = Field(
        min_length=1,
        description="Source work item ID.",
    ),
    links: list[WorkItemLinkRef] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description="Existing outgoing links to delete (1-50).",
    ),
    dry_run: bool = Field(
        default=False,
        description=(
            "Preview payload without deleting; the pre-read still queries Polarion."
        ),
    ),
) -> WorkItemLinksDeleteResult:
    """Delete 1-50 outgoing links from one source work item.

    Outgoing only — delete a back link from its source item instead. Refs
    from list_work_item_links(direction="forward") or a prior create. Stale
    refs never fail: results split into deleted_link_ids /
    not_found_link_ids.
    """
    link_ids, payload = _build_delete_links_payload(
        source_project_id=project_id,
        source_work_item_id=work_item_id,
        links=links,
    )

    client = get_client(ctx)
    deleted_link_ids, not_found_link_ids = await partition_delete_links(
        client, project_id, work_item_id, link_ids
    )

    if dry_run:
        return WorkItemLinksDeleteResult(
            deleted=False,
            dry_run=True,
            link_ids=link_ids,
            deleted_link_ids=deleted_link_ids,
            not_found_link_ids=not_found_link_ids,
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="delete work item links",
        not_found=(
            f"Source work item '{work_item_id}' not found in project "
            f"'{project_id}'. A nonexistent link target is ignored silently, so "
            f"this means the source work item itself is absent -- use "
            f"`list_work_items` to find valid ids."
        ),
    ):
        result = await delete_linked_work_items.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(work_item_id),
            client=client.api,
            body=LinkedworkitemsListDeleteRequest.from_dict(
                cast(dict[str, object], payload)
            ),
        )
        client.check(result)

    return WorkItemLinksDeleteResult(
        deleted=True,
        dry_run=False,
        link_ids=link_ids,
        deleted_link_ids=deleted_link_ids,
        not_found_link_ids=not_found_link_ids,
        payload_preview=None,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Non-destructive, non-idempotent (re-PATCH still bump revision).
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def update_work_item_link(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(min_length=1, description="Source work item's project ID."),
    work_item_id: str = Field(
        min_length=1,
        description="Source work item ID.",
    ),
    role: str = Field(min_length=1, description="Role id of the existing link."),
    target_work_item_id: str = Field(
        min_length=1,
        description="Target work item ID.",
    ),
    target_project_id: str | None = Field(
        default=None,
        description="Defaults to the source's project.",
    ),
    suspect: bool | None = Field(
        default=None,
        description="New suspect flag; None = unchanged.",
    ),
    revision: str | None = Field(
        default=None,
        description="New revision pin; None = unchanged.",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without calling Polarion.",
    ),
) -> WorkItemLinkUpdateResult:
    """Set suspect and/or revision on one existing outgoing link.

    Identify the link via list_work_item_links(direction="forward") — role +
    target address one link; copy the role exactly as listed. None =
    unchanged; at least one of suspect / revision required. One link per
    call.
    """
    if suspect is None and revision is None:
        raise ValueError(
            "at least one of `suspect` / `revision` must be set;"
            " an all-None spec would produce an empty PATCH body."
        )

    spec = WorkItemLinkUpdateSpec(
        role=role,
        target_work_item_id=target_work_item_id,
        target_project_id=target_project_id,
        suspect=suspect,
        revision=revision,
    )
    link_id, tgt_proj, payload = _build_update_link_payload(
        source_project_id=project_id,
        source_work_item_id=work_item_id,
        spec=spec,
    )

    if dry_run:
        return WorkItemLinkUpdateResult(
            updated=False,
            dry_run=True,
            link_id=link_id,
            payload_preview=payload,
        )

    client = get_client(ctx)
    with translate_polarion_errors(
        action="update work item link",
        not_found=(
            f"Link '{link_id}' not found -- check role/target via "
            f"`list_work_item_links`."
        ),
        runtime_detail=f"update work item link '{link_id}'",
    ):
        result = await patch_linked_work_item.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(work_item_id),
            encode_path_segment(spec.role),
            encode_path_segment(tgt_proj),
            encode_path_segment(spec.target_work_item_id),
            client=client.api,
            body=LinkedworkitemsSinglePatchRequest.from_dict(
                cast(dict[str, object], payload)
            ),
        )
        client.check(result)

    return WorkItemLinkUpdateResult(
        updated=True,
        dry_run=False,
        link_id=link_id,
        payload_preview=None,
    )
