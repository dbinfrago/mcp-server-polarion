# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Work item tools — query, create, and update."""

from __future__ import annotations

import logging
from typing import Final, cast

from fastmcp import Context
from polarion_rest_api_client import data_models as dm
from polarion_rest_api_client.open_api_client.api.work_items import (
    patch_work_items,
    post_work_items,
)
from polarion_rest_api_client.open_api_client.models import (
    WorkitemsListPatchRequest,
    WorkitemsListPostRequest,
)
from polarion_rest_api_client.open_api_client.types import UNSET
from pydantic import Field

from polarion_mcp.core.client import translate_library_errors
from polarion_mcp.models import (
    Hyperlink,
    JsonValue,
    PaginatedResult,
    WorkItemCreateSpec,
    WorkItemDetail,
    WorkItemRead,
    WorkItemsCreateResult,
    WorkItemSummary,
    WorkItemsUpdateResult,
    WorkItemUpdateSpec,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.custom_fields import (
    STANDARD_WORK_ITEM_ATTRIBUTES,
    extract_custom_fields,
    merge_custom_fields,
)
from polarion_mcp.tools._shared.errors import translate_polarion_errors
from polarion_mcp.tools._shared.fields import (
    MAX_BULK_ITEMS,
)
from polarion_mcp.tools._shared.guard import (
    guard_hyperlink_roles,
    guard_work_item_attachment_refs,
    guard_work_item_custom_fields,
    guard_work_item_enums,
    reject_any_scheme_refs,
    resolve_work_item_types,
)
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    ensure_unique_ids,
    get_client,
    reraise_with_item_context,
    safe_str,
    validate_work_item_id_for_lucene,
)
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page_from_flag,
)
from polarion_mcp.tools._shared.parse import (
    extract_created_short_ids,
)
from polarion_mcp.utils import (
    html_to_markdown,
    markdown_to_html,
    polarionify_html,
    sanitize_html,
)

logger = logging.getLogger("polarion_mcp.tools.work_items")

# Sparse fieldsets for the high-level client (list keeps it lean; detail pulls
# @all for inline custom fields). ``fields[users]=name`` + ``include=`` are what
# make the library resolve author/assignee display names into
# ``additional_attributes[<rel>_name]``.
_LIST_FIELDS: Final[dict[str, str]] = {
    "workitems": "title,type,status,priority,updated,module,author",
    "users": "name",
}
# Name-resolution keys the library injects into ``additional_attributes`` next to
# real custom fields; excluded from ``custom_fields`` alongside standard attrs.
_NAME_RESOLUTION_KEYS: Final[frozenset[str]] = frozenset(
    {"author", "author_name", "assignee", "assignee_name"}
)


def _short_id(full_id: str) -> str:
    """Strip path prefix from a JSON:API id (``"p/MCPT-1"`` -> ``"MCPT-1"``)."""
    return full_id.rsplit("/", maxsplit=1)[-1] if "/" in full_id else full_id


def _wi_custom_fields(work_item: dm.WorkItem) -> dict[str, object]:
    """Custom fields = ``additional_attributes`` minus standard scalar attrs and
    the injected ``<rel>``/``<rel>_name`` resolution keys.
    """
    bag = extract_custom_fields(
        dict(work_item.additional_attributes), STANDARD_WORK_ITEM_ATTRIBUTES
    )
    return {k: v for k, v in bag.items() if k not in _NAME_RESOLUTION_KEYS}


def _wi_hyperlinks(work_item: dm.WorkItem) -> list[Hyperlink]:
    """``dm.HyperLink`` list (no-uri skipped) -> MCP ``Hyperlink`` models."""
    links: list[Hyperlink] = []
    for link in work_item.hyperlinks or []:
        if not link.uri:
            continue
        links.append(
            Hyperlink(
                role=safe_str(link.role),
                title=safe_str(link.title),
                uri=link.uri,
            )
        )
    return links


def _wi_space_and_document(work_item: dm.WorkItem) -> tuple[str, str]:
    """``(space_id, document_name)`` from the ``module`` (home_document) rel."""
    home = work_item.home_document
    if home is None:
        return ("", "")
    return (safe_str(home.module_folder), safe_str(home.module_name))


def _work_item_summary(work_item: dm.WorkItem) -> WorkItemSummary:
    """``dm.WorkItem`` (list fields) -> ``WorkItemSummary``."""
    attrs = work_item.additional_attributes
    space_id, document_name = _wi_space_and_document(work_item)
    return WorkItemSummary(
        id=safe_str(work_item.id),
        title=safe_str(work_item.title),
        type=safe_str(work_item.type),
        status=safe_str(work_item.status),
        priority=safe_str(attrs.get("priority", "")),
        updated=safe_str(attrs.get("updated", "")),
        space_id=space_id,
        document_name=document_name,
        author_name=safe_str(attrs.get("author_name", "")),
    )


def _work_item_detail(
    work_item: dm.WorkItem, *, project_id: str, fallback_id: str
) -> WorkItemDetail:
    """``dm.WorkItem`` (``@all`` + include=assignee,author) -> ``WorkItemDetail``.

    Description passes through as raw HTML for unchanged round-trip. Author and
    assignee ids are shortened; display names come from the library's
    ``<rel>_name`` resolution keys.
    """
    attrs = work_item.additional_attributes
    space_id, document_name = _wi_space_and_document(work_item)

    description_html = ""
    if work_item.description is not None:
        description_html = safe_str(work_item.description.value)

    assignee_full = attrs.get("assignee", [])
    assignee_ids = (
        [_short_id(safe_str(uid)) for uid in assignee_full]
        if isinstance(assignee_full, list)
        else []
    )
    assignee_names = attrs.get("assignee_name", [])
    if not isinstance(assignee_names, list):
        assignee_names = []

    return WorkItemDetail(
        id=safe_str(work_item.id) or fallback_id,
        title=safe_str(work_item.title),
        type=safe_str(work_item.type),
        status=safe_str(work_item.status),
        priority=safe_str(attrs.get("priority", "")),
        updated=safe_str(attrs.get("updated", "")),
        space_id=space_id,
        document_name=document_name,
        author_name=safe_str(attrs.get("author_name", "")),
        description_html=description_html,
        project_id=project_id,
        author_id=_short_id(safe_str(attrs.get("author", ""))),
        assignee_ids=assignee_ids,
        assignee_names=[safe_str(n) for n in assignee_names],
        created=safe_str(attrs.get("created", "")),
        resolution=safe_str(attrs.get("resolution", "")),
        severity=safe_str(attrs.get("severity", "")),
        outline_number=safe_str(attrs.get("outlineNumber", "")),
        hyperlinks=_wi_hyperlinks(work_item),
        custom_fields=_wi_custom_fields(work_item),
    )


def _build_work_item_resource(
    *,
    spec: WorkItemCreateSpec,
    description_html: str,
) -> dict[str, JsonValue]:
    """One ``workitems`` resource for bulk create POST; skip unset (no
    overwriting defaults). ``description_html`` arrive pre-converted.
    """
    attributes: dict[str, JsonValue] = {
        "title": spec.title,
        "type": spec.type,
    }
    if description_html:
        attributes["description"] = {
            "type": "text/html",
            "value": description_html,
        }
    if spec.status:
        attributes["status"] = spec.status
    if spec.priority:
        attributes["priority"] = spec.priority
    if spec.severity:
        attributes["severity"] = spec.severity
    if spec.due_date:
        attributes["dueDate"] = spec.due_date
    if spec.initial_estimate:
        attributes["initialEstimate"] = spec.initial_estimate
    if spec.hyperlinks:
        attributes["hyperlinks"] = [
            {"role": h.role, "title": h.title, "uri": h.uri} for h in spec.hyperlinks
        ]
    merge_custom_fields(attributes, spec.custom_fields, STANDARD_WORK_ITEM_ATTRIBUTES)

    relationships: dict[str, JsonValue] = {}
    if spec.assignee_ids:
        relationships["assignee"] = {
            "data": [{"type": "users", "id": uid} for uid in spec.assignee_ids]
        }

    resource: dict[str, JsonValue] = {
        "type": "workitems",
        "attributes": attributes,
    }
    if relationships:
        resource["relationships"] = relationships

    return resource


def _build_create_work_items_payload(
    *,
    specs: list[WorkItemCreateSpec],
    descriptions_html: list[str],
) -> dict[str, JsonValue]:
    """JSON:API body for bulk ``POST /projects/{p}/workitems``."""
    data: list[JsonValue] = [
        _build_work_item_resource(spec=spec, description_html=html)
        for spec, html in zip(specs, descriptions_html, strict=True)
    ]
    return {"data": data}


def _build_update_work_item_resource(
    *,
    project_id: str,
    spec: WorkItemUpdateSpec,
) -> dict[str, JsonValue]:
    """One ``workitems`` resource for bulk PATCH; skip unset so update
    never blank existing attribute. Spec validator guarantee at least one
    attribute or relationship survive.
    """
    attributes: dict[str, JsonValue] = {}
    if spec.title:
        attributes["title"] = spec.title
    if spec.description_html:
        attributes["description"] = {
            "type": "text/html",
            "value": spec.description_html,
        }
    if spec.status:
        attributes["status"] = spec.status
    if spec.priority:
        attributes["priority"] = spec.priority
    if spec.severity:
        attributes["severity"] = spec.severity
    if spec.due_date:
        attributes["dueDate"] = spec.due_date
    if spec.initial_estimate:
        attributes["initialEstimate"] = spec.initial_estimate
    if spec.resolution:
        attributes["resolution"] = spec.resolution
    if spec.hyperlinks:
        attributes["hyperlinks"] = [
            {"role": h.role, "title": h.title, "uri": h.uri} for h in spec.hyperlinks
        ]
    merge_custom_fields(attributes, spec.custom_fields, STANDARD_WORK_ITEM_ATTRIBUTES)

    relationships: dict[str, JsonValue] = {}
    if spec.assignee_ids:
        relationships["assignee"] = {
            "data": [{"type": "users", "id": uid} for uid in spec.assignee_ids]
        }

    resource: dict[str, JsonValue] = {
        "type": "workitems",
        "id": f"{project_id}/{spec.work_item_id}",
    }
    if attributes:
        resource["attributes"] = attributes
    if relationships:
        resource["relationships"] = relationships

    return resource


def _build_update_work_items_payload(
    *,
    project_id: str,
    specs: list[WorkItemUpdateSpec],
) -> dict[str, JsonValue]:
    """JSON:API body for bulk ``PATCH /projects/{p}/workitems``."""
    data: list[JsonValue] = [
        _build_update_work_item_resource(project_id=project_id, spec=spec)
        for spec in specs
    ]
    return {"data": data}


def _update_query_params(
    workflow_action: str | None, change_type_to: str | None
) -> dict[str, str]:
    """Request-wide PATCH query params; both apply to every item in the batch."""
    params: dict[str, str] = {}
    if workflow_action:
        params["workflowAction"] = workflow_action
    if change_type_to:
        params["changeTypeTo"] = change_type_to
    return params


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Additive: non-destructive, non-idempotent (retry duplicate).
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def create_work_items(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    items: list[WorkItemCreateSpec] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description="Work items to create in one request (1-50).",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> WorkItemsCreateResult:
    """Create 1-50 work items in one project in a single bulk request.

    Items are created free-floating — place into a document with
    move_work_item_to_document (this tool cannot). Atomic: one bad item
    rejects the whole batch.

    description is Markdown (greenfield only); later edits are raw-HTML
    round-trip via get_work_item(include_description_html=True) and
    update_work_items — formats never mix. Markdown tables get native
    Polarion styling; a paragraph starting 'Table:' directly after a table
    becomes a numbered caption widget. Enum values and custom_fields keys
    are validated on write — resolve ids via list_work_item_enum_options
    first. Returns the new work item ids.
    """
    client = get_client(ctx)
    for spec in items:
        await guard_work_item_enums(
            client,
            project_id,
            work_item_type=spec.type,
            type=spec.type,
            status=spec.status,
            severity=spec.severity,
            priority=spec.priority,
        )
    await guard_hyperlink_roles(
        client,
        project_id,
        [h.role for spec in items for h in (spec.hyperlinks or [])],
    )
    for spec in items:
        if spec.custom_fields:
            await guard_work_item_custom_fields(
                client, project_id, spec.type, spec.custom_fields
            )

    raw_descriptions_html = [
        markdown_to_html(spec.description) if spec.description else "" for spec in items
    ]
    # Guard pre-sanitize -- sanitize_html strip <img>, refs vanish after.
    reject_any_scheme_refs(raw_descriptions_html, "work item")
    descriptions_html = [
        polarionify_html(sanitize_html(raw)) if raw else ""
        for raw in raw_descriptions_html
    ]

    payload = _build_create_work_items_payload(
        specs=items,
        descriptions_html=descriptions_html,
    )

    if dry_run:
        return WorkItemsCreateResult(
            created=False,
            dry_run=True,
            work_item_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="create work items",
        not_found=(
            f"Project '{project_id}' not found. "
            "Use `list_projects` to discover valid project IDs."
        ),
    ):
        result = await post_work_items.asyncio_detailed(
            encode_path_segment(project_id),
            client=client.api,
            body=WorkitemsListPostRequest.from_dict(cast(dict[str, object], payload)),
        )
        response = client.unwrap(result).to_dict()

    new_ids = extract_created_short_ids(
        response, expected_count=len(items), list_tool="list_work_items"
    )

    return WorkItemsCreateResult(
        created=True,
        dry_run=False,
        work_item_ids=new_ids,
        payload_preview=None,
    )


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def update_work_items(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    items: list[WorkItemUpdateSpec] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description=(
            "Per-item changes (1-50). hyperlinks/assignee_ids REPLACE the "
            "stored lists — read each item first and pass full lists, not "
            "deltas."
        ),
    ),
    workflow_action: str | None = Field(
        default=None,
        description="Workflow action ID (e.g. 'close'); applies to EVERY item.",
    ),
    change_type_to: str | None = Field(
        default=None,
        description="New work-item type for EVERY item; RESETS status.",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> WorkItemsUpdateResult:
    """Update fields on 1-50 existing work items in one bulk PATCH; unset
    fields stay unchanged. hyperlinks/assignee_ids REPLACE the stored
    lists: even to add ONE entry, call get_work_item on the target BEFORE
    updating and resubmit every existing entry plus the new one — anything
    omitted is silently deleted. Atomic: one bad item rejects the whole
    batch.

    description_html is raw Polarion HTML, sent verbatim — source from
    get_work_item(include_description_html=True); greenfield bodies use
    create_work_items Markdown, formats never mix. To add a table, caption,
    image, link, or widget, call get_html_recipes first and adapt its
    template before writing description_html — hand-written table markup is
    rejected. workitemimg:{id} image refs must name an existing attachment
    — confirm via list_work_item_attachments first.

    custom_fields is partial; keys outside the type schema are rejected,
    values are not validated — resolve via list_work_item_enum_options
    first. module is not settable here — use move_work_item_to_document /
    move_work_item_from_document. workflow_action/change_type_to apply to
    EVERY item; change_type_to rescopes enums to the target type and
    resets status. Returns ids only — re-read via get_work_item if needed.
    """
    client = get_client(ctx)

    # Ids embed into the id:(...) existence query below.
    for spec in items:
        validate_work_item_id_for_lucene(spec.work_item_id)
    ensure_unique_ids((spec.work_item_id for spec in items), label="work_item_id")
    payload = _build_update_work_items_payload(project_id=project_id, specs=items)

    # One batched query resolve existence + type for every item (on dry_run
    # too, so preview raise same errors); enum options type-scoped.
    types_by_id = await resolve_work_item_types(
        client, project_id, (spec.work_item_id for spec in items)
    )

    if change_type_to:
        # Request-wide param: validate once on own axis, unprefixed — bad
        # value is no single item's fault.
        await guard_work_item_enums(
            client, project_id, work_item_type=change_type_to, type=change_type_to
        )

    for index, spec in enumerate(items):
        # change_type_to retype in same PATCH — enums + customs scope to new type.
        effective_type = change_type_to or types_by_id.get(spec.work_item_id, "")
        with reraise_with_item_context(index, spec.work_item_id):
            if spec.status or spec.severity or spec.priority or spec.resolution:
                await guard_work_item_enums(
                    client,
                    project_id,
                    work_item_type=effective_type or "~",
                    status=spec.status,
                    severity=spec.severity,
                    priority=spec.priority,
                    resolution=spec.resolution,
                )
            if spec.custom_fields:
                await guard_work_item_custom_fields(
                    client, project_id, effective_type, spec.custom_fields
                )
            if spec.hyperlinks:
                # Per item (option cache make repeats free) so bad role
                # attribute to its batch position like other guards.
                await guard_hyperlink_roles(
                    client, project_id, [h.role for h in spec.hyperlinks]
                )
            if spec.description_html:
                await guard_work_item_attachment_refs(
                    client, project_id, spec.work_item_id, spec.description_html
                )

    query_params = _update_query_params(workflow_action, change_type_to)

    if dry_run:
        preview: dict[str, JsonValue] = dict(payload)
        if query_params:
            preview["query_params"] = cast("dict[str, JsonValue]", dict(query_params))
        return WorkItemsUpdateResult(
            updated=False,
            dry_run=True,
            work_item_ids=[],
            payload_preview=preview,
        )

    with translate_polarion_errors(
        action="update work items",
        # Race fallback: existence verified above — PATCH 404 = batch changed
        # under us.
        not_found=(
            f"A work item in the batch was not found in project '{project_id}'. "
            "Use `list_work_items` to discover valid IDs."
        ),
    ):
        result = await patch_work_items.asyncio_detailed(
            encode_path_segment(project_id),
            client=client.api,
            body=WorkitemsListPatchRequest.from_dict(cast(dict[str, object], payload)),
            workflow_action=workflow_action if workflow_action else UNSET,
            change_type_to=change_type_to if change_type_to else UNSET,
        )
        client.check(result)

    return WorkItemsUpdateResult(
        updated=True,
        dry_run=False,
        work_item_ids=[spec.work_item_id for spec in items],
        payload_preview=None,
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_work_items(
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    query: str | None = Field(
        default=None,
        description=(
            "Optional Lucene filter (e.g. 'type:requirement', 'title:SRS*') "
            "OR a 'SQL:(...)' prefix for native SQL."
        ),
    ),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[WorkItemSummary]:
    """List / search work items in a project.

    Leading Lucene wildcards are rejected; module and body text are NOT
    Lucene-indexed — scope by document via SQL:(...) or
    read_document_parts, never a Lucene module term. For SQL:(...), call
    get_sql_query_recipes first and adapt a recipe — never hand-write SQL.
    For one known id, use get_work_item instead of scanning.
    """
    client = get_client(ctx)
    with (
        translate_polarion_errors(
            action="list work items",
            not_found=(
                f"Project '{project_id}' not found. "
                "Use `list_projects` to discover valid project IDs."
            ),
        ),
        translate_library_errors(),
    ):
        work_items, has_more = await client.project(
            project_id
        ).work_items.async_get_multi(
            query or "",
            fields=_LIST_FIELDS,
            # include author -> resolve display name into additional_attributes.
            include="author",
            page_size=page_size,
            page_number=page_number,
        )

    items = [_work_item_summary(wi) for wi in work_items]
    return make_page_from_flag(
        items, has_more=has_more, page_number=page_number, page_size=page_size
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def get_work_item(
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    work_item_id: str = Field(description="Work item ID (e.g. 'MCPT-001')."),
    include_description_html: bool = Field(
        default=False,
        description="Fill description_html with raw HTML for round-trip editing.",
    ),
) -> WorkItemDetail:
    """Get full details of one work item by ID.

    include_description_html=True fills description_html with raw HTML — the
    required source for update_work_items description_html. Never feed back
    a blanked (flag=False) body.
    """
    client = get_client(ctx)
    with (
        translate_polarion_errors(
            action="access work item",
            not_found=(
                f"Work item '{work_item_id}' not found in project "
                f"'{project_id}'. "
                "Use `list_work_items` to discover valid IDs."
            ),
            runtime_detail=f"get work item '{work_item_id}'",
        ),
        translate_library_errors(),
    ):
        # async_get hard-codes @all + fields[users]=name internally; only
        # include controls whether user names get resolved.
        work_item = await client.project(project_id).work_items.async_get(
            work_item_id,
            include="assignee,author",
        )

    if work_item is None:
        # Library returns None only for a well-formed empty body; a genuine
        # missing item raises 404 (translated above). Treat as not found.
        raise ValueError(
            f"Work item '{work_item_id}' not found in project '{project_id}'. "
            "Use `list_work_items` to discover valid IDs."
        )

    detail = _work_item_detail(
        work_item, project_id=project_id, fallback_id=work_item_id
    )
    if not include_description_html:
        # Body always travel over wire; blank it per the False contract.
        detail = detail.model_copy(update={"description_html": ""})
    return detail


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def read_work_item(
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    work_item_id: str = Field(description="Work item ID (e.g. 'MCPT-001')."),
) -> WorkItemRead:
    """Read one work item with its body rendered as Markdown.

    Synthesis output — collapses Polarion anchors; NEVER feed it to
    update_work_items. Edits round-trip via
    get_work_item(include_description_html=True) instead.
    """
    # Pull raw HTML from get_work_item — conversion need no second round trip.
    detail = await get_work_item(
        ctx,
        project_id=project_id,
        work_item_id=work_item_id,
        include_description_html=True,
    )
    description = (
        html_to_markdown(detail.description_html) if detail.description_html else ""
    )
    return WorkItemRead(
        **detail.model_dump(exclude={"description_html"}),
        description=description,
    )
