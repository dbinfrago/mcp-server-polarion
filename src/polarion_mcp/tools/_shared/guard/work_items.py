# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Work-item write guards: enum args, custom-field keys/values, bulk id/type
resolution.
"""

from __future__ import annotations

from collections.abc import Iterable

from polarion_rest_api_client.open_api_client.api.work_item_attachments import (
    get_work_item_attachments,
)
from polarion_rest_api_client.open_api_client.api.work_items import (
    get_work_items,
)
from polarion_rest_api_client.open_api_client.models import SparseFields

from polarion_mcp.core.client import PolarionClient
from polarion_mcp.core.exceptions import PolarionNotFoundError
from polarion_mcp.tools._shared.cache import (
    get_work_item_custom_keys,
    invalidate_work_item_custom_keys,
    store_work_item_custom_keys,
)
from polarion_mcp.tools._shared.custom_fields import (
    STANDARD_WORK_ITEM_ATTRIBUTES,
)
from polarion_mcp.tools._shared.fields import WORK_ITEM_DETAIL_FIELDS
from polarion_mcp.tools._shared.guard._attachment_refs import (
    WORK_ITEM_ATTACHMENT_SCHEME,
    guard_attachment_refs_many,
)
from polarion_mcp.tools._shared.guard._custom_keys import (
    check_custom_keys,
    custom_keys_from_data_list,
)
from polarion_mcp.tools._shared.guard._http import (
    GUARD_PAGE_SIZE,
    guarded_get,
    guarded_pages,
)
from polarion_mcp.tools._shared.guard.enums import (
    check_custom_field_enum_values,
    check_enum,
)
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    format_option_list,
    safe_str,
)
from polarion_mcp.tools._shared.parse import extract_short_id
from polarion_mcp.tools._shared.sql import one_item_per_custom_field_sql


async def guard_work_item_enums(  # noqa: PLR0913
    client: PolarionClient,
    project_id: str,
    work_item_type: str,
    *,
    type: str | None = None,
    status: str | None = None,
    severity: str | None = None,
    priority: str | None = None,
    resolution: str | None = None,
) -> None:
    """Validate supplied work-item enum args against ``getAvailableOptions``.

    ``work_item_type`` scope status/severity/resolution/priority (``'~'`` =
    type-agnostic); ``type`` checked first so invalid type raise before
    reuse as scoping axis.
    """
    if type is not None and type != "":
        await check_enum(client, project_id, "workitems", "type", "~", type)
    if status is not None and status != "":
        await check_enum(
            client, project_id, "workitems", "status", work_item_type, status
        )
    if severity is not None and severity != "":
        await check_enum(
            client, project_id, "workitems", "severity", work_item_type, severity
        )
    if priority is not None and priority != "":
        await check_enum(
            client, project_id, "workitems", "priority", work_item_type, priority
        )
    if resolution is not None and resolution != "":
        await check_enum(
            client, project_id, "workitems", "resolution", work_item_type, resolution
        )


async def _fetch_work_item_type_custom_keys(
    client: PolarionClient,
    project_id: str,
    type_id: str,
) -> frozenset[str]:
    """Union of custom-field keys sampled from existing items of a type.

    MIN-per-key SQL, paged for >100 distinct keys. SQL rejection fail closed —
    partial Lucene sample would silently false-reject real keys. Cached even
    if empty.
    """
    query = one_item_per_custom_field_sql(project_id, type_id)
    fields = SparseFields.from_dict({"fields[workitems]": WORK_ITEM_DETAIL_FIELDS})
    keys: set[str] = set()
    async for data, _response in guarded_pages(
        client,
        lambda page: get_work_items.asyncio_detailed(
            encode_path_segment(project_id),
            client=client.api,
            fields=fields,
            query=query,
            pagesize=GUARD_PAGE_SIZE,
            pagenumber=page,
        ),
        what="custom_fields keys",
        project_id=project_id,
    ):
        keys.update(custom_keys_from_data_list(data, STANDARD_WORK_ITEM_ATTRIBUTES))

    result = frozenset(keys)
    store_work_item_custom_keys(project_id, type_id, result)
    return result


async def _check_work_item_custom_keys(
    client: PolarionClient,
    project_id: str,
    work_item_type: str,
    custom_fields: dict[str, object],
) -> None:
    await check_custom_keys(
        custom_fields,
        get_cached=lambda: get_work_item_custom_keys(project_id, work_item_type),
        invalidate=lambda: invalidate_work_item_custom_keys(project_id, work_item_type),
        fetch=lambda: _fetch_work_item_type_custom_keys(
            client, project_id, work_item_type
        ),
        scope=f"work_item_type '{work_item_type}'",
        discovery_tool="sample of existing items",
        empty_schema_error=(
            f"Cannot verify custom_fields {format_option_list(custom_fields)} for "
            f"work_item_type '{work_item_type}' in project '{project_id}': no existing "
            f"item of this type has custom fields populated, so the schema can't be "
            f"sampled. Refusing the write -- an unknown key ghosts silently (invisible "
            f"to UI/Lucene). Do not create or edit items to work around this; ask the "
            f"user to confirm these custom-field ids exist for this type."
        ),
    )


async def guard_work_item_custom_fields(
    client: PolarionClient,
    project_id: str,
    work_item_type: str,
    custom_fields: dict[str, object],
) -> None:
    """Validate ``custom_fields`` keys then enum-typed values before write.

    Keys-first order keep ghost keys out of enum probe's long-lived 404
    cache. Wrong key, option id, or value shape → ``ValueError``; fail-closed
    otherwise.
    """
    if not custom_fields:
        return
    await _check_work_item_custom_keys(
        client, project_id, work_item_type, custom_fields
    )
    await check_custom_field_enum_values(
        client, project_id, "workitems", work_item_type, custom_fields
    )


async def resolve_work_item_types(
    client: PolarionClient,
    project_id: str,
    work_item_ids: Iterable[str],
) -> dict[str, str]:
    """Existence check + short id -> type map for bulk batch, via chunked
    ``id:(...)`` queries (enum guards scope options by type). Fail-closed:
    raise ``ValueError`` naming every missing id before any write.
    """
    requested = sorted({wi for wi in work_item_ids if wi})
    if not requested:
        return {}

    resolved: dict[str, str] = {}
    fields = SparseFields.from_dict({"fields[workitems]": "id,type"})
    for start in range(0, len(requested), GUARD_PAGE_SIZE):
        chunk = requested[start : start + GUARD_PAGE_SIZE]
        query = f"id:({' '.join(chunk)})"
        try:
            response = await guarded_get(
                client,
                lambda query=query: get_work_items.asyncio_detailed(
                    encode_path_segment(project_id),
                    client=client.api,
                    fields=fields,
                    query=query,
                    pagesize=GUARD_PAGE_SIZE,
                    pagenumber=1,
                ),
                what="work item existence",
                project_id=project_id,
            )
        except PolarionNotFoundError as exc:
            raise ValueError(
                f"Project '{project_id}' not found. Use `list_projects` to "
                "discover valid project IDs."
            ) from exc
        data = response.get("data", [])
        if not isinstance(data, list):
            continue
        for entry in data:
            if not isinstance(entry, dict):
                continue
            attributes = entry.get("attributes")
            resolved[extract_short_id(safe_str(entry.get("id", "")))] = (
                safe_str(attributes.get("type", ""))
                if isinstance(attributes, dict)
                else ""
            )

    missing = sorted(set(requested) - resolved.keys())
    if missing:
        raise ValueError(
            f"Work item(s) {format_option_list(missing)} not found in project "
            f"'{project_id}'. Use `list_work_items` to discover valid IDs."
        )
    return resolved


async def _guard_work_item_attachment_refs(
    client: PolarionClient,
    project_id: str,
    work_item_id: str,
    htmls: Iterable[str],
    what: str,
) -> None:
    fields = SparseFields.from_dict({"fields[workitem_attachments]": "@basic"})
    await guard_attachment_refs_many(
        client,
        htmls,
        fetch=lambda page: get_work_item_attachments.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(work_item_id),
            client=client.api,
            fields=fields,
            pagesize=GUARD_PAGE_SIZE,
            pagenumber=page,
        ),
        expected_scheme=WORK_ITEM_ATTACHMENT_SCHEME,
        list_tool="list_work_item_attachments",
        what=what,
        project_id=project_id,
    )


async def guard_work_item_attachment_refs(
    client: PolarionClient,
    project_id: str,
    work_item_id: str,
    html: str,
) -> None:
    """Update path: block ``description_html`` refs to attachments that
    don't exist yet, or use the ``attachment:`` scheme (never resolves in a
    work item description).
    """
    await _guard_work_item_attachment_refs(
        client,
        project_id,
        work_item_id,
        [html],
        what=f"Work item '{work_item_id}'",
    )


async def guard_work_item_comment_attachment_refs(
    client: PolarionClient,
    project_id: str,
    work_item_id: str,
    htmls: Iterable[str],
) -> None:
    """Create path, batch: block comment ``text`` refs to attachments that
    don't exist yet, or use the ``attachment:`` scheme (never resolves in a
    work item comment). One GET over the whole comment batch.
    """
    await _guard_work_item_attachment_refs(
        client,
        project_id,
        work_item_id,
        htmls,
        what=f"Comment(s) on work item '{work_item_id}'",
    )
