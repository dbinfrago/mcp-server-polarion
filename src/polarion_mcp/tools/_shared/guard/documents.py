# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Document write guards: enum args and custom-field keys/values."""

from __future__ import annotations

from collections.abc import Iterable

from polarion_rest_api_client.open_api_client.api.document_attachments import (
    get_document_attachments,
)
from polarion_rest_api_client.open_api_client.api.work_items import (
    get_work_items,
)
from polarion_rest_api_client.open_api_client.models import SparseFields

from polarion_mcp.core.client import PolarionClient
from polarion_mcp.tools._shared.cache import (
    get_document_type_custom_keys,
    invalidate_document_type_custom_keys,
    store_document_type_custom_keys,
)
from polarion_mcp.tools._shared.custom_fields import (
    STANDARD_DOCUMENT_ATTRIBUTES,
)
from polarion_mcp.tools._shared.fields import DOCUMENT_DETAIL_FIELDS
from polarion_mcp.tools._shared.guard._attachment_refs import (
    DOCUMENT_ATTACHMENT_SCHEME,
    guard_attachment_refs_many,
)
from polarion_mcp.tools._shared.guard._custom_keys import check_custom_keys
from polarion_mcp.tools._shared.guard._http import GUARD_PAGE_SIZE, guarded_pages
from polarion_mcp.tools._shared.guard.enums import (
    check_custom_field_enum_values,
    check_enum,
)
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    format_option_list,
)
from polarion_mcp.tools._shared.sql import one_heading_per_document_sql


async def guard_document_enums(
    client: PolarionClient,
    project_id: str,
    document_type: str,
    *,
    type: str | None = None,
    status: str | None = None,
) -> None:
    """Validate every supplied document enum arg against ``getAvailableOptions``."""
    if type is not None and type != "":
        await check_enum(client, project_id, "documents", "type", "~", type)
    if status is not None and status != "":
        await check_enum(
            client, project_id, "documents", "status", document_type, status
        )


async def _fetch_document_type_custom_keys(
    client: PolarionClient,
    project_id: str,
    document_type: str,
) -> frozenset[str]:
    """Sample project documents, return *document_type*'s key schema.

    Heading-discovery SQL + ``include=module`` surface each document's type +
    inline customs — work on every build, unlike ``GET /documents``. All
    types' schemas stored (later writes hit cache); target type stored even
    when empty so no-customs type fail closed without re-probe. Headingless
    documents invisible to this sample.
    """
    query = one_heading_per_document_sql(project_id)
    fields = SparseFields.from_dict(
        {
            "fields[workitems]": "module",
            "fields[documents]": DOCUMENT_DETAIL_FIELDS,
        }
    )
    by_type: dict[str, set[str]] = {}
    async for _data, response in guarded_pages(
        client,
        lambda page: get_work_items.asyncio_detailed(
            encode_path_segment(project_id),
            client=client.api,
            fields=fields,
            include="module",
            query=query,
            pagesize=GUARD_PAGE_SIZE,
            pagenumber=page,
        ),
        what="custom_fields keys",
        project_id=project_id,
    ):
        included = response.get("included", [])
        if not isinstance(included, list):
            continue
        for entry in included:
            if not isinstance(entry, dict) or entry.get("type") != "documents":
                continue
            attrs = entry.get("attributes")
            if not isinstance(attrs, dict):
                continue
            dtype = attrs.get("type")
            if not isinstance(dtype, str) or not dtype:
                continue
            keys = by_type.setdefault(dtype, set())
            keys.update(
                k
                for k in attrs
                if isinstance(k, str) and k not in STANDARD_DOCUMENT_ATTRIBUTES
            )

    by_type.setdefault(document_type, set())
    for dtype, keys in by_type.items():
        store_document_type_custom_keys(project_id, dtype, frozenset(keys))
    return frozenset(by_type[document_type])


async def _check_document_custom_keys(
    client: PolarionClient,
    project_id: str,
    document_type: str,
    custom_fields: dict[str, object],
) -> None:
    await check_custom_keys(
        custom_fields,
        get_cached=lambda: get_document_type_custom_keys(project_id, document_type),
        invalidate=lambda: invalidate_document_type_custom_keys(
            project_id, document_type
        ),
        fetch=lambda: _fetch_document_type_custom_keys(
            client, project_id, document_type
        ),
        scope=f"document type '{document_type}'",
        discovery_tool="sample of existing documents",
        empty_schema_error=(
            f"Cannot verify custom_fields {format_option_list(custom_fields)} for "
            f"document type '{document_type}' in project '{project_id}': no existing "
            f"document of this type has custom fields populated, so the schema can't "
            f"be sampled. Refusing the write -- an unknown key ghosts silently "
            f"(invisible to UI/Lucene). Do not create or edit documents to work around "
            f"this; ask the user to confirm these custom-field ids exist for this type."
        ),
    )


async def guard_document_custom_fields(
    client: PolarionClient,
    project_id: str,
    document_type: str,
    custom_fields: dict[str, object],
) -> None:
    """Document-axis mirror of :func:`guard_work_item_custom_fields`."""
    if not custom_fields:
        return
    await _check_document_custom_keys(client, project_id, document_type, custom_fields)
    await check_custom_field_enum_values(
        client, project_id, "documents", document_type, custom_fields
    )


async def _guard_document_attachment_refs(  # noqa: PLR0913
    client: PolarionClient,
    project_id: str,
    space_id: str,
    document_name: str,
    htmls: Iterable[str],
    what: str,
) -> None:
    fields = SparseFields.from_dict({"fields[document_attachments]": "@basic"})
    await guard_attachment_refs_many(
        client,
        htmls,
        fetch=lambda page: get_document_attachments.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(space_id),
            encode_path_segment(document_name),
            client=client.api,
            fields=fields,
            pagesize=GUARD_PAGE_SIZE,
            pagenumber=page,
        ),
        expected_scheme=DOCUMENT_ATTACHMENT_SCHEME,
        list_tool="list_document_attachments",
        what=what,
        project_id=project_id,
    )


async def guard_document_attachment_refs(
    client: PolarionClient,
    project_id: str,
    space_id: str,
    document_name: str,
    html: str,
) -> None:
    """Update path: block ``home_page_content_html`` refs to attachments
    that don't exist yet, or use the ``workitemimg:`` scheme (never resolves
    in a document body).
    """
    await _guard_document_attachment_refs(
        client,
        project_id,
        space_id,
        document_name,
        [html],
        what=f"Document '{space_id}/{document_name}'",
    )


async def guard_document_comment_attachment_refs(
    client: PolarionClient,
    project_id: str,
    space_id: str,
    document_name: str,
    htmls: Iterable[str],
) -> None:
    """Create path, batch: block comment ``text`` refs to attachments that
    don't exist yet, or use the ``workitemimg:`` scheme (never resolves in a
    document comment). One GET over the whole comment batch.
    """
    await _guard_document_attachment_refs(
        client,
        project_id,
        space_id,
        document_name,
        htmls,
        what=f"Comment(s) on document '{space_id}/{document_name}'",
    )
