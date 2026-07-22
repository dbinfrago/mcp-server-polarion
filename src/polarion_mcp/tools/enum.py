# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Enum option tools — list valid option ids via Polarion getAvailableOptions.

One module for both resources: getAvailableOptions apply to work items and
documents alike, mirror the resource-parameterized guard layer.
"""

from __future__ import annotations

from typing import Literal

from fastmcp import Context
from polarion_rest_api_client.open_api_client.api.documents import (
    get_available_enum_options_for_document_type,
)
from polarion_rest_api_client.open_api_client.api.work_items import (
    get_available_enum_options_for_work_item_type,
)
from pydantic import Field

from polarion_mcp.models import EnumOption, PaginatedResult
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.errors import translate_polarion_errors
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    get_client,
    safe_str,
)
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page,
)

_ENUM_OPTIONS_ENDPOINT = {
    "workitems": get_available_enum_options_for_work_item_type,
    "documents": get_available_enum_options_for_document_type,
}


def _parse_enum_option(entry: dict[str, object]) -> EnumOption:
    """JSON:API enumeration entry -> ``EnumOption``; non-bool flags coerce to False.

    The high-level ``polarion-rest-api-client`` has no enumerations client, so
    this endpoint stays raw and this parse stays local (justified remainder).
    """

    def _bool(key: str) -> bool:
        value = entry.get(key)
        return value if isinstance(value, bool) else False

    return EnumOption(
        id=safe_str(entry.get("id", "")),
        name=safe_str(entry.get("name", "")),
        description=safe_str(entry.get("description", "")),
        default=_bool("default"),
        hidden=_bool("hidden"),
        terminal=_bool("terminal"),
    )


async def _list_enum_options(  # noqa: PLR0913
    ctx: Context,
    *,
    resource: Literal["workitems", "documents"],
    project_id: str,
    field_id: str,
    type_id: str,
    type_label: str,
    page_size: int,
    page_number: int,
) -> PaginatedResult[EnumOption]:
    client = get_client(ctx)
    endpoint = _ENUM_OPTIONS_ENDPOINT[resource]
    with translate_polarion_errors(
        action=f"list {type_label} enum options",
        not_found=(
            f"No enum options for field '{field_id}' on {type_label} type "
            f"'{type_id}' in project '{project_id}' -- field unknown or not "
            f"enum-typed."
        ),
        runtime_detail=f"list enum options for field '{field_id}'",
    ):
        result = await endpoint.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(field_id),
            client=client.api,
            type_=type_id,
            pagesize=page_size,
            pagenumber=page_number,
        )
        response = client.unwrap(result).to_dict()

    data = response.get("data", [])
    items: list[EnumOption] = []
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                items.append(_parse_enum_option({str(k): v for k, v in entry.items()}))

    return make_page(items, response, page_number, page_size)


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_work_item_enum_options(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    field_id: str = Field(
        description=(
            "e.g. 'status', 'type', 'severity', 'priority', or a custom field id."
        ),
    ),
    work_item_type: str = Field(
        description="e.g. 'task', 'requirement'; '~' = type-agnostic.",
    ),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[EnumOption]:
    """List valid enum option ids for a work item field of a given type.

    Call this before create_work_items / update_work_items — invalid enum ids
    are rejected on write. An unknown work_item_type silently falls back to
    '~', so verify the type id first.
    """
    return await _list_enum_options(
        ctx,
        resource="workitems",
        project_id=project_id,
        field_id=field_id,
        type_id=work_item_type,
        type_label="work item",
        page_size=page_size,
        page_number=page_number,
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_document_enum_options(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    field_id: str = Field(
        description="e.g. 'status', 'type', or a custom field id.",
    ),
    document_type: str = Field(
        description="e.g. 'systemReqSpecification'; '~' = type-agnostic.",
    ),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[EnumOption]:
    """List valid enum option ids for a document field of a given type.

    Call this before create_document / update_document — invalid enum ids are
    rejected on write. An unknown document_type silently falls back to '~',
    so verify the type id first.
    """
    return await _list_enum_options(
        ctx,
        resource="documents",
        project_id=project_id,
        field_id=field_id,
        type_id=document_type,
        type_label="document",
        page_size=page_size,
        page_number=page_number,
    )
