# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Project query tools."""

from __future__ import annotations

import logging

from fastmcp import Context
from polarion_rest_api_client.open_api_client.api.projects import get_projects
from polarion_rest_api_client.open_api_client.models.sparse_fields import SparseFields
from polarion_rest_api_client.open_api_client.types import UNSET
from pydantic import Field

from polarion_mcp.core.exceptions import (
    PolarionAuthError,
    PolarionError,
)
from polarion_mcp.models import (
    PaginatedResult,
    ProjectSummary,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.helpers import (
    get_client,
    safe_str,
)
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page,
)
from polarion_mcp.tools._shared.parse import as_dict

logger = logging.getLogger("polarion_mcp.tools.projects")


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_projects(
    ctx: Context,
    query: str | None = Field(
        default=None,
        description=(
            "Optional Lucene filter (e.g. 'name:ILCU*'); trailing wildcards only."
        ),
    ),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[ProjectSummary]:
    """List accessible Polarion projects — the source of project ids.

    Lucene query allows trailing wildcards (name:ILCU*); leading ones are
    rejected.
    """
    client = get_client(ctx)
    fields = SparseFields.from_dict({"fields[projects]": "id,name,active"})
    try:
        result = await get_projects.asyncio_detailed(
            client=client.api,
            fields=fields,
            pagesize=page_size,
            pagenumber=page_number,
            query=query if query is not None else UNSET,
        )
        parsed = client.unwrap(result)
    except PolarionAuthError as exc:
        raise PermissionError(
            "Cannot list projects -- check your POLARION_PAT permissions."
        ) from exc
    except PolarionError as exc:
        raise RuntimeError(f"Failed to list projects: {exc.message}") from exc

    response = parsed.to_dict()
    data = response.get("data", [])
    items: list[ProjectSummary] = []
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            attributes = as_dict(item.get("attributes"))
            active_attr = attributes.get("active")
            active = active_attr if isinstance(active_attr, bool) else True
            items.append(
                ProjectSummary(
                    id=safe_str(item.get("id", "")),
                    name=safe_str(attributes.get("name", "")),
                    active=active,
                )
            )

    return make_page(items, response, page_number, page_size)
