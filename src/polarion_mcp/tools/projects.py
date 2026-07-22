# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Project query tools."""

from __future__ import annotations

import logging

from fastmcp import Context
from pydantic import Field

from polarion_mcp.core.client import translate_library_errors
from polarion_mcp.models import (
    PaginatedResult,
    ProjectSummary,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.errors import translate_polarion_errors
from polarion_mcp.tools._shared.helpers import get_client
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page_from_flag,
)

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
    with translate_polarion_errors(action="list projects"), translate_library_errors():
        projects, has_more = await client.hl.projects.async_get_multi(
            query or "",
            fields={"projects": "id,name,active"},
            page_size=page_size,
            page_number=page_number,
        )

    items = [
        ProjectSummary(
            id=project.id or "",
            name=project.name or "",
            active=project.active if project.active is not None else True,
        )
        for project in projects
    ]

    return make_page_from_flag(
        items, has_more=has_more, page_number=page_number, page_size=page_size
    )
