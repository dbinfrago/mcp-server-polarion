# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Work-item target existence shared by write guards (link targets,
test-record defects): chunked ``id:(...)`` queries + confirmed-positive
cache. Polarion never validate relationship targets -- nonexistent id
store as silent dangling reference (HTTP 201).
"""

from __future__ import annotations

from polarion_rest_api_client.open_api_client.api.work_items import (
    get_work_items,
)
from polarion_rest_api_client.open_api_client.models import SparseFields

from polarion_mcp.core.client import PolarionClient
from polarion_mcp.core.exceptions import PolarionNotFoundError
from polarion_mcp.tools._shared.cache import (
    get_cached_confirmed_work_item,
    store_cached_confirmed_work_item,
)
from polarion_mcp.tools._shared.guard._http import (
    GUARD_PAGE_SIZE,
    guarded_get,
)
from polarion_mcp.tools._shared.helpers import encode_path_segment, safe_str
from polarion_mcp.tools._shared.parse import extract_short_id


async def existing_target_ids(
    client: PolarionClient,
    project_id: str,
    target_ids: frozenset[str],
) -> frozenset[str]:
    """Subset of *target_ids* existing in *project_id*, via chunked
    ``id:(...)`` queries. 404 (project missing) propagate to caller;
    auth/other failures translate fail-closed.
    """
    ordered = sorted(target_ids)
    found: set[str] = set()
    fields = SparseFields.from_dict({"fields[workitems]": "id"})
    for start in range(0, len(ordered), GUARD_PAGE_SIZE):
        chunk = ordered[start : start + GUARD_PAGE_SIZE]
        query = f"id:({' '.join(chunk)})"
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
            what="link targets",
            project_id=project_id,
        )
        data = response.get("data", [])
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict):
                    found.add(extract_short_id(safe_str(entry.get("id", ""))))
    return frozenset(found)


async def missing_work_item_targets(
    client: PolarionClient,
    by_project: dict[str, set[str]],
) -> list[str]:
    """``"Proj/WI"`` ids from *by_project* not existing in Polarion.
    Confirmed-existing ids cache across calls (server-load requirement) --
    never negatives, a missing WI may be created later. Only cache misses
    reach Polarion, grouped one ``id:(...)`` query per project.
    Project-level 404 = whole group missing (fail closed).
    """
    missing: list[str] = []
    for proj, requested in by_project.items():
        to_query = {
            wi for wi in requested if get_cached_confirmed_work_item(proj, wi) is None
        }
        if not to_query:
            continue
        try:
            existing = await existing_target_ids(client, proj, frozenset(to_query))
        except PolarionNotFoundError:
            missing.extend(f"{proj}/{wi}" for wi in sorted(to_query))
            continue
        for wi in existing:
            store_cached_confirmed_work_item(proj, wi)
        missing.extend(f"{proj}/{wi}" for wi in sorted(to_query - existing))
    return missing
