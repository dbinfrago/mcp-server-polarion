# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Core cross-cutting helpers for ``tools`` (not public API): client lookup,
string coercion, path encoding, option-list formatting, lucene-id guarding.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Final
from urllib.parse import quote

from fastmcp import Context

from polarion_mcp.core.client import PolarionClient

# Ceiling for option lists in guard errors: full set beat list_*_enum_options
# re-call, but pathological enum must not flood context.
OPTION_LIST_LIMIT: Final[int] = 50
_MODULE_ID_SEGMENTS: Final[int] = 3


def get_client(ctx: Context) -> PolarionClient:
    """Active ``PolarionClient`` from lifespan context."""
    lifespan_ctx = ctx.lifespan_context
    if "polarion_client" not in lifespan_ctx:  # pragma: no cover
        msg = "polarion_client is missing from lifespan_context"
        raise TypeError(msg)

    client = lifespan_ctx["polarion_client"]
    if not isinstance(client, PolarionClient):  # pragma: no cover
        msg = (
            "polarion_client is not a PolarionClient instance"
            f" (got {type(client).__name__})"
        )
        raise TypeError(msg)
    return client


def format_option_list(options: Iterable[str], limit: int = OPTION_LIST_LIMIT) -> str:
    """Sorted option list for error message; past *limit*, truncate to
    first *limit* items + ``(+N more)`` suffix.
    """
    ordered = sorted(options)
    if len(ordered) <= limit:
        return repr(ordered)
    return f"{repr(ordered[:limit])[:-1]}, ...] (+{len(ordered) - limit} more)"


def safe_str(value: object) -> str:
    """``str(value)``; ``""`` for ``None``."""
    if value is None:
        return ""
    return str(value)


def safe_float(value: object) -> float:
    """``float(value)`` for numbers; ``0.0`` otherwise. bool excluded —
    int subclass, would read as 1.0.
    """
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return 0.0


def as_dict(value: object) -> dict[str, object]:
    """Narrow an arbitrary JSON value to a str-keyed dict, else empty."""
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    return {}


def extract_relationship_id(
    relationships: Mapping[str, object],
    rel_name: str,
) -> str:
    """Named JSON:API relationship ``data.id``, or ``""`` if absent."""
    rel = relationships.get(rel_name, {})
    if isinstance(rel, dict):
        inner = rel.get("data")
        if isinstance(inner, dict):
            return safe_str(inner.get("id", ""))
    return ""


def extract_relationship_ids(
    relationships: Mapping[str, object],
    rel_name: str,
) -> list[str]:
    """To-many JSON:API relationship ``data[].id`` list."""
    rel = relationships.get(rel_name, {})
    if not isinstance(rel, dict):
        return []
    data = rel.get("data")
    if not isinstance(data, list):
        return []
    ids: list[str] = []
    for entry in data:
        if isinstance(entry, dict):
            entry_id = safe_str(entry.get("id", ""))
            if entry_id:
                ids.append(entry_id)
    return ids


def split_module_id(module_full_id: str) -> tuple[str, str]:
    """Split ``{proj}/{space}/{doc}`` into ``(space_id, document_name)``."""
    if not module_full_id:
        return ("", "")
    parts = module_full_id.split("/", 2)
    if len(parts) < _MODULE_ID_SEGMENTS:
        return ("", "")
    return (parts[1], parts[2])


def extract_short_id(full_id: str) -> str:
    """Strip path prefix from JSON:API id."""
    return full_id.rsplit("/", maxsplit=1)[-1] if "/" in full_id else full_id


def split_test_case_id(test_case_id: str) -> tuple[str, str]:
    """Split full ``{project}/{WI-id}`` test_case_id; reject short form."""
    if "/" not in test_case_id:
        raise ValueError(
            f"test_case_id '{test_case_id}' must be the full 'project/WI-id' "
            "form returned by list_test_records, not the short work item ID."
        )
    project_id, work_item_id = test_case_id.split("/", 1)
    return project_id, work_item_id


def _collect_created_ids(response: dict[str, object]) -> list[str]:
    data = response.get("data")
    if not isinstance(data, list):
        return []
    ids: list[str] = []
    for item in data:
        if isinstance(item, dict):
            full_id = safe_str(item.get("id", ""))
            if full_id:
                ids.append(full_id)
    return ids


def _guard_created_count(
    ids: list[str], *, expected_count: int, list_tool: str
) -> None:
    if len(ids) != expected_count:
        raise RuntimeError(
            f"Polarion accepted the bulk create but returned {len(ids)} "
            f"ids for {expected_count} submitted entries. The batch may be "
            f"partially created; verify with {list_tool} before retrying."
        )


def extract_created_short_ids(
    response: dict[str, object], *, expected_count: int, list_tool: str
) -> list[str]:
    """Short resource ids from bulk 201 response with count guard."""
    ids = [extract_short_id(full_id) for full_id in _collect_created_ids(response)]
    _guard_created_count(ids, expected_count=expected_count, list_tool=list_tool)
    return ids


def extract_created_full_ids(
    response: dict[str, object], *, expected_count: int, list_tool: str
) -> list[str]:
    """Verbatim resource ids from bulk 201 response with count guard."""
    ids = _collect_created_ids(response)
    _guard_created_count(ids, expected_count=expected_count, list_tool=list_tool)
    return ids


def included_work_item_map(response: dict[str, object]) -> dict[str, dict[str, object]]:
    """Full work-item id -> included resource dict from a JSON:API response."""
    items: dict[str, dict[str, object]] = {}
    included = response.get("included", [])
    if isinstance(included, list):
        for entry in included:
            if isinstance(entry, dict) and entry.get("type") == "workitems":
                items[safe_str(entry.get("id", ""))] = as_dict(entry)
    return items


def included_user_name_map(response: dict[str, object]) -> dict[str, str]:
    """User id -> display name from included ``users`` resources."""
    users: dict[str, str] = {}
    included = response.get("included", [])
    if isinstance(included, list):
        for entry in included:
            if isinstance(entry, dict) and entry.get("type") == "users":
                user_id = safe_str(entry.get("id", ""))
                if not user_id:
                    continue
                attrs = entry.get("attributes", {})
                name = attrs.get("name", "") if isinstance(attrs, dict) else ""
                users[user_id] = safe_str(name)
    return users


def encode_path_segment(segment: str) -> str:
    """URL-encode single path segment (e.g. document name with spaces)."""
    return quote(segment, safe="")


def qualify_work_item_id(id_: str, project_id: str) -> str:
    """Prefix bare work item id with *project_id*; id already carrying a
    ``/`` (e.g. ``Proj/WI-1``) pass through verbatim.
    """
    if "/" in id_:
        return id_
    return f"{project_id}/{id_}"


# Thin guard before Lucene substitution, not a format validator.
_WORK_ITEM_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_work_item_id_for_lucene(work_item_id: str) -> None:
    """Reject ids outside ``[A-Za-z0-9_-]`` — Lucene treat punctuation as
    operators; unescaped id could reshape query.
    """
    if not _WORK_ITEM_ID_PATTERN.match(work_item_id):
        msg = (
            f"work_item_id '{work_item_id}' contains characters outside "
            "[A-Za-z0-9_-]; cannot embed safely in a Lucene query."
        )
        raise ValueError(msg)


def ensure_unique_ids(ids: Iterable[str], *, label: str) -> None:
    """Reject duplicate ids in one bulk batch — server apply order for
    duplicate resources in single request undefined.
    """
    duplicates = sorted(id_ for id_, count in Counter(ids).items() if count > 1)
    if duplicates:
        msg = (
            f"Duplicate {label}(s) {duplicates} in one batch; merge the "
            f"changes for each id into a single item."
        )
        raise ValueError(msg)


@contextmanager
def reraise_with_item_context(index: int, item_id: str) -> Iterator[None]:
    """Prefix per-item guard ``ValueError`` with batch position + id so
    bulk-tool errors name offending item; other exceptions (project-level
    auth/backend failures) pass through unwrapped.
    """
    try:
        yield
    except ValueError as exc:
        msg = f"items[{index}] ('{item_id}'): {exc}"
        raise ValueError(msg) from exc


__all__: list[str] = [
    "OPTION_LIST_LIMIT",
    "as_dict",
    "encode_path_segment",
    "ensure_unique_ids",
    "extract_created_full_ids",
    "extract_created_short_ids",
    "extract_relationship_id",
    "extract_relationship_ids",
    "extract_short_id",
    "format_option_list",
    "get_client",
    "included_user_name_map",
    "included_work_item_map",
    "qualify_work_item_id",
    "reraise_with_item_context",
    "safe_float",
    "safe_str",
    "split_module_id",
    "split_test_case_id",
    "validate_work_item_id_for_lucene",
]
