# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Test run tools — list, search, get, create, and update test runs in a project."""

from __future__ import annotations

from datetime import datetime
from typing import Final, cast

from fastmcp import Context
from polarion_rest_api_client import data_models as dm
from polarion_rest_api_client.open_api_client.api.test_runs import (
    patch_test_runs,
    post_test_runs,
)
from polarion_rest_api_client.open_api_client.models import (
    TestrunsListPatchRequest,
    TestrunsListPostRequest,
)
from pydantic import Field

from polarion_mcp.core.client import translate_library_errors
from polarion_mcp.models import (
    JsonValue,
    PaginatedResult,
    TestRunCreateSpec,
    TestRunDetail,
    TestRunsCreateResult,
    TestRunSummary,
    TestRunsUpdateResult,
    TestRunUpdateSpec,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.custom_fields import (
    STANDARD_TEST_RUN_ATTRIBUTES,
    extract_custom_fields,
    merge_custom_fields,
)
from polarion_mcp.tools._shared.errors import translate_polarion_errors
from polarion_mcp.tools._shared.fields import (
    MAX_BULK_ITEMS,
)
from polarion_mcp.tools._shared.guard import (
    guard_test_run_custom_fields,
    guard_test_run_enums,
    guard_test_run_templates,
)
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    ensure_unique_ids,
    get_client,
    reraise_with_item_context,
    safe_str,
)
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page_from_flag,
)
from polarion_mcp.tools._shared.parse import (
    extract_created_short_ids,
)

_LIST_TEST_RUN_FIELDS: Final[str] = (
    "title,type,status,finishedOn,updated,author,isTemplate,groupId,template"
)
_LIST_FIELDS: Final[dict[str, str]] = {
    "testruns": _LIST_TEST_RUN_FIELDS,
    "users": "name",
}
_DETAIL_FIELDS: Final[dict[str, str]] = {"testruns": "@all", "users": "name"}
_CUSTOM_FIELD_EXCLUDE_KEYS: Final[frozenset[str]] = frozenset(
    {"author", "author_name", "document", "template"}
)
_MODULE_ID_PARTS: Final[int] = 3


def _short_id(full_id: str) -> str:
    return full_id.rsplit("/", maxsplit=1)[-1] if "/" in full_id else full_id


def _iso_datetime(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


def _document_space_and_name(attrs: dict[str, object]) -> tuple[str, str]:
    parts = safe_str(attrs.get("document", "")).split("/", 2)
    if len(parts) < _MODULE_ID_PARTS:
        return ("", "")
    return (parts[1], parts[2])


def _select_test_cases_by(run: dm.TestRun) -> str:
    value = run.select_test_cases_by
    return safe_str(getattr(value, "value", value))


def _test_run_custom_fields(run: dm.TestRun) -> dict[str, object]:
    custom_fields = extract_custom_fields(
        dict(run.additional_attributes), STANDARD_TEST_RUN_ATTRIBUTES
    )
    for key in _CUSTOM_FIELD_EXCLUDE_KEYS:
        custom_fields.pop(key, None)
    return custom_fields


def _test_run_summary(run: dm.TestRun) -> TestRunSummary:
    attrs = dict(run.additional_attributes)
    return TestRunSummary(
        id=safe_str(run.id),
        title=safe_str(run.title),
        type=safe_str(run.type),
        status=safe_str(run.status),
        finished_on=_iso_datetime(run.finished_on),
        updated=safe_str(attrs.get("updated", "")),
        author_name=safe_str(attrs.get("author_name", "")),
        is_template=bool(run.is_template),
        group_id=safe_str(run.group_id),
        template_id=_short_id(safe_str(attrs.get("template", ""))),
    )


def _test_run_detail(
    run: dm.TestRun, *, project_id: str, fallback_id: str = ""
) -> TestRunDetail:
    attrs = dict(run.additional_attributes)
    space_id, document_name = _document_space_and_name(attrs)
    summary = _test_run_summary(run)
    if not summary.id:
        summary = summary.model_copy(update={"id": fallback_id})
    content = run.home_page_content.value if run.home_page_content else ""
    return TestRunDetail(
        **summary.model_dump(),
        project_id=project_id,
        author_id=_short_id(safe_str(attrs.get("author", ""))),
        created=safe_str(attrs.get("created", "")),
        space_id=space_id,
        document_name=document_name,
        query=safe_str(run.query),
        select_test_cases_by=_select_test_cases_by(run),
        use_report_from_template=bool(run.use_report_from_template),
        content_html=safe_str(content),
        custom_fields=_test_run_custom_fields(run),
    )


def _build_test_run_resource(
    *,
    project_id: str,
    spec: TestRunCreateSpec,
) -> dict[str, JsonValue]:
    """One ``testruns`` resource for bulk create POST; skip unset so
    template (or Polarion default) fill them.
    """
    attributes: dict[str, JsonValue] = {"id": spec.id}
    if spec.title:
        attributes["title"] = spec.title
    if spec.type:
        attributes["type"] = spec.type
    if spec.status:
        attributes["status"] = spec.status
    merge_custom_fields(attributes, spec.custom_fields, STANDARD_TEST_RUN_ATTRIBUTES)

    resource: dict[str, JsonValue] = {
        "type": "testruns",
        "attributes": attributes,
    }
    if spec.template_id:
        resource["relationships"] = {
            "template": {
                "data": {
                    "type": "testruns",
                    "id": f"{project_id}/{spec.template_id}",
                }
            }
        }
    return resource


def _build_create_test_runs_payload(
    *,
    project_id: str,
    specs: list[TestRunCreateSpec],
) -> dict[str, JsonValue]:
    """JSON:API body for bulk ``POST /projects/{p}/testruns``."""
    data: list[JsonValue] = [
        _build_test_run_resource(project_id=project_id, spec=spec) for spec in specs
    ]
    return {"data": data}


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Additive: non-destructive; retry 409s on same explicit id.
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def create_test_runs(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    items: list[TestRunCreateSpec] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description="Test runs to create in one request (1-50).",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> TestRunsCreateResult:
    """Create 1-50 test runs in one project in one bulk request.

    id is required per item — never auto-generated.
    type/status are validated against the project's testing enumerations and
    template_id against existing templates (list_test_runs(templates=True)).
    custom_fields keys are validated against a sample of existing runs;
    enum-typed custom values are not (test runs have no options API).
    Atomic: one bad item rejects the whole batch.
    """
    client = get_client(ctx)
    ensure_unique_ids((spec.id for spec in items), label="id")

    # Build pre-guards -- standard-attr shadow collision raise locally,
    # clearer than network key-guard message.
    payload = _build_create_test_runs_payload(project_id=project_id, specs=items)

    for spec in items:
        await guard_test_run_enums(
            client, project_id, type=spec.type, status=spec.status
        )
    await guard_test_run_templates(
        client, project_id, [spec.template_id for spec in items if spec.template_id]
    )
    for spec in items:
        if spec.custom_fields:
            await guard_test_run_custom_fields(client, project_id, spec.custom_fields)

    if dry_run:
        return TestRunsCreateResult(
            created=False,
            dry_run=True,
            test_run_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="create test runs",
        not_found=(
            f"Project '{project_id}' not found. "
            "Use `list_projects` to discover valid project IDs."
        ),
    ):
        result = await post_test_runs.asyncio_detailed(
            encode_path_segment(project_id),
            client=client.api,
            body=TestrunsListPostRequest.from_dict(cast(dict[str, object], payload)),
        )
        response = client.unwrap(result).to_dict()

    new_ids = extract_created_short_ids(
        response, expected_count=len(items), list_tool="list_test_runs"
    )

    return TestRunsCreateResult(
        created=True,
        dry_run=False,
        test_run_ids=new_ids,
        payload_preview=None,
    )


def _build_update_test_run_resource(
    *,
    project_id: str,
    spec: TestRunUpdateSpec,
) -> dict[str, JsonValue]:
    """One ``testruns`` resource for bulk PATCH; skip unset so update
    never blank existing attribute. Spec validator guarantee at least one
    attribute survive; all writables live under ``attributes``.
    """
    attributes: dict[str, JsonValue] = {}
    if spec.title:
        attributes["title"] = spec.title
    if spec.status:
        attributes["status"] = spec.status
    if spec.group_id:
        attributes["groupId"] = spec.group_id
    merge_custom_fields(attributes, spec.custom_fields, STANDARD_TEST_RUN_ATTRIBUTES)

    return {
        "type": "testruns",
        "id": f"{project_id}/{spec.test_run_id}",
        "attributes": attributes,
    }


def _build_update_test_runs_payload(
    *,
    project_id: str,
    specs: list[TestRunUpdateSpec],
) -> dict[str, JsonValue]:
    """JSON:API body for bulk ``PATCH /projects/{p}/testruns``."""
    data: list[JsonValue] = [
        _build_update_test_run_resource(project_id=project_id, spec=spec)
        for spec in specs
    ]
    return {"data": data}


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
async def update_test_runs(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    items: list[TestRunUpdateSpec] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description="Per-run changes (1-50); unset fields stay unchanged.",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> TestRunsUpdateResult:
    """Update fields on 1-50 existing test runs in one bulk PATCH; unset
    fields stay unchanged. Atomic: one bad item rejects the whole batch.

    Writable: title, status, group_id, custom_fields. status is validated
    against the project's testing enumerations. custom_fields is partial;
    keys are validated against a sample of existing runs, values are not
    (test runs have no options API). finishedOn is server-managed — not
    settable. Returns ids only — re-read via list_test_runs.
    """
    client = get_client(ctx)
    ensure_unique_ids((spec.test_run_id for spec in items), label="test_run_id")

    # Build pre-guards -- standard-attr shadow collision raise locally,
    # clearer than network key-guard message.
    payload = _build_update_test_runs_payload(project_id=project_id, specs=items)

    for index, spec in enumerate(items):
        with reraise_with_item_context(index, spec.test_run_id):
            if spec.status:
                await guard_test_run_enums(client, project_id, status=spec.status)
            if spec.custom_fields:
                await guard_test_run_custom_fields(
                    client, project_id, spec.custom_fields
                )

    if dry_run:
        return TestRunsUpdateResult(
            updated=False,
            dry_run=True,
            test_run_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="update test runs",
        not_found=(
            f"A test run in the batch was not found in project '{project_id}'. "
            "Use `list_test_runs` to discover valid IDs."
        ),
    ):
        result = await patch_test_runs.asyncio_detailed(
            encode_path_segment(project_id),
            client=client.api,
            body=TestrunsListPatchRequest.from_dict(cast(dict[str, object], payload)),
        )
        client.check(result)

    return TestRunsUpdateResult(
        updated=True,
        dry_run=False,
        test_run_ids=[spec.test_run_id for spec in items],
        payload_preview=None,
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_test_runs(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    query: str | None = Field(
        default=None,
        description=(
            "Optional Lucene filter (e.g. 'status:open', 'groupId:Release-2.5', "
            "'author.name:\"Jane Doe\"', 'HAS_VALUE:<field>' to match runs "
            "with that field populated)."
        ),
    ),
    templates: bool = Field(
        default=False,
        description="List template blueprints instead of actual run instances.",
    ),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[TestRunSummary]:
    """List / search test runs in a project.

    Returns run instances by default; set templates=True for the
    reusable template blueprints. Filter by person with author.name (exact,
    quoted) — author.id does not match on test runs; discover the full name
    from an unfiltered page first.
    """
    client = get_client(ctx)
    with (
        translate_polarion_errors(
            action="list test runs",
            not_found=(
                f"Project '{project_id}' not found. "
                "Use `list_projects` to discover valid project IDs."
            ),
        ),
        translate_library_errors(),
    ):
        runs, has_more = await client.project(project_id).test_runs.async_get_multi(
            query or "",
            fields=_LIST_FIELDS,
            include="author",
            templates=templates,
            page_size=page_size,
            page_number=page_number,
        )

    items = [_test_run_summary(run) for run in runs]
    return make_page_from_flag(
        items,
        has_more=has_more,
        page_number=page_number,
        page_size=page_size,
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def get_test_run(
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    test_run_id: str = Field(description="Test run ID (e.g. 'TR-2026-01')."),
    include_home_page_content_html: bool = Field(
        default=False,
        description="Fill content_html with the run's raw HTML report body.",
    ),
) -> TestRunDetail:
    """Get full details of one test run by ID.

    Returns writable fields (title, status, group_id, custom_fields) plus
    read-only context: test-case selection, template provenance, author, and
    timestamps. include_home_page_content_html=True fills content_html with
    the raw HTML report body; it stays empty when use_report_from_template
    is true. Never feed back a blanked (flag=False) body.
    """
    client = get_client(ctx)
    not_found = (
        f"Test run '{test_run_id}' not found in project '{project_id}'. "
        "Use `list_test_runs` to discover valid IDs."
    )
    with (
        translate_polarion_errors(
            action="access test run",
            not_found=not_found,
            runtime_detail=f"get test run '{test_run_id}'",
        ),
        translate_library_errors(),
    ):
        run = await client.project(project_id).test_runs.async_get(
            test_run_id,
            fields=_DETAIL_FIELDS,
            include="author",
        )
        if run is None:
            raise ValueError(not_found)

    detail = _test_run_detail(
        run,
        project_id=project_id,
        fallback_id=test_run_id,
    )
    if not include_home_page_content_html:
        # Body always travel over wire; blank per flag=False contract.
        detail = detail.model_copy(update={"content_html": ""})
    return detail
