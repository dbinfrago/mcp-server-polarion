# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Test record tools — list, get, create, and update execution records of a test run."""

from __future__ import annotations

from datetime import datetime
from typing import Final, cast

from fastmcp import Context
from polarion_rest_api_client import data_models as dm
from polarion_rest_api_client.open_api_client.api.test_records import (
    patch_test_records,
    post_test_records,
)
from polarion_rest_api_client.open_api_client.models import (
    TestrecordsListPatchRequest,
    TestrecordsListPostRequest,
)
from pydantic import Field

from polarion_mcp.core.client import translate_library_errors
from polarion_mcp.core.exceptions import PolarionAuthError
from polarion_mcp.models import (
    JsonValue,
    PaginatedResult,
    TestRecordCreateSpec,
    TestRecordDetail,
    TestRecordsCreateResult,
    TestRecordSummary,
    TestRecordsUpdateResult,
    TestRecordUpdateSpec,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools._shared.errors import translate_polarion_errors
from polarion_mcp.tools._shared.fields import (
    MAX_BULK_ITEMS,
)
from polarion_mcp.tools._shared.guard import (
    guard_test_record_defect_targets,
    guard_test_record_results,
)
from polarion_mcp.tools._shared.helpers import (
    encode_path_segment,
    ensure_unique_ids,
    extract_created_full_ids,
    get_client,
    qualify_work_item_id,
    reraise_with_item_context,
    safe_str,
    split_test_case_id,
)
from polarion_mcp.tools._shared.pagination import (
    DEFAULT_PAGE_SIZE,
    make_page_from_flag,
)

_LIST_TEST_RECORD_FIELDS: Final[str] = (
    "testCase,iteration,result,executed,duration,executedBy,defect"
)
_LIST_FIELDS: Final[dict[str, str]] = {
    "testrecords": _LIST_TEST_RECORD_FIELDS,
    "users": "name",
}
_DETAIL_FIELDS: Final[dict[str, str]] = {"testrecords": "@all", "users": "name"}


def _short_id(full_id: str) -> str:
    return full_id.rsplit("/", maxsplit=1)[-1] if full_id else ""


def _iso_datetime(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


def _record_id(record: dm.TestRecord, *, project_id: str, test_run_id: str) -> str:
    return (
        f"{project_id}/{test_run_id}/{record.work_item_project_id}/"
        f"{record.work_item_id}/{record.iteration}"
    )


def _test_case_id(record: dm.TestRecord) -> str:
    return f"{record.work_item_project_id}/{record.work_item_id}"


def _duration(record: dm.TestRecord) -> float:
    return record.duration if record.duration >= 0 else 0.0


def _text_content_value(text: dm.TextContent | None) -> str:
    return safe_str(text.value) if text is not None else ""


def _test_record_summary(
    record: dm.TestRecord,
    *,
    project_id: str,
    test_run_id: str,
) -> TestRecordSummary:
    attrs = dict(record.additional_attributes)
    return TestRecordSummary(
        id=_record_id(record, project_id=project_id, test_run_id=test_run_id),
        test_case_id=_test_case_id(record),
        iteration=record.iteration,
        result=safe_str(record.result),
        executed=_iso_datetime(record.executed),
        duration=_duration(record),
        executed_by_name=safe_str(attrs.get("executed_by_name", "")),
        defect_id=safe_str(attrs.get("defect", "")),
    )


def _test_record_detail(
    record: dm.TestRecord,
    *,
    project_id: str,
    test_run_id: str,
) -> TestRecordDetail:
    return TestRecordDetail(
        **_test_record_summary(
            record,
            project_id=project_id,
            test_run_id=test_run_id,
        ).model_dump(),
        project_id=project_id,
        test_run_id=test_run_id,
        executed_by_id=_short_id(safe_str(record.executed_by)),
        test_case_revision=safe_str(record.work_item_revision),
        comment_html=_text_content_value(record.comment),
    )


def _build_test_record_resource(
    *,
    project_id: str,
    spec: TestRecordCreateSpec,
) -> dict[str, JsonValue]:
    """One ``testrecords`` resource for bulk create POST. No client-set
    ``id`` -- server compose the 5-segment id (testCase + auto-incremented
    iteration).
    """
    attributes: dict[str, JsonValue] = {}
    if spec.result:
        attributes["result"] = spec.result
    if spec.comment:
        # Verbatim passthrough, no Markdown conversion (comments pattern).
        attributes["comment"] = {"type": spec.comment_format, "value": spec.comment}

    relationships: dict[str, JsonValue] = {
        "testCase": {
            "data": {
                "id": qualify_work_item_id(spec.test_case_id, project_id),
                "type": "workitems",
            }
        }
    }
    if spec.defect_id:
        relationships["defect"] = {
            "data": {
                "id": qualify_work_item_id(spec.defect_id, project_id),
                "type": "workitems",
            }
        }

    resource: dict[str, JsonValue] = {"type": "testrecords"}
    if attributes:
        resource["attributes"] = attributes
    resource["relationships"] = relationships
    return resource


def _build_create_test_records_payload(
    *,
    project_id: str,
    specs: list[TestRecordCreateSpec],
) -> dict[str, JsonValue]:
    """JSON:API body for bulk ``POST .../testruns/{tr}/testrecords``."""
    data: list[JsonValue] = [
        _build_test_record_resource(project_id=project_id, spec=spec) for spec in specs
    ]
    return {"data": data}


@mcp.tool(
    tags={"write"},
    timeout=60.0,
    annotations={
        # Additive: non-destructive; repeat testCase starts a new iteration.
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def create_test_records(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    test_run_id: str = Field(min_length=1, description="Test run ID."),
    items: list[TestRecordCreateSpec] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description="Test records to create in one request (1-50).",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> TestRecordsCreateResult:
    """Create 1-50 test records on one test run, recording which test cases
    were executed with what result.

    Use list_test_records to read them back; create_test_runs creates the
    run itself. Atomic: one bad item rejects the whole batch. Posting the
    same test_case_id again starts a new iteration rather than replacing it
    -- use separate calls, not duplicates in one batch. comment is sent
    verbatim in comment_format, no Markdown conversion.

    Returns record_ids as full 5-segment ids -- never shortened. result is
    validated against the project's testing enumerations; defect must
    reference an existing work item. An invalid test_case_id is rejected by
    Polarion -- resolve via list_work_items first.
    """
    client = get_client(ctx)
    qualified_test_case_ids = [
        qualify_work_item_id(spec.test_case_id, project_id) for spec in items
    ]
    ensure_unique_ids(qualified_test_case_ids, label="test_case_id")

    payload = _build_create_test_records_payload(project_id=project_id, specs=items)

    await guard_test_record_results(
        client,
        project_id,
        (spec.result for spec in items if spec.result is not None),
    )
    await guard_test_record_defect_targets(
        client,
        project_id,
        (
            qualify_work_item_id(spec.defect_id, project_id)
            for spec in items
            if spec.defect_id
        ),
    )

    if dry_run:
        return TestRecordsCreateResult(
            created=False,
            dry_run=True,
            record_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="create test records",
        not_found=(
            f"Test run '{test_run_id}' or project '{project_id}' not found. "
            "Use `list_test_runs` (or `list_projects`) to discover valid IDs."
        ),
    ):
        result = await post_test_records.asyncio_detailed(
            encode_path_segment(project_id),
            encode_path_segment(test_run_id),
            client=client.api,
            body=TestrecordsListPostRequest.from_dict(cast(dict[str, object], payload)),
        )
        response = client.unwrap(result).to_dict()

    new_ids = extract_created_full_ids(
        response, expected_count=len(items), list_tool="list_test_records"
    )

    return TestRecordsCreateResult(
        created=True,
        dry_run=False,
        record_ids=new_ids,
        payload_preview=None,
    )


# record_id = projectId/testRunId/testCaseProjectId/testCaseId/iteration.
_RECORD_ID_SEGMENTS = 5


def _build_update_test_record_resource(
    *,
    project_id: str,
    spec: TestRecordUpdateSpec,
) -> dict[str, JsonValue]:
    """One ``testrecords`` resource for bulk PATCH; skip unset so update
    never blank existing attribute. ``id`` = ``spec.record_id`` verbatim --
    record ids never parsed. Defect id qualified: bare id pass guard via
    *project_id* fallback but store dangling unqualified -- qualify keep
    guard and payload on same id. Spec validator guarantee at least one
    effective field survive.
    """
    attributes: dict[str, JsonValue] = {}
    if spec.result:
        attributes["result"] = spec.result
    if spec.comment:
        attributes["comment"] = {"type": spec.comment_format, "value": spec.comment}

    resource: dict[str, JsonValue] = {
        "type": "testrecords",
        "id": spec.record_id,
    }
    # Defect-only spec: omit empty attributes -- live-verified 204, defect
    # store, prior values keep.
    if attributes:
        resource["attributes"] = attributes
    if spec.defect_id:
        resource["relationships"] = {
            "defect": {
                "data": {
                    "type": "workitems",
                    "id": qualify_work_item_id(spec.defect_id, project_id),
                }
            }
        }
    return resource


def _build_update_test_records_payload(
    *,
    project_id: str,
    specs: list[TestRecordUpdateSpec],
) -> dict[str, JsonValue]:
    """JSON:API body for bulk ``PATCH /projects/{p}/testruns/{r}/testrecords``."""
    data: list[JsonValue] = [
        _build_update_test_record_resource(project_id=project_id, spec=spec)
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
async def update_test_records(
    ctx: Context,
    project_id: str = Field(min_length=1, description="Polarion project ID."),
    test_run_id: str = Field(
        min_length=1, description="Test run ID (e.g. 'TR-2026-01')."
    ),
    items: list[TestRecordUpdateSpec] = Field(  # noqa: B008
        min_length=1,
        max_length=MAX_BULK_ITEMS,
        description="Per-record changes (1-50); unset fields stay unchanged.",
    ),
    dry_run: bool = Field(
        default=False,
        description="Preview payload without writing; guards still query Polarion.",
    ),
) -> TestRecordsUpdateResult:
    """Set result, comment, and/or defect link on 1-50 test records of one
    test run in a single bulk PATCH.

    Run-level fields (title, status, group_id) — use update_test_runs
    instead. Atomic: one bad item rejects the whole batch; no record changes.

    record_id must be copied verbatim from list_test_records — never
    decomposed. comment is sent verbatim; Polarion stores it as text/html
    regardless of the comment_format sent, so a later read always shows
    text/html.

    Returns the echoed record_ids only — re-read via list_test_records.
    result must already be a value the run uses (discover via
    list_test_records) or the write is rejected; defect_id must
    reference an existing work item or the write is rejected.
    """
    client = get_client(ctx)
    ensure_unique_ids((spec.record_id for spec in items), label="record_id")

    payload = _build_update_test_records_payload(project_id=project_id, specs=items)

    prefix = f"{project_id}/{test_run_id}/"
    for index, spec in enumerate(items):
        with reraise_with_item_context(index, spec.record_id):
            segments = spec.record_id.split("/")
            if len(segments) != _RECORD_ID_SEGMENTS or not spec.record_id.startswith(
                prefix
            ):
                raise ValueError(
                    f"record_id '{spec.record_id}' must be the full 5-segment id "
                    f"from list_test_records, starting with '{prefix}'."
                )
            if spec.result:
                await guard_test_record_results(client, project_id, [spec.result])

    await guard_test_record_defect_targets(
        client,
        project_id,
        (
            qualify_work_item_id(spec.defect_id, project_id)
            for spec in items
            if spec.defect_id
        ),
    )

    if dry_run:
        return TestRecordsUpdateResult(
            updated=False,
            dry_run=True,
            record_ids=[],
            payload_preview=payload,
        )

    with translate_polarion_errors(
        action="update test records",
        not_found=(
            f"Test run '{test_run_id}' not found in project '{project_id}'. "
            "Use `list_test_runs` to discover valid IDs."
        ),
    ):
        try:
            result = await patch_test_records.asyncio_detailed(
                encode_path_segment(project_id),
                encode_path_segment(test_run_id),
                client=client.api,
                body=TestrecordsListPatchRequest.from_dict(
                    cast(dict[str, object], payload)
                ),
            )
            client.check(result)
        except PolarionAuthError as exc:
            # E-signature-configured run types 403 with a portal-only remedy.
            raise PermissionError(
                f"Cannot update test records -- {exc.message}"
            ) from exc

    return TestRecordsUpdateResult(
        updated=True,
        dry_run=False,
        record_ids=[spec.record_id for spec in items],
        payload_preview=None,
    )


@mcp.tool(
    tags={"read"},
    timeout=60.0,
    annotations={"readOnlyHint": True},
)
async def list_test_records(  # noqa: PLR0913
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    test_run_id: str = Field(description="Test run ID (e.g. 'TR-2026-01')."),
    result: str | None = Field(
        default=None,
        description="Filter by result enum ID (e.g. 'passed', 'failed', 'blocked').",
    ),
    page_size: int = Field(default=DEFAULT_PAGE_SIZE, ge=1, le=100),
    page_number: int = Field(default=1, ge=1),
) -> PaginatedResult[TestRecordSummary]:
    """List execution records of one test run — one row per test case
    iteration. For run metadata use get_test_run.

    Filter by result (e.g. 'failed') or omit for all; not-yet-executed
    records have empty result. Lucene query is NOT supported here. Returns
    summaries — id is the exact value update_test_records takes as
    record_id; defect_id links the failure work item.
    """
    client = get_client(ctx)
    with (
        translate_polarion_errors(
            action="list test records",
            not_found=(
                f"Test run '{test_run_id}' not found in project '{project_id}'. "
                "Use `list_test_runs` to discover valid IDs."
            ),
        ),
        translate_library_errors(),
    ):
        records, has_more = await client.project(
            project_id
        ).test_runs.records.async_get_multi(
            test_run_id,
            fields=_LIST_FIELDS,
            include="executedBy",
            test_result_id=result,
            page_size=page_size,
            page_number=page_number,
        )

    items = [
        _test_record_summary(record, project_id=project_id, test_run_id=test_run_id)
        for record in records
    ]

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
async def get_test_record(
    ctx: Context,
    project_id: str = Field(description="Polarion project ID."),
    test_run_id: str = Field(description="Test run ID (e.g. 'TR-2026-01')."),
    test_case_id: str = Field(
        description=(
            "Full test case work item ID 'project/WI-id' as returned by "
            "list_test_records."
        )
    ),
    iteration: int = Field(
        default=0, ge=0, description="Record iteration number (0-based)."
    ),
) -> TestRecordDetail:
    """Get full detail of one test-case iteration inside a test run:
    execution comment and test-case revision.

    Use list_test_records for run-wide summaries, get_test_run for run
    metadata. comment_html carries the record's raw HTML comment;
    plain-text comments return as-is. Verify coordinates via
    list_test_records if not found.
    """
    tc_project, tc_id = split_test_case_id(test_case_id)

    client = get_client(ctx)
    not_found = (
        f"Test record for case '{test_case_id}' iteration {iteration} not "
        f"found in test run '{test_run_id}' (project '{project_id}'). "
        "Use `list_test_records` to discover valid coordinates."
    )
    with (
        translate_polarion_errors(
            action="access test record",
            not_found=not_found,
            runtime_detail="get test record",
        ),
        translate_library_errors(),
    ):
        record = await client.project(project_id).test_runs.records.async_get(
            test_run_id,
            tc_project,
            tc_id,
            iteration,
            fields=_DETAIL_FIELDS,
            include="executedBy",
        )
        if record is None:
            raise ValueError(not_found)

    return _test_record_detail(
        record,
        project_id=project_id,
        test_run_id=test_run_id,
    )
