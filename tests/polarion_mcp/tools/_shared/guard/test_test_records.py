# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Test-record guard tests: result enum + cached defect existence."""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    EnumerationsSingleGetResponse,
    WorkitemsListGetResponse,
)
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.tools._shared.guard import (
    guard_test_record_defect_targets,
    guard_test_record_results,
)
from tests.polarion_mcp.tools._shared.guard._builders import (
    project_enum_response,
    workitems_response,
)

_ENUM_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums.get_project_enumeration.asyncio_detailed"
)
_TARGETS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard._targets.get_work_items.asyncio_detailed"
)


def _ok(
    model: EnumerationsSingleGetResponse | WorkitemsListGetResponse,
) -> Response[EnumerationsSingleGetResponse | WorkitemsListGetResponse]:
    return Response(status_code=HTTPStatus.OK, content=b"", headers={}, parsed=model)


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    return Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )


def _project_enum_model(
    enum_name: str, ids: list[str]
) -> EnumerationsSingleGetResponse:
    return EnumerationsSingleGetResponse.from_dict(
        project_enum_response(enum_name, ids)
    )


def _workitems_model(project_id: str, short_ids: list[str]) -> WorkitemsListGetResponse:
    return WorkitemsListGetResponse.from_dict(workitems_response(project_id, short_ids))


class TestGuardTestRecordResults:
    """``result`` validated via the ``testing``-context ``test-result`` enum."""

    async def test_valid_result_passes(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_ok(
                _project_enum_model("test-result", ["passed", "failed", "blocked"])
            )
        )

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_test_record_results(mock_client, "P", ["passed"])

        endpoint.assert_awaited_once()
        assert endpoint.call_args.args == ("P", "testing", "test-result", "~")
        assert (
            endpoint.call_args.kwargs["fields"].to_dict()["fields[enumerations]"]
            == "@all"
        )

    async def test_unknown_result_raises_with_options(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_ok(
                _project_enum_model("test-result", ["passed", "failed", "blocked"])
            )
        )

        with (
            patch(_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="ghost") as exc,
        ):
            await guard_test_record_results(mock_client, "P", ["ghost"])

        assert "passed" in str(exc.value)

    async def test_empty_results_skip_check(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock()

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_test_record_results(mock_client, "P", [])

        endpoint.assert_not_called()

    async def test_enum_404_defers(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_test_record_results(mock_client, "P", ["anything"])

    async def test_dedup_one_get_for_repeated_results(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_ok(_project_enum_model("test-result", ["passed"]))
        )

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_test_record_results(mock_client, "P", ["passed", "passed"])

        endpoint.assert_awaited_once()


class TestGuardTestRecordDefectTargets:
    """Defect-target existence guard -- cached across calls."""

    async def test_existing_target_passes(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["MCPT-1"])))

        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_test_record_defect_targets(mock_client, "P", ["P/MCPT-1"])

        endpoint.assert_awaited_once()
        assert endpoint.call_args.args == ("P",)
        kwargs = endpoint.call_args.kwargs
        assert kwargs["query"] == "id:(MCPT-1)"
        assert kwargs["fields"].to_dict()["fields[workitems]"] == "id"
        assert kwargs["pagesize"] == 100
        assert kwargs["pagenumber"] == 1

    async def test_missing_target_raises_value_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", [])))

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="P/MCPT-99999") as exc,
        ):
            await guard_test_record_defect_targets(mock_client, "P", ["P/MCPT-99999"])

        assert "dangling" in str(exc.value)

    async def test_mixed_projects_grouped_one_get_per_project(
        self, mock_client: AsyncMock
    ) -> None:
        responses = {
            "P": _workitems_model("P", ["A"]),
            "Q": _workitems_model("Q", ["X"]),
        }

        async def fake_endpoint(
            project_id: str, **kwargs: object
        ) -> Response[WorkitemsListGetResponse]:
            return _ok(responses[project_id])

        endpoint = AsyncMock(side_effect=fake_endpoint)

        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_test_record_defect_targets(mock_client, "P", ["P/A", "Q/X"])

        assert endpoint.await_count == 2

    async def test_bare_id_defaults_to_passed_project(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["A"])))

        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_test_record_defect_targets(mock_client, "P", ["A"])

        assert endpoint.call_args.kwargs["query"] == "id:(A)"

    async def test_cache_hit_second_call_makes_zero_http_calls(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["MCPT-1"])))

        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_test_record_defect_targets(mock_client, "P", ["P/MCPT-1"])
            assert endpoint.await_count == 1

            endpoint.reset_mock()
            await guard_test_record_defect_targets(mock_client, "P", ["P/MCPT-1"])

        endpoint.assert_not_awaited()

    async def test_partial_cache_only_misses_queried(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["MCPT-1"])))
        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_test_record_defect_targets(mock_client, "P", ["P/MCPT-1"])
            endpoint.reset_mock()

            endpoint.return_value = _ok(_workitems_model("P", ["MCPT-2"]))
            await guard_test_record_defect_targets(
                mock_client, "P", ["P/MCPT-1", "P/MCPT-2"]
            )

        endpoint.assert_awaited_once()
        assert endpoint.call_args.kwargs["query"] == "id:(MCPT-2)"

    async def test_unreachable_backend_blocks_write(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "backend down")
        )

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await guard_test_record_defect_targets(mock_client, "P", ["P/A"])

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await guard_test_record_defect_targets(mock_client, "P", ["P/A"])

    async def test_missing_target_project_raises_value_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.NOT_FOUND, "no such project")
        )

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="P/A"),
        ):
            await guard_test_record_defect_targets(mock_client, "P", ["P/A"])
