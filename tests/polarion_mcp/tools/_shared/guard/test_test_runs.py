# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Test-run guard tests: enums, template resolution, custom-field keys."""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    EnumerationsSingleGetResponse,
)
from polarion_rest_api_client.open_api_client.models import (
    TestrunsListGetResponse as _TestrunsListGetResponse,
)
from polarion_rest_api_client.open_api_client.models import (
    TestrunsSingleGetResponse as _TestrunsSingleGetResponse,
)
from polarion_rest_api_client.open_api_client.types import UNSET, Response

from polarion_mcp.tools._shared import cache as cache_mod
from polarion_mcp.tools._shared.cache import (
    store_test_run_custom_keys,
)
from polarion_mcp.tools._shared.guard import (
    guard_test_run_custom_fields,
    guard_test_run_enums,
    guard_test_run_templates,
)
from polarion_mcp.tools._shared.guard._http import GUARD_PAGE_SIZE
from polarion_mcp.tools._shared.guard.enums import (
    fetch_project_enum_option_ids,
)
from tests.polarion_mcp.tools._shared.guard._builders import (
    project_enum_response,
)

_SINGLE_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.test_runs.get_test_run.asyncio_detailed"
)
_LIST_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.test_runs.get_test_runs.asyncio_detailed"
)
_ENUM_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums.get_project_enumeration.asyncio_detailed"
)


class _DictModel:
    def __init__(self, body: dict[str, object]) -> None:
        self._body = body

    def to_dict(self) -> dict[str, object]:
        return self._body


def _ok(
    model: _TestrunsSingleGetResponse | _TestrunsListGetResponse,
) -> Response[_TestrunsSingleGetResponse | _TestrunsListGetResponse]:
    return Response(status_code=HTTPStatus.OK, content=b"", headers={}, parsed=model)


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    return Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )


def _single_ok(body: dict[str, object]) -> Response[_TestrunsSingleGetResponse]:
    return _ok(_TestrunsSingleGetResponse.from_dict(body))


def _list_ok(body: dict[str, object]) -> Response[_TestrunsListGetResponse]:
    return _ok(_TestrunsListGetResponse.from_dict(body))


def _malformed_list_ok(body: dict[str, object]) -> Response[_DictModel]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=_DictModel(body),
    )


def _enum_ok(body: dict[str, object]) -> Response[EnumerationsSingleGetResponse]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=EnumerationsSingleGetResponse.from_dict(body),
    )


def _tr_list(*attrs: dict[str, object]) -> dict[str, object]:
    """JSON:API test-run list response with given ``attributes`` dicts."""
    return {
        "data": [
            {"type": "testruns", "id": f"P/TR-{i}", "attributes": a}
            for i, a in enumerate(attrs)
        ]
    }


class TestGuardTestRunEnums:
    """type/status validated via the ``testing``-context enumerations."""

    async def test_valid_type_and_status_pass(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            side_effect=[
                _enum_ok(
                    project_enum_response("testrun-type", ["manual", "automated"])
                ),
                _enum_ok(
                    project_enum_response("testrun-status", ["open", "inProgress"])
                ),
            ]
        )

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_test_run_enums(mock_client, "P", type="manual", status="open")

        assert endpoint.await_count == 2
        assert [call.args for call in endpoint.await_args_list] == [
            ("P", "testing", "testrun-type", "~"),
            ("P", "testing", "testrun-status", "~"),
        ]

    async def test_unknown_type_raises_with_options(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_enum_ok(
                project_enum_response("testrun-type", ["manual", "automated"])
            )
        )

        with (
            patch(_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="test run type") as exc,
        ):
            await guard_test_run_enums(mock_client, "P", type="ghost")

        assert "manual" in str(exc.value)

    async def test_unknown_status_raises(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_enum_ok(project_enum_response("testrun-status", ["open"]))
        )

        with (
            patch(_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="test run status"),
        ):
            await guard_test_run_enums(mock_client, "P", status="ghost")

    async def test_none_args_skip_all_checks(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock()

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_test_run_enums(mock_client, "P")

        endpoint.assert_not_awaited()

    async def test_testing_context_cached_apart_from_wildcard(
        self, mock_client: AsyncMock
    ) -> None:
        # Same enum name under "~" must not satisfy "testing"-context probe;
        # composite cache key keep the two contexts distinct.
        endpoint = AsyncMock(
            side_effect=[
                _enum_ok(project_enum_response("testrun-type", ["stale"])),
                _enum_ok(project_enum_response("testrun-type", ["manual"])),
            ]
        )

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await fetch_project_enum_option_ids(mock_client, "P", "testrun-type")
            await guard_test_run_enums(mock_client, "P", type="manual")

        assert endpoint.await_count == 2

    async def test_enum_404_defers(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_test_run_enums(mock_client, "P", type="anything")


class TestGuardTestRunTemplates:
    """Template ids resolved (``isTemplate`` proven) before write."""

    @staticmethod
    def _template_response(
        run_id: str, *, is_template: bool | None
    ) -> dict[str, object]:
        attributes: dict[str, object] = {"id": run_id}
        if is_template is not None:
            attributes["isTemplate"] = is_template
        return {
            "data": {
                "type": "testruns",
                "id": f"P/{run_id}",
                "attributes": attributes,
            }
        }

    async def test_existing_template_passes(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_single_ok(self._template_response("Empty", is_template=True))
        )

        with patch(_SINGLE_ENDPOINT, new=endpoint):
            await guard_test_run_templates(mock_client, "P", ["Empty"])

        assert endpoint.await_args.args[:2] == ("P", "Empty")
        fields = endpoint.await_args.kwargs["fields"].to_dict()
        assert fields["fields[testruns]"] == "id,isTemplate"

    async def test_missing_template_raises_value_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with (
            patch(_SINGLE_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="templates=True"),
        ):
            await guard_test_run_templates(mock_client, "P", ["Ghost"])

    async def test_run_instance_rejected(self, mock_client: AsyncMock) -> None:
        # Instances omit isTemplate entirely (observed on Polarion 2506).
        endpoint = AsyncMock(
            return_value=_single_ok(self._template_response("test", is_template=None))
        )

        with (
            patch(_SINGLE_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="run instance"),
        ):
            await guard_test_run_templates(mock_client, "P", ["test"])

    async def test_duplicate_ids_checked_once(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_single_ok(self._template_response("Empty", is_template=True))
        )

        with patch(_SINGLE_ENDPOINT, new=endpoint):
            await guard_test_run_templates(mock_client, "P", ["Empty", "Empty"])

        assert endpoint.await_count == 1

    async def test_empty_ids_skip_requests(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock()

        with patch(_SINGLE_ENDPOINT, new=endpoint):
            await guard_test_run_templates(mock_client, "P", [])

        endpoint.assert_not_awaited()

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_SINGLE_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="lacks permission"),
        ):
            await guard_test_run_templates(mock_client, "P", ["Empty"])

    async def test_polarion_error_blocks_write(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "backend down")
        )

        with (
            patch(_SINGLE_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await guard_test_run_templates(mock_client, "P", ["Empty"])


class TestGuardTestRunCustomFieldKeys:
    """Key-only validation via the project-wide run + template sample."""

    async def test_no_custom_fields_short_circuits(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock()

        with patch(_LIST_ENDPOINT, new=endpoint):
            await guard_test_run_custom_fields(mock_client, "P", {})

        endpoint.assert_not_awaited()

    async def test_cached_schema_passes_without_sample(
        self, mock_client: AsyncMock
    ) -> None:
        store_test_run_custom_keys("P", frozenset({"goal"}))
        endpoint = AsyncMock()

        with patch(_LIST_ENDPOINT, new=endpoint):
            await guard_test_run_custom_fields(mock_client, "P", {"goal": "x"})

        endpoint.assert_not_awaited()

    async def test_sample_unions_runs_and_templates(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            side_effect=[
                _list_ok(_tr_list({"id": "R1", "title": "r", "goal": "g"})),
                _list_ok(_tr_list({"id": "T1", "title": "t", "description": "d"})),
            ]
        )

        with patch(_LIST_ENDPOINT, new=endpoint):
            await guard_test_run_custom_fields(
                mock_client, "P", {"goal": "x", "description": "y"}
            )

        assert endpoint.await_count == 2
        first, second = endpoint.await_args_list
        assert first.args[0] == "P"
        assert first.kwargs["fields"].to_dict()["fields[testruns]"] == "@all"
        assert first.kwargs["templates"] is UNSET
        assert first.kwargs["pagesize"] == GUARD_PAGE_SIZE
        assert first.kwargs["pagenumber"] == 1
        assert second.kwargs["templates"] is True
        # Standard attributes (id/title) stay out of schema.
        assert cache_mod._test_run_custom_key_cache.get("P") == frozenset(
            {"goal", "description"}
        )

    async def test_unknown_key_against_fresh_sample_rejects(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            side_effect=[
                _list_ok(_tr_list({"id": "R1", "goal": "g"})),
                _list_ok({"data": []}),
            ]
        )

        with (
            patch(_LIST_ENDPOINT, new=endpoint),
            pytest.raises(ValueError) as exc,
        ):
            await guard_test_run_custom_fields(mock_client, "P", {"nope": 1})

        msg = str(exc.value)
        assert "nope" in msg
        assert "goal" in msg
        assert endpoint.await_count == 2

    async def test_empty_sample_fails_closed(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_list_ok({"data": []}))

        with (
            patch(_LIST_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write") as exc,
        ):
            await guard_test_run_custom_fields(mock_client, "P", {"goal": "x"})

        assert "ask the user" in str(exc.value).lower()

    async def test_malformed_data_stops_sampling_and_fails_closed(
        self, mock_client: AsyncMock
    ) -> None:
        # Non-list ``data`` end each sampling loop; nothing sampled -> refuse.
        endpoint = AsyncMock(return_value=_malformed_list_ok({"data": "junk"}))

        with (
            patch(_LIST_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await guard_test_run_custom_fields(mock_client, "P", {"goal": "x"})

        assert endpoint.await_count == 2

    async def test_cached_unknown_key_refetches_then_passes(
        self, mock_client: AsyncMock
    ) -> None:
        # Stale cached schema trigger one fresh re-sample before reject.
        store_test_run_custom_keys("P", frozenset({"goal"}))
        endpoint = AsyncMock(
            side_effect=[
                _list_ok(_tr_list({"id": "R1", "goal": "g", "description": "d"})),
                _list_ok({"data": []}),
            ]
        )

        with patch(_LIST_ENDPOINT, new=endpoint):
            await guard_test_run_custom_fields(mock_client, "P", {"description": "y"})

        assert endpoint.await_count == 2

    async def test_paginates_full_pages(self, mock_client: AsyncMock) -> None:
        page1 = _tr_list(*({"id": "R", f"k{i}": 1} for i in range(GUARD_PAGE_SIZE)))
        page2 = _tr_list({"id": "R", "late_key": 9})
        endpoint = AsyncMock(
            side_effect=[_list_ok(page1), _list_ok(page2), _list_ok({"data": []})]
        )

        with patch(_LIST_ENDPOINT, new=endpoint):
            await guard_test_run_custom_fields(mock_client, "P", {"late_key": 9})

        # Full instance page force page 2; templates add third GET.
        assert endpoint.await_count == 3
        assert [call.kwargs["pagenumber"] for call in endpoint.await_args_list] == [
            1,
            2,
            1,
        ]
        schema = cache_mod._test_run_custom_key_cache.get("P")
        assert schema is not None
        assert "late_key" in schema

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_LIST_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="lacks permission"),
        ):
            await guard_test_run_custom_fields(mock_client, "P", {"goal": "x"})

    async def test_polarion_error_blocks_write(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "backend down")
        )

        with (
            patch(_LIST_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await guard_test_run_custom_fields(mock_client, "P", {"goal": "x"})
