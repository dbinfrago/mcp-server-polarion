# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Shared target-existence helper tests: chunked queries + positive cache."""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import WorkitemsListGetResponse
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.tools._shared.guard._targets import (
    existing_target_ids,
    missing_work_item_targets,
)
from tests.polarion_mcp.tools._shared.guard._builders import workitems_response

_ENDPOINT = "polarion_mcp.tools._shared.guard._targets.get_work_items.asyncio_detailed"


def _ok[ModelT](model: ModelT) -> Response[ModelT]:
    return Response(status_code=HTTPStatus.OK, content=b"", headers={}, parsed=model)


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    return Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )


def _workitems_model(project_id: str, short_ids: list[str]) -> WorkitemsListGetResponse:
    return WorkitemsListGetResponse.from_dict(workitems_response(project_id, short_ids))


class _NonListWorkitemsResponse:
    def to_dict(self) -> dict[str, object]:
        return {"data": {"id": "P/A"}}


class TestExistingTargetIds:
    """``existing_target_ids`` -- chunked ``id:(...)`` probe."""

    async def test_queries_sorted_ids_and_returns_short_ids(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["A", "B"])))

        with patch(_ENDPOINT, new=endpoint):
            found = await existing_target_ids(mock_client, "P", frozenset({"B", "A"}))

        assert found == frozenset({"A", "B"})
        endpoint.assert_awaited_once()
        assert endpoint.call_args.args == ("P",)
        kwargs = endpoint.call_args.kwargs
        assert kwargs["fields"].to_dict()["fields[workitems]"] == "id"
        assert kwargs["query"] == "id:(A B)"
        assert kwargs["pagesize"] == 100
        assert kwargs["pagenumber"] == 1

    async def test_chunks_above_page_size(self, mock_client: AsyncMock) -> None:
        ids = frozenset(f"WI-{n}" for n in range(150))
        first = sorted(ids)[:100]
        second = sorted(ids)[100:]
        endpoint = AsyncMock(
            side_effect=[
                _ok(_workitems_model("P", first)),
                _ok(_workitems_model("P", second)),
            ]
        )

        with patch(_ENDPOINT, new=endpoint):
            found = await existing_target_ids(mock_client, "P", ids)

        assert found == ids
        assert endpoint.await_count == 2
        assert [call.args for call in endpoint.call_args_list] == [("P",), ("P",)]
        assert [call.kwargs["query"] for call in endpoint.call_args_list] == [
            f"id:({' '.join(first)})",
            f"id:({' '.join(second)})",
        ]
        assert [call.kwargs["pagesize"] for call in endpoint.call_args_list] == [
            100,
            100,
        ]
        assert [call.kwargs["pagenumber"] for call in endpoint.call_args_list] == [1, 1]

    async def test_non_list_data_yields_empty(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_ok(_NonListWorkitemsResponse()))

        with patch(_ENDPOINT, new=endpoint):
            assert await existing_target_ids(mock_client, "P", frozenset({"A"})) == (
                frozenset()
            )


class TestMissingWorkItemTargets:
    """``missing_work_item_targets`` -- grouped probe + confirmed-positive cache."""

    async def test_all_existing_returns_empty(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["A"])))

        with patch(_ENDPOINT, new=endpoint):
            assert await missing_work_item_targets(mock_client, {"P": {"A"}}) == []

    async def test_missing_ids_returned_qualified_and_sorted(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", [])))

        with patch(_ENDPOINT, new=endpoint):
            missing = await missing_work_item_targets(mock_client, {"P": {"B", "A"}})

        assert missing == ["P/A", "P/B"]

    async def test_project_404_marks_whole_group_missing(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.NOT_FOUND, "no such project")
        )

        with patch(_ENDPOINT, new=endpoint):
            missing = await missing_work_item_targets(mock_client, {"P": {"A"}})

        assert missing == ["P/A"]

    async def test_confirmed_ids_cached_across_calls(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["A"])))

        with patch(_ENDPOINT, new=endpoint):
            await missing_work_item_targets(mock_client, {"P": {"A"}})
            endpoint.reset_mock()

            await missing_work_item_targets(mock_client, {"P": {"A"}})

        endpoint.assert_not_awaited()

    async def test_missing_ids_never_cached_as_negative(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            side_effect=[
                _ok(_workitems_model("P", [])),
                _ok(_workitems_model("P", ["A"])),
            ]
        )

        with patch(_ENDPOINT, new=endpoint):
            assert await missing_work_item_targets(mock_client, {"P": {"A"}}) == ["P/A"]
            assert await missing_work_item_targets(mock_client, {"P": {"A"}}) == []

        assert endpoint.await_count == 2

    async def test_partial_cache_queries_only_misses(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            side_effect=[
                _ok(_workitems_model("P", ["A"])),
                _ok(_workitems_model("P", ["B"])),
            ]
        )

        with patch(_ENDPOINT, new=endpoint):
            await missing_work_item_targets(mock_client, {"P": {"A"}})
            endpoint.reset_mock()

            await missing_work_item_targets(mock_client, {"P": {"A", "B"}})

        endpoint.assert_awaited_once()
        assert endpoint.call_args.kwargs["query"] == "id:(B)"

    async def test_unreachable_backend_fails_closed(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "backend down")
        )

        with (
            patch(_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await missing_work_item_targets(mock_client, {"P": {"A"}})

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await missing_work_item_targets(mock_client, {"P": {"A"}})
