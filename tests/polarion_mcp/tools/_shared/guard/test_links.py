# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Link guard tests: roles, target existence, delete-time matching."""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    EnumerationsSingleGetResponse,
    LinkedworkitemsListGetResponse,
    WorkitemsListGetResponse,
)
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.models import WorkItemLinkSpec
from polarion_mcp.tools._shared.guard import (
    guard_hyperlink_roles,
    guard_work_item_link_roles,
    guard_work_item_link_targets,
    partition_delete_links,
)
from tests.polarion_mcp.tools._shared.guard._builders import (
    project_enum_response,
    workitems_response,
)

_TARGETS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard._targets.get_work_items.asyncio_detailed"
)
_ENUM_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums.get_project_enumeration.asyncio_detailed"
)
_LINKS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.links.get_linked_work_items.asyncio_detailed"
)


def _ok(
    model: WorkitemsListGetResponse
    | EnumerationsSingleGetResponse
    | LinkedworkitemsListGetResponse,
) -> Response[
    WorkitemsListGetResponse
    | EnumerationsSingleGetResponse
    | LinkedworkitemsListGetResponse
]:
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


def _project_enum_model(
    enum_name: str, ids: list[str]
) -> EnumerationsSingleGetResponse:
    return EnumerationsSingleGetResponse.from_dict(
        project_enum_response(enum_name, ids)
    )


def _linkedworkitems_model(
    composite_ids: list[str],
) -> LinkedworkitemsListGetResponse:
    """JSON:API forward-link page; ids = 5-segment composite form."""
    return LinkedworkitemsListGetResponse.from_dict(
        {
            "data": [{"type": "linkedworkitems", "id": cid} for cid in composite_ids],
            "meta": {"totalCount": len(composite_ids)},
        }
    )


def _link(target: str, *, project: str | None = None) -> WorkItemLinkSpec:
    return WorkItemLinkSpec(
        role="relates_to", target_work_item_id=target, target_project_id=project
    )


class TestGuardWorkItemLinkTargets:
    """Target-existence guard for ``create_work_item_links`` -- confirmed
    targets cache across calls (shared ``_targets`` helper).
    """

    async def test_all_targets_exist_one_get_per_project(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["A", "B"])))

        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_work_item_link_targets(
                mock_client, "P", [_link("A"), _link("B")]
            )

        endpoint.assert_awaited_once()
        args = endpoint.call_args.args
        kwargs = endpoint.call_args.kwargs
        assert args == ("P",)
        assert kwargs["query"] == "id:(A B)"
        assert kwargs["fields"].to_dict()["fields[workitems]"] == "id"
        assert kwargs["pagesize"] == 100
        assert kwargs["pagenumber"] == 1

    async def test_missing_target_raises_value_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["A"])))

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="P/B") as exc,
        ):
            await guard_work_item_link_targets(
                mock_client, "P", [_link("A"), _link("B")]
            )

        assert "dangling" in str(exc.value)

    async def test_cross_project_two_gets(self, mock_client: AsyncMock) -> None:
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
            await guard_work_item_link_targets(
                mock_client, "P", [_link("A"), _link("X", project="Q")]
            )

        assert endpoint.await_count == 2

    async def test_missing_in_cross_project_is_caught(
        self, mock_client: AsyncMock
    ) -> None:
        async def fake_endpoint(
            project_id: str, **kwargs: object
        ) -> Response[WorkitemsListGetResponse]:
            return _ok(_workitems_model(project_id, ["A"] if project_id == "P" else []))

        endpoint = AsyncMock(side_effect=fake_endpoint)

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="Q/X"),
        ):
            await guard_work_item_link_targets(
                mock_client, "P", [_link("A"), _link("X", project="Q")]
            )

    async def test_chunks_above_page_size(self, mock_client: AsyncMock) -> None:
        ids = sorted(f"WI-{n}" for n in range(150))

        async def fake_endpoint(
            project_id: str, **kwargs: object
        ) -> Response[WorkitemsListGetResponse]:
            chunk = str(kwargs["query"]).removeprefix("id:(").removesuffix(")").split()
            return _ok(_workitems_model(project_id, chunk))

        endpoint = AsyncMock(side_effect=fake_endpoint)

        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_work_item_link_targets(
                mock_client, "P", [_link(i) for i in ids]
            )

        assert endpoint.await_count == 2
        queries = [str(call.kwargs["query"]) for call in endpoint.await_args_list]
        assert [q.count(" ") + 1 for q in queries] == [100, 50]

    async def test_cache_hit_second_call_makes_zero_http_calls(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_ok(_workitems_model("P", ["A"])))

        with patch(_TARGETS_ENDPOINT, new=endpoint):
            await guard_work_item_link_targets(mock_client, "P", [_link("A")])
            assert endpoint.await_count == 1

            endpoint.reset_mock()
            await guard_work_item_link_targets(mock_client, "P", [_link("A")])

        endpoint.assert_not_awaited()

    async def test_unreachable_backend_blocks_write(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "down")
        )

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await guard_work_item_link_targets(mock_client, "P", [_link("A")])

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_TARGETS_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="lacks permission"),
        ):
            await guard_work_item_link_targets(mock_client, "P", [_link("A")])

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
            await guard_work_item_link_targets(mock_client, "P", [_link("A")])


class TestGuardWorkItemLinkRoles:
    """Link-role guard for ``create_work_item_links``."""

    async def test_valid_role_passes(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_ok(
                _project_enum_model("workitem-link-role", ["parent", "relates_to"])
            )
        )

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_work_item_link_roles(mock_client, "P", ["relates_to", "parent"])

    async def test_unknown_role_raises_with_options(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_ok(
                _project_enum_model("workitem-link-role", ["parent", "relates_to"])
            )
        )

        with (
            patch(_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="ghost_role") as exc,
        ):
            await guard_work_item_link_roles(mock_client, "P", ["ghost_role"])

        assert "relates_to" in str(exc.value)

    async def test_dedup_one_get_for_repeated_roles(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_ok(_project_enum_model("workitem-link-role", ["parent"]))
        )

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_work_item_link_roles(mock_client, "P", ["parent", "parent"])

        endpoint.assert_awaited_once()

    async def test_empty_roles_skip_check(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock()

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_work_item_link_roles(mock_client, "P", [])

        endpoint.assert_not_awaited()

    async def test_empty_option_set_defers(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_work_item_link_roles(mock_client, "P", ["anything"])

    async def test_unreachable_backend_blocks_write(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "down")
        )

        with (
            patch(_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await guard_work_item_link_roles(mock_client, "P", ["relates_to"])

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="lacks permission"),
        ):
            await guard_work_item_link_roles(mock_client, "P", ["relates_to"])


class TestGuardHyperlinkRoles:
    """Hyperlink-role guard for ``create_work_items`` / ``update_work_items``."""

    async def test_valid_role_passes(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_ok(
                _project_enum_model("hyperlink-role", ["ref_int", "ref_ext"])
            )
        )

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_hyperlink_roles(mock_client, "P", ["ref_ext"])

    async def test_unknown_role_raises_with_options(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_ok(
                _project_enum_model("hyperlink-role", ["ref_int", "ref_ext"])
            )
        )

        with (
            patch(_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="ghost") as exc,
        ):
            await guard_hyperlink_roles(mock_client, "P", ["ghost"])

        assert "ref_int" in str(exc.value)

    async def test_empty_roles_skip_check(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock()

        with patch(_ENUM_ENDPOINT, new=endpoint):
            await guard_hyperlink_roles(mock_client, "P", [])

        endpoint.assert_not_awaited()


class TestPartitionDeleteLinks:
    """Pre-read + matched/no-op split for ``delete_work_item_links``."""

    async def test_splits_matched_and_not_found_preserving_order(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_ok(
                _linkedworkitems_model(
                    ["P/MCPT-1/parent/P/MCPT-2", "P/MCPT-1/relates_to/P/MCPT-9"]
                )
            )
        )

        with patch(_LINKS_ENDPOINT, new=endpoint):
            matched, not_found = await partition_delete_links(
                mock_client,
                "P",
                "MCPT-1",
                [
                    "P/MCPT-1/relates_to/P/MCPT-9",
                    "P/MCPT-1/verifies/P/MCPT-3",
                    "P/MCPT-1/parent/P/MCPT-2",
                ],
            )

        assert matched == [
            "P/MCPT-1/relates_to/P/MCPT-9",
            "P/MCPT-1/parent/P/MCPT-2",
        ]
        assert not_found == ["P/MCPT-1/verifies/P/MCPT-3"]

    async def test_reads_only_id_field(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_ok(_linkedworkitems_model([])))

        with patch(_LINKS_ENDPOINT, new=endpoint):
            await partition_delete_links(
                mock_client, "P", "MCPT-1", ["P/MCPT-1/parent/P/MCPT-2"]
            )

        args = endpoint.call_args.args
        kwargs = endpoint.call_args.kwargs
        assert args == ("P", "MCPT-1")
        assert kwargs["fields"].to_dict()["fields[linkedworkitems]"] == "id"
        assert kwargs["pagesize"] == 100
        assert kwargs["pagenumber"] == 1

    async def test_paginates_above_page_size(self, mock_client: AsyncMock) -> None:
        full = [f"P/MCPT-1/relates_to/P/WI-{n}" for n in range(100)]
        tail = ["P/MCPT-1/relates_to/P/WI-100"]

        async def fake_endpoint(
            project_id: str, work_item_id: str, **kwargs: object
        ) -> Response[LinkedworkitemsListGetResponse]:
            page = kwargs["pagenumber"]
            return _ok(_linkedworkitems_model(full if page == 1 else tail))

        endpoint = AsyncMock(side_effect=fake_endpoint)

        with patch(_LINKS_ENDPOINT, new=endpoint):
            matched, not_found = await partition_delete_links(
                mock_client,
                "P",
                "MCPT-1",
                ["P/MCPT-1/relates_to/P/WI-100"],
            )

        assert endpoint.await_count == 2
        assert matched == ["P/MCPT-1/relates_to/P/WI-100"]
        assert not_found == []

    async def test_source_wi_404_raises_value_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "not found"))

        with (
            patch(_LINKS_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="Source work item 'MCPT-1' not found"),
        ):
            await partition_delete_links(
                mock_client,
                "P",
                "MCPT-1",
                ["P/MCPT-1/parent/P/MCPT-2"],
            )

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "auth"))

        with patch(_LINKS_ENDPOINT, new=endpoint), pytest.raises(PermissionError):
            await partition_delete_links(
                mock_client,
                "P",
                "MCPT-1",
                ["P/MCPT-1/parent/P/MCPT-2"],
            )

    async def test_unreachable_backend_blocks_with_runtime_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "down")
        )

        with (
            patch(_LINKS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the delete"),
        ):
            await partition_delete_links(
                mock_client,
                "P",
                "MCPT-1",
                ["P/MCPT-1/parent/P/MCPT-2"],
            )
