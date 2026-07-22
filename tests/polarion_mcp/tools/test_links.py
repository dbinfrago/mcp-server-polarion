# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Work item link tool tests."""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from http import HTTPStatus
from typing import Annotated, cast, get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    EnumerationsSingleGetResponse,
    LinkedworkitemsListDeleteRequest,
    LinkedworkitemsListGetResponse,
    LinkedworkitemsListPostRequest,
    LinkedworkitemsListPostResponse,
    LinkedworkitemsSinglePatchRequest,
    WorkitemsListGetResponse,
)
from polarion_rest_api_client.open_api_client.types import Response
from pydantic import TypeAdapter, ValidationError

from polarion_mcp.models import (
    PaginatedResult,
    WorkItemLink,
    WorkItemLinkRef,
    WorkItemLinksCreateResult,
    WorkItemLinksDeleteResult,
    WorkItemLinkSpec,
    WorkItemLinkUpdateResult,
    WorkItemLinkUpdateSpec,
)
from polarion_mcp.server import mcp
from polarion_mcp.tools.links import (
    _build_create_links_payload,
    _build_delete_links_payload,
    _build_update_link_payload,
    create_work_item_links,
    delete_work_item_links,
    list_work_item_links,
    update_work_item_link,
)

_FORWARD_ENDPOINT = "polarion_mcp.tools.links.get_linked_work_items.asyncio_detailed"
_BACK_ENDPOINT = "polarion_mcp.tools.links.get_work_items.asyncio_detailed"
_POST_ENDPOINT = "polarion_mcp.tools.links.post_linked_work_items.asyncio_detailed"
_DELETE_ENDPOINT = "polarion_mcp.tools.links.delete_linked_work_items.asyncio_detailed"
_PATCH_ENDPOINT = "polarion_mcp.tools.links.patch_linked_work_item.asyncio_detailed"
_TARGETS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard._targets.get_work_items.asyncio_detailed"
)
_LINK_GUARD_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.links.get_linked_work_items.asyncio_detailed"
)
_ENUM_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums.get_project_enumeration.asyncio_detailed"
)


def _forward_ok(
    body: Mapping[str, object],
) -> Response[LinkedworkitemsListGetResponse]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=LinkedworkitemsListGetResponse.from_dict(dict(body)),
    )


def _back_ok(body: Mapping[str, object]) -> Response[WorkitemsListGetResponse]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=WorkitemsListGetResponse.from_dict(dict(body)),
    )


def _post_ok(
    body: Mapping[str, object],
) -> Response[LinkedworkitemsListPostResponse]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=LinkedworkitemsListPostResponse.from_dict(dict(body)),
    )


def _enum_ok(body: Mapping[str, object]) -> Response[EnumerationsSingleGetResponse]:
    return Response(
        status_code=HTTPStatus.OK,
        content=b"",
        headers={},
        parsed=EnumerationsSingleGetResponse.from_dict(dict(body)),
    )


def _no_content() -> Response[object]:
    return Response(
        status_code=HTTPStatus.NO_CONTENT, content=b"", headers={}, parsed=None
    )


def _error(status: HTTPStatus, detail: str) -> Response[object]:
    return Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )


def _project_enum_get_response(enum_name: str, ids: list[str]) -> dict[str, object]:
    """Single-enumeration response: ``data`` = dict, options nested under."""
    return {
        "data": {
            "type": "enumerations",
            "id": enum_name,
            "attributes": {"options": [{"id": i, "name": i} for i in ids]},
        }
    }


def _targets_response(project_id: str, ids: list[str]) -> dict[str, object]:
    return {"data": [{"type": "workitems", "id": f"{project_id}/{i}"} for i in ids]}


def _forward_links_response(composite_ids: list[str]) -> dict[str, object]:
    """JSON:API forward-link page used by delete pre-read."""
    return {
        "data": [{"type": "linkedworkitems", "id": cid} for cid in composite_ids],
        "meta": {"totalCount": len(composite_ids)},
    }


def _target_ids_from_query(endpoint: AsyncMock) -> list[str]:
    query = endpoint.call_args.kwargs["query"]
    return query.removeprefix("id:(").removesuffix(")").split()


@contextmanager
def _guard_patches(
    *,
    target_ids: list[str] | None = None,
    roles: list[str] | None = None,
) -> Iterator[tuple[AsyncMock, AsyncMock]]:
    target_endpoint = AsyncMock(
        return_value=_back_ok(_targets_response("MyProj", target_ids or ["MCPT-2"]))
    )
    enum_endpoint = AsyncMock(
        return_value=_enum_ok(
            _project_enum_get_response("workitem-link-role", roles or [])
        )
    )
    with (
        patch(_TARGETS_ENDPOINT, new=target_endpoint),
        patch(_ENUM_ENDPOINT, new=enum_endpoint),
    ):
        yield target_endpoint, enum_endpoint


class TestListWorkItemLinks:
    """``list_work_item_links`` tool."""

    async def test_forward_returns_paginated_result(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_forward_ok(
                {
                    "data": [
                        {
                            "id": "proj1/MCPT-001/parent/proj1/MCPT-010",
                            "attributes": {"role": "parent", "suspect": False},
                            "relationships": {
                                "workItem": {
                                    "data": {
                                        "type": "workitems",
                                        "id": "proj1/MCPT-010",
                                    }
                                },
                            },
                        },
                    ],
                    "included": [
                        {
                            "type": "workitems",
                            "id": "proj1/MCPT-010",
                            "attributes": {
                                "title": "Parent Item",
                                "type": "heading",
                                "status": "open",
                            },
                            "relationships": {
                                "module": {
                                    "data": {
                                        "type": "documents",
                                        "id": "proj1/Design/SRS",
                                    }
                                },
                            },
                        },
                    ],
                    "meta": {"totalCount": 1},
                }
            )
        )

        with patch(_FORWARD_ENDPOINT, new=endpoint):
            result = await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="forward",
                page_size=100,
                page_number=1,
            )

        assert isinstance(result, PaginatedResult)
        assert result.total_count == 1
        assert result.page == 1
        assert result.page_size == 100
        assert result.has_more is False
        assert len(result.items) == 1

        fwd = result.items[0]
        assert isinstance(fwd, WorkItemLink)
        assert fwd.direction == "forward"
        assert fwd.id == "MCPT-010"
        assert fwd.role == "parent"
        assert fwd.title == "Parent Item"
        assert fwd.suspect is False
        assert fwd.type == "heading"
        assert fwd.status == "open"
        assert fwd.space_id == "Design"
        assert fwd.document_name == "SRS"

    async def test_forward_signals_has_more_when_total_exceeds_page(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_forward_ok(
                {
                    "data": [
                        {
                            "id": f"proj1/MCPT-001/parent/proj1/MCPT-{i:03d}",
                            "attributes": {"role": "parent", "suspect": False},
                            "relationships": {
                                "workItem": {
                                    "data": {
                                        "type": "workitems",
                                        "id": f"proj1/MCPT-{i:03d}",
                                    }
                                },
                            },
                        }
                        for i in range(2)
                    ],
                    "included": [
                        {
                            "type": "workitems",
                            "id": f"proj1/MCPT-{i:03d}",
                            "attributes": {
                                "title": f"work item {i}",
                                "type": "requirement",
                                "status": "open",
                            },
                        }
                        for i in range(2)
                    ],
                    "meta": {"totalCount": 5},
                }
            )
        )

        with patch(_FORWARD_ENDPOINT, new=endpoint):
            result = await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="forward",
                page_size=2,
                page_number=1,
            )

        assert result.total_count == 5
        assert result.page == 1
        assert result.page_size == 2
        assert result.has_more is True
        assert len(result.items) == 2

    async def test_forward_passes_pagination_params(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_forward_ok({"data": []}))

        with patch(_FORWARD_ENDPOINT, new=endpoint):
            await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="forward",
                page_size=25,
                page_number=3,
            )

        assert endpoint.call_args.args == ("proj1", "MCPT-001")
        kwargs = endpoint.call_args.kwargs
        fields = kwargs["fields"].to_dict()
        assert fields["fields[linkedworkitems]"] == "@all"
        assert "fields[workitems]" in fields
        assert kwargs["include"] == "workItem"
        assert kwargs["pagesize"] == 25
        assert kwargs["pagenumber"] == 3

    async def test_back_returns_paginated_result(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_back_ok(
                {
                    "data": [
                        {
                            "id": "proj1/MCPT-020",
                            "attributes": {
                                "title": "Related Item",
                                "type": "requirement",
                                "status": "draft",
                            },
                            "relationships": {
                                "module": {
                                    "data": {
                                        "type": "documents",
                                        "id": "proj1/Requirements/SysRS",
                                    }
                                },
                            },
                        },
                        {
                            "id": "proj1/MCPT-030",
                            "attributes": {
                                "title": "Verifier Item",
                                "type": "testCase",
                                "status": "approved",
                            },
                        },
                    ],
                    "meta": {"totalCount": 2},
                }
            )
        )

        with patch(_BACK_ENDPOINT, new=endpoint):
            result = await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="back",
                page_size=100,
                page_number=1,
            )

        assert isinstance(result, PaginatedResult)
        assert result.total_count == 2
        assert result.has_more is False
        assert len(result.items) == 2

        back_by_id = {item.id: item for item in result.items}
        assert set(back_by_id) == {"MCPT-020", "MCPT-030"}
        for item in result.items:
            assert item.direction == "back"
            assert item.role is None
            assert item.suspect is False
        assert back_by_id["MCPT-020"].type == "requirement"
        assert back_by_id["MCPT-020"].space_id == "Requirements"
        assert back_by_id["MCPT-020"].document_name == "SysRS"
        assert back_by_id["MCPT-030"].space_id == ""

    async def test_back_passes_pagination_params(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_back_ok({"data": []}))

        with patch(_BACK_ENDPOINT, new=endpoint):
            await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="back",
                page_size=10,
                page_number=2,
            )

        assert endpoint.call_args.args == ("proj1",)
        kwargs = endpoint.call_args.kwargs
        assert kwargs["fields"].to_dict()["fields[workitems]"]
        assert kwargs["query"] == "linkedWorkItems:MCPT-001"
        assert kwargs["pagesize"] == 10
        assert kwargs["pagenumber"] == 2

    async def test_no_links_returns_empty_page(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_forward_ok({"data": []}))

        with patch(_FORWARD_ENDPOINT, new=endpoint):
            result = await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="forward",
                page_size=100,
                page_number=1,
            )

        assert result.items == []
        assert result.total_count == 0
        assert result.has_more is False

    async def test_forward_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "Not found"))

        with (
            patch(_FORWARD_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="not found"),
        ):
            await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-999",
                direction="forward",
                page_size=100,
                page_number=1,
            )

    async def test_back_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "Not found"))

        with (
            patch(_BACK_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="not found"),
        ):
            await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-999",
                direction="back",
                page_size=100,
                page_number=1,
            )

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "Forbidden"))

        with (
            patch(_FORWARD_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="forward",
                page_size=100,
                page_number=1,
            )

    async def test_back_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Boom")
        )

        with (
            patch(_BACK_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Backlink query failed"),
        ):
            await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id="MCPT-001",
                direction="back",
                page_size=100,
                page_number=1,
            )

    async def test_direction_default_is_forward_in_registered_schema(self) -> None:
        tools = await mcp.list_tools()
        tool = next(t for t in tools if t.name == "list_work_item_links")
        direction_schema = tool.parameters["properties"]["direction"]
        assert direction_schema["default"] == "forward"
        assert direction_schema["enum"] == ["forward", "back"]

    @pytest.mark.parametrize(
        "bad_id",
        [
            "MCPT-1 OR title:*",
            "MCPT-1:foo",
            "*MCPT*",
            "MCPT-1\\",
            "MCPT-1/MCPT-2",
            "MCPT 1",
            "",
        ],
    )
    async def test_back_direction_rejects_lucene_metacharacters(
        self,
        mock_ctx: MagicMock,
        mock_client: AsyncMock,
        bad_id: str,
    ) -> None:
        endpoint = AsyncMock(return_value=_back_ok({"data": []}))
        with (
            patch(_BACK_ENDPOINT, new=endpoint),
            pytest.raises(ValueError, match="Lucene"),
        ):
            await list_work_item_links(
                mock_ctx,
                project_id="proj1",
                work_item_id=bad_id,
                direction="back",
                page_size=10,
                page_number=1,
            )
        endpoint.assert_not_called()


class TestBuildCreateLinksPayload:
    """Private ``_build_create_links_payload`` helper."""

    def test_single_spec_minimal_skips_revision(self) -> None:
        payload = _build_create_links_payload(
            source_project_id="MyProj",
            links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
        )

        data = cast(list[dict[str, object]], payload["data"])
        assert len(data) == 1
        item = data[0]
        assert item["type"] == "linkedworkitems"
        attrs = cast(dict[str, object], item["attributes"])
        assert attrs == {"role": "parent", "suspect": False}
        rels = cast(dict[str, object], item["relationships"])
        wi_rel = cast(dict[str, object], rels["workItem"])
        assert wi_rel["data"] == {"type": "workitems", "id": "MyProj/MCPT-2"}

    def test_revision_inlined_when_set(self) -> None:
        payload = _build_create_links_payload(
            source_project_id="MyProj",
            links=[
                WorkItemLinkSpec(
                    role="verifies",
                    target_work_item_id="MCPT-2",
                    suspect=True,
                    revision="r1234",
                ),
            ],
        )

        attrs = cast(
            dict[str, object],
            cast(list[dict[str, object]], payload["data"])[0]["attributes"],
        )
        assert attrs == {"role": "verifies", "suspect": True, "revision": "r1234"}

    def test_cross_project_target_in_relationship_id(self) -> None:
        payload = _build_create_links_payload(
            source_project_id="MyProj",
            links=[
                WorkItemLinkSpec(
                    role="relates_to",
                    target_work_item_id="MCPT-99",
                    target_project_id="OtherProj",
                ),
            ],
        )

        rels = cast(
            dict[str, object],
            cast(list[dict[str, object]], payload["data"])[0]["relationships"],
        )
        wi_rel = cast(dict[str, object], rels["workItem"])
        assert wi_rel["data"] == {"type": "workitems", "id": "OtherProj/MCPT-99"}

    def test_multiple_specs_preserve_order(self) -> None:
        payload = _build_create_links_payload(
            source_project_id="MyProj",
            links=[
                WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2"),
                WorkItemLinkSpec(role="verifies", target_work_item_id="MCPT-3"),
                WorkItemLinkSpec(
                    role="relates_to",
                    target_work_item_id="MCPT-9",
                    target_project_id="OtherProj",
                ),
            ],
        )

        data = cast(list[dict[str, object]], payload["data"])
        assert len(data) == 3
        roles = [cast(dict[str, object], item["attributes"])["role"] for item in data]
        assert roles == ["parent", "verifies", "relates_to"]
        target_ids = [
            cast(
                dict[str, object],
                cast(dict[str, object], item["relationships"])["workItem"],
            )["data"]
            for item in data
        ]
        assert target_ids == [
            {"type": "workitems", "id": "MyProj/MCPT-2"},
            {"type": "workitems", "id": "MyProj/MCPT-3"},
            {"type": "workitems", "id": "OtherProj/MCPT-9"},
        ]


class TestCreateWorkItemLinksDryRun:
    """``create_work_item_links`` with ``dry_run=True``."""

    async def test_dry_run_returns_payload_without_calling_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(return_value=_post_ok({"data": []}))
        with _guard_patches(), patch(_POST_ENDPOINT, new=post_endpoint):
            result = await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=True,
            )

        post_endpoint.assert_not_called()
        assert isinstance(result, WorkItemLinksCreateResult)
        assert result.dry_run is True
        assert result.created is False
        assert result.link_ids == []
        assert result.payload_preview is not None
        item = cast(list[dict[str, object]], result.payload_preview["data"])[0]
        attrs = cast(dict[str, object], item["attributes"])
        assert attrs == {"role": "parent", "suspect": False}
        rels = cast(dict[str, object], item["relationships"])
        wi_rel = cast(dict[str, object], rels["workItem"])
        assert wi_rel["data"] == {"type": "workitems", "id": "MyProj/MCPT-2"}


class TestCreateWorkItemLinksTargetGuard:
    """Target-existence guard run before write, on dry-run too."""

    async def test_dry_run_missing_target_raises_without_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        target_endpoint = AsyncMock(return_value=_back_ok({"data": []}))
        post_endpoint = AsyncMock(return_value=_post_ok({"data": []}))

        with (
            patch(_TARGETS_ENDPOINT, new=target_endpoint),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(ValueError, match="MyProj/MCPT-2"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=True,
            )

        post_endpoint.assert_not_called()

    async def test_real_missing_target_raises_without_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        target_endpoint = AsyncMock(return_value=_back_ok({"data": []}))
        post_endpoint = AsyncMock(return_value=_post_ok({"data": []}))

        with (
            patch(_TARGETS_ENDPOINT, new=target_endpoint),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(ValueError, match="dangling"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

        post_endpoint.assert_not_called()


class TestCreateWorkItemLinksRoleGuard:
    """Link-role guard run after target guard, before write."""

    async def test_unknown_role_raises_without_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(return_value=_post_ok({"data": []}))

        with (
            _guard_patches(target_ids=["MCPT-2"], roles=["parent", "relates_to"]),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(ValueError, match="ghost_role") as exc,
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkSpec(role="ghost_role", target_work_item_id="MCPT-2")
                ],
                dry_run=True,
            )

        assert "relates_to" in str(exc.value)
        post_endpoint.assert_not_called()

    async def test_valid_role_proceeds_to_post(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_post_ok(
                {
                    "data": [
                        {
                            "type": "linkedworkitems",
                            "id": "MyProj/MCPT-1/parent/MyProj/MCPT-2",
                        }
                    ]
                }
            )
        )

        with (
            _guard_patches(target_ids=["MCPT-2"], roles=["parent", "relates_to"]),
            patch(_POST_ENDPOINT, new=post_endpoint),
        ):
            result = await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

        assert result.created is True
        post_endpoint.assert_called_once()

    async def test_target_guard_runs_before_role_guard(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        target_endpoint = AsyncMock(return_value=_back_ok({"data": []}))
        enum_endpoint = AsyncMock(
            return_value=_enum_ok(_project_enum_get_response("x", []))
        )
        post_endpoint = AsyncMock(return_value=_post_ok({"data": []}))

        with (
            patch(_TARGETS_ENDPOINT, new=target_endpoint),
            patch(_ENUM_ENDPOINT, new=enum_endpoint),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(ValueError, match="MyProj/MCPT-2"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkSpec(role="ghost_role", target_work_item_id="MCPT-2")
                ],
                dry_run=True,
            )

        enum_endpoint.assert_not_called()
        post_endpoint.assert_not_called()


class TestCreateWorkItemLinksHappyPath:
    """Successful ``create_work_item_links`` call."""

    async def test_returns_composite_link_ids_on_201(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_post_ok(
                {
                    "data": [
                        {
                            "type": "linkedworkitems",
                            "id": "MyProj/MCPT-1/parent/MyProj/MCPT-2",
                            "links": {"self": "..."},
                        },
                        {
                            "type": "linkedworkitems",
                            "id": "MyProj/MCPT-1/verifies/MyProj/MCPT-3",
                        },
                    ]
                }
            )
        )

        with (
            _guard_patches(target_ids=["MCPT-2", "MCPT-3"]),
            patch(_POST_ENDPOINT, new=post_endpoint),
        ):
            result = await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2"),
                    WorkItemLinkSpec(role="verifies", target_work_item_id="MCPT-3"),
                ],
                dry_run=False,
            )

        assert isinstance(result, WorkItemLinksCreateResult)
        assert result.created is True
        assert result.dry_run is False
        assert result.link_ids == [
            "MyProj/MCPT-1/parent/MyProj/MCPT-2",
            "MyProj/MCPT-1/verifies/MyProj/MCPT-3",
        ]
        assert result.payload_preview is None

    async def test_post_called_with_correct_path_and_body(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_post_ok(
                {
                    "data": [
                        {
                            "type": "linkedworkitems",
                            "id": "MyProj/MCPT-1/relates_to/MyProj/MCPT-2",
                        }
                    ]
                }
            )
        )

        with (
            _guard_patches(target_ids=["MCPT-2"]),
            patch(_POST_ENDPOINT, new=post_endpoint),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkSpec(role="relates_to", target_work_item_id="MCPT-2"),
                ],
                dry_run=False,
            )

        assert post_endpoint.call_args.args == ("MyProj", "MCPT-1")
        expected = _build_create_links_payload(
            source_project_id="MyProj",
            links=[WorkItemLinkSpec(role="relates_to", target_work_item_id="MCPT-2")],
        )
        body = post_endpoint.call_args.kwargs["body"].to_dict()
        assert body == LinkedworkitemsListPostRequest.from_dict(expected).to_dict()
        assert body["data"][0]["relationships"]["workItem"]["data"]["id"] == (
            "MyProj/MCPT-2"
        )

    async def test_cross_project_target_uses_explicit_target_project(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_post_ok(
                {
                    "data": [
                        {
                            "type": "linkedworkitems",
                            "id": "MyProj/MCPT-1/verifies/OtherProj/MCPT-9",
                        }
                    ]
                }
            )
        )

        with (
            _guard_patches(target_ids=["MCPT-9"]),
            patch(_POST_ENDPOINT, new=post_endpoint),
        ):
            result = await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkSpec(
                        role="verifies",
                        target_work_item_id="MCPT-9",
                        target_project_id="OtherProj",
                    ),
                ],
                dry_run=False,
            )

        assert result.link_ids == ["MyProj/MCPT-1/verifies/OtherProj/MCPT-9"]
        body = post_endpoint.call_args.kwargs["body"].to_dict()
        assert body["data"][0]["relationships"]["workItem"]["data"]["id"] == (
            "OtherProj/MCPT-9"
        )


class TestCreateWorkItemLinksErrorMapping:
    """Domain exceptions mapped at tool layer."""

    async def test_401_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(return_value=_error(HTTPStatus.UNAUTHORIZED, "auth"))

        with (
            _guard_patches(),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

    async def test_404_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.NOT_FOUND, "not found")
        )

        with (
            _guard_patches(),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(ValueError, match="list_work_items"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

    async def test_generic_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.CONFLICT, "duplicate link")
        )

        with (
            _guard_patches(),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(RuntimeError, match="create work item links"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )


class TestCreateWorkItemLinksResponseParsing:
    """Unexpected 2xx response shapes from Polarion."""

    async def test_empty_data_array_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(return_value=_post_ok({"data": []}))

        with (
            _guard_patches(),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(RuntimeError, match="0 ids for 1 submitted"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

    async def test_missing_id_field_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_post_ok({"data": [{"type": "linkedworkitems"}]})
        )

        with (
            _guard_patches(),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(RuntimeError, match="0 ids for 1 submitted"),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

    async def test_id_count_mismatch_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        post_endpoint = AsyncMock(
            return_value=_post_ok(
                {
                    "data": [
                        {
                            "type": "linkedworkitems",
                            "id": "MyProj/MCPT-1/parent/MyProj/MCPT-2",
                        }
                    ]
                }
            )
        )

        with (
            _guard_patches(target_ids=["MCPT-2", "MCPT-3"]),
            patch(_POST_ENDPOINT, new=post_endpoint),
            pytest.raises(
                RuntimeError, match=r"1 ids for 2 submitted.*list_work_item_links"
            ),
        ):
            await create_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-2"),
                    WorkItemLinkSpec(role="parent", target_work_item_id="MCPT-3"),
                ],
                dry_run=False,
            )


class TestCreateWorkItemLinksFieldValidation:
    """``min_length=1`` constraints on required parameters."""

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(create_work_item_links)
        sig = inspect.signature(create_work_item_links)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_project_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("project_id").validate_python("")

    def test_work_item_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("work_item_id").validate_python("")

    def test_links_rejects_empty_list(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("links").validate_python([])

    def test_over_cap_links_rejected(self) -> None:
        too_many = [
            {"role": "parent", "target_work_item_id": "MCPT-2"} for _ in range(51)
        ]
        with pytest.raises(ValidationError):
            self._adapter_for("links").validate_python(too_many)

    def test_cap_boundary_accepted(self) -> None:
        exactly_50 = [
            {"role": "parent", "target_work_item_id": "MCPT-2"} for _ in range(50)
        ]
        result = cast(
            list[object], self._adapter_for("links").validate_python(exactly_50)
        )
        assert len(result) == 50

    def test_spec_role_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            WorkItemLinkSpec(role="", target_work_item_id="MCPT-2")

    def test_spec_target_work_item_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            WorkItemLinkSpec(role="parent", target_work_item_id="")

    def test_required_string_fields_accept_non_empty(self) -> None:
        for name in ("project_id", "work_item_id"):
            assert self._adapter_for(name).validate_python("x") == "x"


class TestBuildDeleteLinksPayload:
    """Private ``_build_delete_links_payload`` helper."""

    def test_single_ref_composite_id_same_project(self) -> None:
        link_ids, payload = _build_delete_links_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
        )

        assert link_ids == ["MyProj/MCPT-1/parent/MyProj/MCPT-2"]
        data = cast(list[dict[str, object]], payload["data"])
        assert data == [
            {"type": "linkedworkitems", "id": "MyProj/MCPT-1/parent/MyProj/MCPT-2"}
        ]

    def test_cross_project_composite_id(self) -> None:
        link_ids, _payload = _build_delete_links_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            links=[
                WorkItemLinkRef(
                    role="verifies",
                    target_work_item_id="MCPT-9",
                    target_project_id="OtherProj",
                ),
            ],
        )

        assert link_ids == ["MyProj/MCPT-1/verifies/OtherProj/MCPT-9"]

    def test_multiple_refs_preserve_order(self) -> None:
        link_ids, payload = _build_delete_links_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            links=[
                WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2"),
                WorkItemLinkRef(role="verifies", target_work_item_id="MCPT-3"),
            ],
        )

        assert link_ids == [
            "MyProj/MCPT-1/parent/MyProj/MCPT-2",
            "MyProj/MCPT-1/verifies/MyProj/MCPT-3",
        ]
        ids_in_body = [
            cast(dict[str, object], item)["id"]
            for item in cast(list[dict[str, object]], payload["data"])
        ]
        assert ids_in_body == link_ids


class TestDeleteWorkItemLinksDryRun:
    """``delete_work_item_links`` with ``dry_run=True``."""

    async def test_dry_run_returns_payload_without_calling_delete(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(
                _forward_links_response(["MyProj/MCPT-1/parent/MyProj/MCPT-2"])
            )
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
        ):
            result = await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2"),
                    WorkItemLinkRef(role="verifies", target_work_item_id="MCPT-3"),
                ],
                dry_run=True,
            )

        delete_endpoint.assert_not_called()
        assert isinstance(result, WorkItemLinksDeleteResult)
        assert result.dry_run is True
        assert result.deleted is False
        assert result.link_ids == [
            "MyProj/MCPT-1/parent/MyProj/MCPT-2",
            "MyProj/MCPT-1/verifies/MyProj/MCPT-3",
        ]
        assert result.deleted_link_ids == ["MyProj/MCPT-1/parent/MyProj/MCPT-2"]
        assert result.not_found_link_ids == ["MyProj/MCPT-1/verifies/MyProj/MCPT-3"]
        assert result.payload_preview is not None
        body_ids = [
            cast(dict[str, object], item)["id"]
            for item in cast(list[dict[str, object]], result.payload_preview["data"])
        ]
        assert body_ids == result.link_ids


class TestDeleteWorkItemLinksHappyPath:
    """Successful ``delete_work_item_links`` call."""

    async def test_returns_deleted_true_on_204(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(
                _forward_links_response(["MyProj/MCPT-1/parent/MyProj/MCPT-2"])
            )
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
        ):
            result = await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

        assert isinstance(result, WorkItemLinksDeleteResult)
        assert result.deleted is True
        assert result.dry_run is False
        assert result.link_ids == ["MyProj/MCPT-1/parent/MyProj/MCPT-2"]
        assert result.deleted_link_ids == ["MyProj/MCPT-1/parent/MyProj/MCPT-2"]
        assert result.not_found_link_ids == []
        assert result.payload_preview is None

    async def test_matched_and_no_op_split_on_mixed_batch(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(
                _forward_links_response(["MyProj/MCPT-1/parent/MyProj/MCPT-2"])
            )
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
        ):
            result = await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2"),
                    WorkItemLinkRef(role="verifies", target_work_item_id="MCPT-3"),
                ],
                dry_run=False,
            )

        delete_endpoint.assert_awaited_once()
        assert result.deleted_link_ids == ["MyProj/MCPT-1/parent/MyProj/MCPT-2"]
        assert result.not_found_link_ids == ["MyProj/MCPT-1/verifies/MyProj/MCPT-3"]

    async def test_full_miss_reports_all_not_found(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(_forward_links_response([]))
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
        ):
            result = await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

        assert result.deleted_link_ids == []
        assert result.not_found_link_ids == ["MyProj/MCPT-1/parent/MyProj/MCPT-2"]

    async def test_delete_called_with_correct_path_and_body(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(_forward_links_response([]))
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
        ):
            await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[
                    WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2"),
                    WorkItemLinkRef(role="verifies", target_work_item_id="MCPT-3"),
                ],
                dry_run=False,
            )

        assert delete_endpoint.call_args.args == ("MyProj", "MCPT-1")
        expected = _build_delete_links_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            links=[
                WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2"),
                WorkItemLinkRef(role="verifies", target_work_item_id="MCPT-3"),
            ],
        )[1]
        body = delete_endpoint.call_args.kwargs["body"].to_dict()
        assert body == LinkedworkitemsListDeleteRequest.from_dict(expected).to_dict()
        ids = [item["id"] for item in body["data"]]
        assert ids == [
            "MyProj/MCPT-1/parent/MyProj/MCPT-2",
            "MyProj/MCPT-1/verifies/MyProj/MCPT-3",
        ]

    async def test_target_project_defaults_to_source(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(_forward_links_response([]))
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
        ):
            result = await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

        assert result.link_ids == ["MyProj/MCPT-1/parent/MyProj/MCPT-2"]


class TestDeleteWorkItemLinksErrorMapping:
    """Domain exceptions mapped at tool layer."""

    async def test_401_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(
                _forward_links_response(["MyProj/MCPT-1/parent/MyProj/MCPT-2"])
            )
        )
        delete_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.UNAUTHORIZED, "auth")
        )

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

    async def test_404_raises_value_error_about_source_wi(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(
                _forward_links_response(["MyProj/MCPT-1/parent/MyProj/MCPT-2"])
            )
        )
        delete_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.NOT_FOUND, "not found")
        )

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
            pytest.raises(ValueError, match="Source work item 'MCPT-1' not found"),
        ):
            await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

    async def test_generic_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_forward_ok(
                _forward_links_response(["MyProj/MCPT-1/parent/MyProj/MCPT-2"])
            )
        )
        delete_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "server error")
        )

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
            pytest.raises(RuntimeError, match="delete work item links"),
        ):
            await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )

    async def test_preread_404_raises_value_error_about_source_wi(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.NOT_FOUND, "not found")
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
            pytest.raises(ValueError, match="Source work item 'MCPT-1' not found"),
        ):
            await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )
        delete_endpoint.assert_not_called()

    async def test_preread_401_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(return_value=_error(HTTPStatus.UNAUTHORIZED, "auth"))
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
            pytest.raises(PermissionError),
        ):
            await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )
        delete_endpoint.assert_not_called()

    async def test_preread_unreachable_blocks_before_delete(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        guard_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "server error")
        )
        delete_endpoint = AsyncMock(return_value=_no_content())

        with (
            patch(_LINK_GUARD_ENDPOINT, new=guard_endpoint),
            patch(_DELETE_ENDPOINT, new=delete_endpoint),
            pytest.raises(RuntimeError, match="Refusing the delete"),
        ):
            await delete_work_item_links(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                links=[WorkItemLinkRef(role="parent", target_work_item_id="MCPT-2")],
                dry_run=False,
            )
        delete_endpoint.assert_not_called()


class TestDeleteWorkItemLinksFieldValidation:
    """``min_length=1`` constraints on required parameters."""

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(delete_work_item_links)
        sig = inspect.signature(delete_work_item_links)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_project_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("project_id").validate_python("")

    def test_work_item_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("work_item_id").validate_python("")

    def test_links_rejects_empty_list(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("links").validate_python([])

    def test_over_cap_links_rejected(self) -> None:
        too_many = [
            {"role": "parent", "target_work_item_id": "MCPT-2"} for _ in range(51)
        ]
        with pytest.raises(ValidationError):
            self._adapter_for("links").validate_python(too_many)

    def test_cap_boundary_accepted(self) -> None:
        exactly_50 = [
            {"role": "parent", "target_work_item_id": "MCPT-2"} for _ in range(50)
        ]
        result = cast(
            list[object], self._adapter_for("links").validate_python(exactly_50)
        )
        assert len(result) == 50

    def test_ref_role_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            WorkItemLinkRef(role="", target_work_item_id="MCPT-2")

    def test_ref_target_work_item_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            WorkItemLinkRef(role="parent", target_work_item_id="")

    def test_required_string_fields_accept_non_empty(self) -> None:
        for name in ("project_id", "work_item_id"):
            assert self._adapter_for(name).validate_python("x") == "x"


class TestBuildUpdateLinkPayload:
    """Private ``_build_update_link_payload`` helper."""

    def test_composite_id_same_project(self) -> None:
        link_id, target_project, payload = _build_update_link_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            spec=WorkItemLinkUpdateSpec(
                role="parent", target_work_item_id="MCPT-2", suspect=False
            ),
        )

        assert link_id == "MyProj/MCPT-1/parent/MyProj/MCPT-2"
        assert target_project == "MyProj"
        data = cast(dict[str, object], payload["data"])
        assert data["type"] == "linkedworkitems"
        assert data["id"] == link_id

    def test_cross_project_composite_id(self) -> None:
        link_id, target_project, _payload = _build_update_link_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            spec=WorkItemLinkUpdateSpec(
                role="verifies",
                target_work_item_id="MCPT-9",
                target_project_id="OtherProj",
                suspect=True,
            ),
        )

        assert link_id == "MyProj/MCPT-1/verifies/OtherProj/MCPT-9"
        assert target_project == "OtherProj"

    def test_suspect_only_omits_revision(self) -> None:
        _link_id, _target_project, payload = _build_update_link_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            spec=WorkItemLinkUpdateSpec(
                role="parent", target_work_item_id="MCPT-2", suspect=True
            ),
        )
        attributes = cast(
            dict[str, object], cast(dict[str, object], payload["data"])["attributes"]
        )
        assert attributes == {"suspect": True}

    def test_revision_only_omits_suspect(self) -> None:
        _link_id, _target_project, payload = _build_update_link_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            spec=WorkItemLinkUpdateSpec(
                role="parent", target_work_item_id="MCPT-2", revision="1234"
            ),
        )
        attributes = cast(
            dict[str, object], cast(dict[str, object], payload["data"])["attributes"]
        )
        assert attributes == {"revision": "1234"}

    def test_both_attributes_present(self) -> None:
        _link_id, _target_project, payload = _build_update_link_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            spec=WorkItemLinkUpdateSpec(
                role="parent",
                target_work_item_id="MCPT-2",
                suspect=False,
                revision="HEAD",
            ),
        )
        attributes = cast(
            dict[str, object], cast(dict[str, object], payload["data"])["attributes"]
        )
        assert attributes == {"revision": "HEAD", "suspect": False}

    def test_suspect_false_is_emitted(self) -> None:
        _link_id, _target_project, payload = _build_update_link_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            spec=WorkItemLinkUpdateSpec(
                role="parent", target_work_item_id="MCPT-2", suspect=False
            ),
        )
        attributes = cast(
            dict[str, object], cast(dict[str, object], payload["data"])["attributes"]
        )
        assert attributes == {"suspect": False}


class TestUpdateWorkItemLinkDryRun:
    """``update_work_item_link`` with ``dry_run=True``."""

    async def test_dry_run_returns_preview_without_calling_patch(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(return_value=_no_content())

        with patch(_PATCH_ENDPOINT, new=patch_endpoint):
            result = await update_work_item_link(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                role="parent",
                target_work_item_id="MCPT-2",
                target_project_id=None,
                suspect=True,
                revision=None,
                dry_run=True,
            )

        patch_endpoint.assert_not_called()
        assert isinstance(result, WorkItemLinkUpdateResult)
        assert result.dry_run is True
        assert result.updated is False
        assert result.link_id == "MyProj/MCPT-1/parent/MyProj/MCPT-2"
        assert result.payload_preview is not None
        data = cast(dict[str, object], result.payload_preview["data"])
        assert data["id"] == "MyProj/MCPT-1/parent/MyProj/MCPT-2"


class TestUpdateWorkItemLinkHappyPath:
    """Successful ``update_work_item_link`` call."""

    async def test_returns_updated_true_and_link_id(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(return_value=_no_content())

        with patch(_PATCH_ENDPOINT, new=patch_endpoint):
            result = await update_work_item_link(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                role="parent",
                target_work_item_id="MCPT-2",
                target_project_id=None,
                suspect=False,
                revision=None,
                dry_run=False,
            )

        assert isinstance(result, WorkItemLinkUpdateResult)
        assert result.updated is True
        assert result.dry_run is False
        assert result.link_id == "MyProj/MCPT-1/parent/MyProj/MCPT-2"
        assert result.payload_preview is None

    async def test_patch_called_with_correct_path_and_body(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(return_value=_no_content())

        with patch(_PATCH_ENDPOINT, new=patch_endpoint):
            await update_work_item_link(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                role="verifies",
                target_work_item_id="MCPT-3",
                target_project_id="OtherProj",
                suspect=None,
                revision="42",
                dry_run=False,
            )

        assert patch_endpoint.call_args.args == (
            "MyProj",
            "MCPT-1",
            "verifies",
            "OtherProj",
            "MCPT-3",
        )
        expected = _build_update_link_payload(
            source_project_id="MyProj",
            source_work_item_id="MCPT-1",
            spec=WorkItemLinkUpdateSpec(
                role="verifies",
                target_work_item_id="MCPT-3",
                target_project_id="OtherProj",
                revision="42",
            ),
        )[2]
        body = patch_endpoint.call_args.kwargs["body"].to_dict()
        assert body == LinkedworkitemsSinglePatchRequest.from_dict(expected).to_dict()
        assert body["data"]["id"] == "MyProj/MCPT-1/verifies/OtherProj/MCPT-3"
        assert body["data"]["attributes"] == {"revision": "42"}


class TestUpdateWorkItemLinkErrors:
    """Domain exceptions raised, not returned in result."""

    async def test_not_found_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.NOT_FOUND, "no such link")
        )

        with (
            patch(_PATCH_ENDPOINT, new=patch_endpoint),
            pytest.raises(ValueError, match="list_work_item_links"),
        ):
            await update_work_item_link(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                role="nonexistent_role",
                target_work_item_id="MCPT-2",
                target_project_id=None,
                suspect=True,
                revision=None,
                dry_run=False,
            )

    async def test_polarion_error_raises_runtime_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(
            return_value=_error(HTTPStatus.BAD_REQUEST, "bad revision")
        )

        with (
            patch(_PATCH_ENDPOINT, new=patch_endpoint),
            pytest.raises(
                RuntimeError, match=r"Failed to update work item link.*bad revision"
            ),
        ):
            await update_work_item_link(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                role="parent",
                target_work_item_id="MCPT-2",
                target_project_id=None,
                suspect=None,
                revision="not-a-revision",
                dry_run=False,
            )


class TestUpdateWorkItemLinkAuthError:
    """Auth errors raise PermissionError."""

    async def test_auth_error_raises_permission_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(return_value=_error(HTTPStatus.UNAUTHORIZED, "auth"))

        with (
            patch(_PATCH_ENDPOINT, new=patch_endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await update_work_item_link(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                role="parent",
                target_work_item_id="MCPT-2",
                target_project_id=None,
                suspect=True,
                revision=None,
                dry_run=False,
            )


class TestUpdateWorkItemLinkFieldValidation:
    """``min_length=1`` constraints + at-least-one-attribute check."""

    @staticmethod
    def _adapter_for(param_name: str) -> TypeAdapter[object]:
        hints = get_type_hints(update_work_item_link)
        sig = inspect.signature(update_work_item_link)
        field_info = sig.parameters[param_name].default
        return TypeAdapter(Annotated[hints[param_name], field_info])

    def test_project_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("project_id").validate_python("")

    def test_work_item_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("work_item_id").validate_python("")

    def test_role_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("role").validate_python("")

    def test_target_work_item_id_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            self._adapter_for("target_work_item_id").validate_python("")

    async def test_both_attributes_none_raises_value_error(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(return_value=_no_content())
        with (
            patch(_PATCH_ENDPOINT, new=patch_endpoint),
            pytest.raises(ValueError, match="at least one"),
        ):
            await update_work_item_link(
                mock_ctx,
                project_id="MyProj",
                work_item_id="MCPT-1",
                role="parent",
                target_work_item_id="MCPT-2",
                target_project_id=None,
                suspect=None,
                revision=None,
            )
        patch_endpoint.assert_not_called()

    async def test_suspect_only_accepted(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(return_value=_no_content())
        with patch(_PATCH_ENDPOINT, new=patch_endpoint):
            result = await update_work_item_link(
                mock_ctx,
                project_id="P",
                work_item_id="P-1",
                role="r",
                target_work_item_id="P-2",
                target_project_id=None,
                suspect=True,
                revision=None,
                dry_run=False,
            )
        assert result.updated is True

    async def test_revision_only_accepted(
        self, mock_ctx: MagicMock, mock_client: AsyncMock
    ) -> None:
        patch_endpoint = AsyncMock(return_value=_no_content())
        with patch(_PATCH_ENDPOINT, new=patch_endpoint):
            result = await update_work_item_link(
                mock_ctx,
                project_id="P",
                work_item_id="P-1",
                role="r",
                target_work_item_id="P-2",
                target_project_id=None,
                suspect=None,
                revision="HEAD",
                dry_run=False,
            )
        assert result.updated is True
