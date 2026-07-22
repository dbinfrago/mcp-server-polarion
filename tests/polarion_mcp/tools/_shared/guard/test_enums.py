# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Enum option fetch: parse path, fail-closed on Polarion error (write
blocked, not skipped).
"""

from __future__ import annotations

from http import HTTPStatus
from unittest.mock import AsyncMock, patch

import pytest
from polarion_rest_api_client.open_api_client.models import (
    EnumerationsSingleGetResponse,
    EnumOptionsActionResponseBody,
)
from polarion_rest_api_client.open_api_client.types import Response

from polarion_mcp.tools._shared import cache as cache_mod
from polarion_mcp.tools._shared.guard import guard_work_item_enums
from polarion_mcp.tools._shared.guard.enums import (
    fetch_enum_option_ids,
    fetch_project_enum_option_ids,
)
from tests.polarion_mcp.tools._shared.guard._builders import (
    enum_response,
    project_enum_response,
)

_WORK_ITEM_OPTIONS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums."
    "get_available_enum_options_for_work_item_type.asyncio_detailed"
)
_DOCUMENT_OPTIONS_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums."
    "get_available_enum_options_for_document_type.asyncio_detailed"
)
_PROJECT_ENUM_ENDPOINT = (
    "polarion_mcp.tools._shared.guard.enums.get_project_enumeration.asyncio_detailed"
)


def _ok(
    model: EnumOptionsActionResponseBody | EnumerationsSingleGetResponse,
) -> Response[EnumOptionsActionResponseBody | EnumerationsSingleGetResponse]:
    return Response(status_code=HTTPStatus.OK, content=b"", headers={}, parsed=model)


def _error(
    status: HTTPStatus, detail: str
) -> Response[EnumOptionsActionResponseBody | EnumerationsSingleGetResponse]:
    return Response(
        status_code=status,
        content=f'{{"errors":[{{"detail":"{detail}"}}]}}'.encode(),
        headers={},
        parsed=None,
    )


def _enum_endpoint(ids: list[str]) -> AsyncMock:
    model = EnumOptionsActionResponseBody.from_dict(enum_response(ids))
    return AsyncMock(return_value=_ok(model))


def _project_enum_endpoint(enum_name: str, ids: list[str]) -> AsyncMock:
    model = EnumerationsSingleGetResponse.from_dict(
        project_enum_response(enum_name, ids)
    )
    return AsyncMock(return_value=_ok(model))


class TestFetchEnumOptionIds:
    """Direct ``getAvailableOptions`` parsing + caching."""

    async def test_first_call_hits_polarion_and_parses_ids(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = _enum_endpoint(["must_have", "should_have"])

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            ids = await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

        assert ids == frozenset({"must_have", "should_have"})
        endpoint.assert_awaited_once()
        args = endpoint.call_args.args
        kwargs = endpoint.call_args.kwargs
        assert args == ("P", "severity")
        assert kwargs["client"] is mock_client.api
        assert kwargs["type_"] == "task"
        assert kwargs["pagesize"] == 100
        assert kwargs["pagenumber"] == 1

    async def test_second_call_uses_cache(self, mock_client: AsyncMock) -> None:
        endpoint = _enum_endpoint(["a", "b"])

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

        assert endpoint.await_count == 1

    async def test_cache_expiry_re_fetches(
        self, mock_client: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        endpoint = _enum_endpoint(["a"])
        clock = [1000.0]
        monkeypatch.setattr(cache_mod, "_now", lambda: clock[0])

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )
            clock[0] += 61.0  # past the 60s TTL
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

        assert endpoint.await_count == 2

    async def test_polarion_error_blocks_write_and_logs(
        self,
        mock_client: AsyncMock,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # setup_logging set propagate=False — caplog miss package logs;
        # re-enable propagation locally for order independence.
        import logging  # noqa: PLC0415 -- fixture-local import is intentional

        monkeypatch.setattr(logging.getLogger("polarion_mcp"), "propagate", True)
        caplog.set_level("WARNING", logger="polarion_mcp.tools._shared.guard")
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "backend down")
        )

        with (
            patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

        assert any("blocking write" in r.message for r in caplog.records)

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

    async def test_not_found_defers_instead_of_blocking(
        self,
        mock_client: AsyncMock,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 404 = options endpoint unsupported — guard defer (empty set).
        import logging  # noqa: PLC0415 -- fixture-local import is intentional

        monkeypatch.setattr(logging.getLogger("polarion_mcp"), "propagate", True)
        caplog.set_level("WARNING", logger="polarion_mcp.tools._shared.guard")
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.NOT_FOUND, "no such endpoint")
        )

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            ids = await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

        assert ids == frozenset()
        assert any("404" in r.message for r in caplog.records)

    async def test_not_found_result_is_cached(self, mock_client: AsyncMock) -> None:
        # Deferred result cached; missing endpoint not re-probed within TTL.
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )
            await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

        assert endpoint.await_count == 1

    async def test_guard_defers_when_options_unsupported(
        self, mock_client: AsyncMock
    ) -> None:
        # 404 on options endpoint let enum write through, no raise.
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            await guard_work_item_enums(
                mock_client, "P", "task", severity="anything"
            )  # must not raise

    async def test_unknown_resource_field_returns_empty_set(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = _enum_endpoint([])

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            ids = await fetch_enum_option_ids(
                mock_client, "P", "workitems", "weirdField", "task"
            )

        assert ids == frozenset()

    async def test_document_resource_uses_document_endpoint(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = _enum_endpoint(["requirement"])

        with patch(_DOCUMENT_OPTIONS_ENDPOINT, new=endpoint):
            ids = await fetch_enum_option_ids(
                mock_client, "P", "documents", "status", "specification"
            )

        assert ids == frozenset({"requirement"})
        args = endpoint.call_args.args
        kwargs = endpoint.call_args.kwargs
        assert args == ("P", "status")
        assert kwargs["type_"] == "specification"
        assert kwargs["pagesize"] == 100
        assert kwargs["pagenumber"] == 1

    async def test_malformed_data_entries_are_skipped(
        self, mock_client: AsyncMock
    ) -> None:
        model = EnumOptionsActionResponseBody.from_dict(
            {
                "data": [{"id": "ok"}, {"name": "no-id"}, {"id": ""}],
                "meta": {},
            }
        )
        endpoint = AsyncMock(return_value=_ok(model))

        with patch(_WORK_ITEM_OPTIONS_ENDPOINT, new=endpoint):
            ids = await fetch_enum_option_ids(
                mock_client, "P", "workitems", "severity", "task"
            )

        assert ids == frozenset({"ok"})


class TestFetchProjectEnumOptionIds:
    """Single-enumeration GET parsing (dict ``data``) + caching + fail-closed."""

    async def test_first_call_hits_polarion_and_parses_dict_options(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = _project_enum_endpoint(
            "workitem-link-role", ["parent", "relates_to"]
        )

        with patch(_PROJECT_ENUM_ENDPOINT, new=endpoint):
            result = await fetch_project_enum_option_ids(
                mock_client, "P", "workitem-link-role"
            )

        assert result == frozenset({"parent", "relates_to"})
        endpoint.assert_awaited_once()
        args = endpoint.call_args.args
        kwargs = endpoint.call_args.kwargs
        assert args == ("P", "~", "workitem-link-role", "~")
        assert kwargs["client"] is mock_client.api
        assert kwargs["fields"].to_dict()["fields[enumerations]"] == "@all"

    async def test_second_call_uses_cache(self, mock_client: AsyncMock) -> None:
        endpoint = _project_enum_endpoint("hyperlink-role", ["ref_int", "ref_ext"])

        with patch(_PROJECT_ENUM_ENDPOINT, new=endpoint):
            await fetch_project_enum_option_ids(mock_client, "P", "hyperlink-role")
            await fetch_project_enum_option_ids(mock_client, "P", "hyperlink-role")

        assert endpoint.await_count == 1

    async def test_cache_expiry_re_fetches(
        self, mock_client: AsyncMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        endpoint = _project_enum_endpoint("hyperlink-role", ["a"])
        clock = [1000.0]
        monkeypatch.setattr(cache_mod, "_now", lambda: clock[0])

        with patch(_PROJECT_ENUM_ENDPOINT, new=endpoint):
            await fetch_project_enum_option_ids(mock_client, "P", "hyperlink-role")
            clock[0] += cache_mod._GUARD_TTL_SECONDS + 1
            await fetch_project_enum_option_ids(mock_client, "P", "hyperlink-role")

        assert endpoint.await_count == 2

    async def test_polarion_error_blocks_write(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(
            return_value=_error(HTTPStatus.INTERNAL_SERVER_ERROR, "backend down")
        )

        with (
            patch(_PROJECT_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(RuntimeError, match="Refusing the write"),
        ):
            await fetch_project_enum_option_ids(mock_client, "P", "workitem-link-role")

    async def test_auth_error_raises_permission_error(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.FORBIDDEN, "forbidden"))

        with (
            patch(_PROJECT_ENUM_ENDPOINT, new=endpoint),
            pytest.raises(PermissionError, match="POLARION_PAT"),
        ):
            await fetch_project_enum_option_ids(mock_client, "P", "workitem-link-role")

    async def test_not_found_defers_with_empty_set(
        self, mock_client: AsyncMock
    ) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with patch(_PROJECT_ENUM_ENDPOINT, new=endpoint):
            result = await fetch_project_enum_option_ids(
                mock_client, "P", "workitem-link-role"
            )

        assert result == frozenset()

    async def test_not_found_result_is_cached(self, mock_client: AsyncMock) -> None:
        endpoint = AsyncMock(return_value=_error(HTTPStatus.NOT_FOUND, "nope"))

        with patch(_PROJECT_ENUM_ENDPOINT, new=endpoint):
            await fetch_project_enum_option_ids(mock_client, "P", "workitem-link-role")
            await fetch_project_enum_option_ids(mock_client, "P", "workitem-link-role")

        assert endpoint.await_count == 1

    async def test_malformed_data_is_skipped(self, mock_client: AsyncMock) -> None:
        model = EnumerationsSingleGetResponse.from_dict(
            {
                "data": {
                    "attributes": {
                        "options": [
                            {"id": ""},
                            {"id": "ok"},
                            {"name": "x"},
                        ]
                    }
                }
            }
        )
        endpoint = AsyncMock(return_value=_ok(model))

        with patch(_PROJECT_ENUM_ENDPOINT, new=endpoint):
            result = await fetch_project_enum_option_ids(
                mock_client, "P", "workitem-link-role"
            )

        assert result == frozenset({"ok"})
