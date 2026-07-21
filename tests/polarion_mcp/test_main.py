# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""__main__ entry point tests."""

from __future__ import annotations

from unittest.mock import patch

from polarion_mcp.__main__ import main


class TestMain:
    """CLI entry point."""

    def test_main_calls_mcp_run_with_stdio(self) -> None:
        with patch("polarion_mcp.__main__.mcp") as mock_mcp:
            main()
            mock_mcp.run.assert_called_once_with(transport="stdio")

    def test_main_returns_none(self) -> None:
        with patch("polarion_mcp.__main__.mcp"):
            result = main()
            assert result is None
