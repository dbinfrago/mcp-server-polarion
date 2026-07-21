# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Entry point — ``python -m polarion_mcp``."""

from __future__ import annotations

from polarion_mcp.server import mcp


def main() -> None:
    """Run Polarion MCP server over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
