# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""MCP tool definitions — domain-grouped tools for Polarion ALM.

Import of each module register its ``@mcp.tool``s as side effect.
"""

from __future__ import annotations

import polarion_mcp.tools.attachments
import polarion_mcp.tools.comments
import polarion_mcp.tools.documents
import polarion_mcp.tools.enum
import polarion_mcp.tools.links
import polarion_mcp.tools.moves
import polarion_mcp.tools.projects
import polarion_mcp.tools.recipes
import polarion_mcp.tools.test_records
import polarion_mcp.tools.test_runs
import polarion_mcp.tools.work_items  # noqa: F401

# Empty: tools register via import side effect, not name export.
__all__: list[str] = []
