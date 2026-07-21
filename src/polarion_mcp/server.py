# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""FastMCP server instance + lifespan management."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TypedDict

from fastmcp import FastMCP
from mcp.types import Icon

from polarion_mcp.core.client import PolarionClient
from polarion_mcp.core.config import PolarionConfig
from polarion_mcp.core.logging import setup_logging
from polarion_mcp.middleware import CompactValidationErrorMiddleware

logger = logging.getLogger("polarion_mcp.server")

ICON_URL = (
    "https://raw.githubusercontent.com/dbinfrago/mcp-server-polarion"
    "/main/.github/assets/icon.png"
)


class LifespanContext(TypedDict):
    """Typed context yielded by server lifespan."""

    polarion_client: PolarionClient


@asynccontextmanager
async def _lifespan(
    _server: FastMCP[LifespanContext],
) -> AsyncIterator[LifespanContext]:
    """Open one shared ``PolarionClient`` for all tools; close on shutdown."""
    setup_logging()
    config = PolarionConfig()  # type: ignore[call-arg]
    logger.info("Connecting to Polarion at %s", config.polarion_url)
    if not config.polarion_verify_ssl:
        logger.warning(
            "TLS certificate verification is DISABLED (POLARION_VERIFY_SSL=false). "
            "Connections to %s are vulnerable to MITM. Use only on trusted networks.",
            config.polarion_url,
        )

    async with PolarionClient(config) as client:
        logger.info("Polarion client ready")
        yield {"polarion_client": client}

    logger.info("Polarion client closed")


mcp = FastMCP(
    name="mcp-server-polarion",
    instructions=(
        "MCP server for Polarion ALM. "
        "Read and write documents and work items in Polarion."
    ),
    icons=[Icon(src=ICON_URL, mimeType="image/png", sizes=["512x512"])],
    lifespan=_lifespan,
)
mcp.add_middleware(CompactValidationErrorMiddleware())

# Register tool modules — bottom to avoid circular import.
import polarion_mcp.tools  # noqa: E402, F401
