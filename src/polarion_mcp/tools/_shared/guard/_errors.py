# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Fail-closed write blocks: guard that cannot validate raise instead of
letting write through (unknown ids/keys persist as silent ghosts).
"""

from __future__ import annotations

import logging

from polarion_mcp.core.exceptions import PolarionError

logger = logging.getLogger("polarion_mcp.tools._shared.guard._errors")


def unreachable_write_block(
    what: str, project_id: str, exc: PolarionError
) -> RuntimeError:
    logger.warning(
        "guard blocking write: could not validate %s for project=%s (%s)",
        what,
        project_id,
        exc.message,
    )
    return RuntimeError(
        f"Cannot validate {what} for project '{project_id}': validation request "
        f"failed ({exc.message}). Refusing the write -- unknown ids/keys persist "
        f"as silent ghosts (invisible to UI/Lucene, never error). Retry once "
        f"Polarion is reachable."
    )


def unauthorized_write_block(what: str, project_id: str) -> PermissionError:
    """Mirror tool layer ``PolarionAuthError -> PermissionError``
    (fixable token scope, not backend to retry).
    """
    logger.warning(
        "guard blocking write: not authorized to validate %s for project=%s",
        what,
        project_id,
    )
    return PermissionError(
        f"Cannot validate {what} for project '{project_id}': POLARION_PAT lacks "
        f"permission for the validation request. Refusing the write -- check the "
        f"token's permissions."
    )
