# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""``setup_logging`` — stderr handler, propagation, idempotency."""

from __future__ import annotations

import logging
import sys

from polarion_mcp.core.logging import setup_logging


class TestSetupLogging:
    """Logging configuration behaviour."""

    def test_returns_named_logger(self) -> None:
        logger = setup_logging()
        assert logger.name == "polarion_mcp"

    def test_handler_writes_to_stderr(self) -> None:
        logger = setup_logging()
        handler = logger.handlers[0]
        assert isinstance(handler, logging.StreamHandler)
        assert handler.stream is sys.stderr

    def test_propagation_disabled(self) -> None:
        logger = setup_logging()
        assert logger.propagate is False

    def test_default_level_is_info(self) -> None:
        logger = setup_logging()
        assert logger.level == logging.INFO

    def test_custom_level(self) -> None:
        logger = setup_logging(level=logging.DEBUG)
        assert logger.level == logging.DEBUG
        # Reset to default for other tests.
        setup_logging(level=logging.INFO)

    def test_idempotent_no_duplicate_handlers(self) -> None:
        """``setup_logging`` twice must not add second handler."""
        logger = setup_logging()
        handler_count = len(logger.handlers)
        setup_logging()
        assert len(logger.handlers) == handler_count
