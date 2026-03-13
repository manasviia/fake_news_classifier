"""Centralised logging setup for the project.

Every module does:
    from fake_news_classifier._logging import get_logger
    logger = get_logger(__name__)

This gives us rich-formatted console output in dev and plain text in CI.
"""

from __future__ import annotations

import logging
import os
import sys


def get_logger(name: str, level: int | None = None) -> logging.Logger:
    """Return a logger configured with a consistent format.

    The log level is resolved in priority order:
      1. The ``level`` argument (if provided)
      2. The ``FNC_LOG_LEVEL`` environment variable
      3. ``INFO`` as a safe default

    Args:
        name:  Usually ``__name__`` of the calling module.
        level: Optional explicit log level (e.g. ``logging.DEBUG``).

    Returns:
        A ``logging.Logger`` instance with a handler attached if none exist yet.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Already configured — return as-is to avoid duplicate handlers
        return logger

    resolved_level = level or _level_from_env()
    logger.setLevel(resolved_level)

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(resolved_level)
    handler.setFormatter(_build_formatter())
    logger.addHandler(handler)
    logger.propagate = False

    return logger


def _level_from_env() -> int:
    raw = os.environ.get("FNC_LOG_LEVEL", "INFO").upper()
    return getattr(logging, raw, logging.INFO)


def _build_formatter() -> logging.Formatter:
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    return logging.Formatter(fmt=fmt, datefmt=datefmt)
