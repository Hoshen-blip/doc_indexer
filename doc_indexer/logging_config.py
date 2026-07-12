"""Logging configuration.

Logs go to stderr so that CLI stdout stays clean for results. Secret values are
never logged anywhere in the application; this module only sets levels/format.
"""
from __future__ import annotations

import logging

_CONFIGURED = False


def configure_logging(verbose: bool = False) -> None:
    global _CONFIGURED
    level = logging.DEBUG if verbose else logging.INFO
    if _CONFIGURED:
        logging.getLogger("doc_indexer").setLevel(level)
        return
    handler = logging.StreamHandler()  # stderr
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logger = logging.getLogger("doc_indexer")
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.propagate = False
    _CONFIGURED = True


def get_logger(name: str = "doc_indexer") -> logging.Logger:
    return logging.getLogger(name)
