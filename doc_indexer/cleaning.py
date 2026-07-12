"""Conservative whitespace normalization.

The goal is to make chunking deterministic without altering the meaning of the
text: no paraphrasing, translation, or content removal. Only redundant
whitespace is collapsed and paragraph boundaries (blank lines) are preserved.
"""
from __future__ import annotations

import re

_HORIZONTAL_WS = re.compile(r"[ \t\f\v]+")
_TRAILING_WS = re.compile(r"[ \t\f\v]+(\n|$)")
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_whitespace(text: str) -> str:
    """Collapse redundant whitespace while preserving paragraph breaks."""
    # Normalize line endings first.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of horizontal whitespace to a single space.
    text = _HORIZONTAL_WS.sub(" ", text)
    # Remove spaces left before newlines / end of string.
    text = _TRAILING_WS.sub(r"\1", text)
    # Collapse 3+ consecutive newlines (blank lines) down to a single blank line.
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)
    # Trim leading/trailing whitespace for the whole document.
    return text.strip()


def is_empty(text: str) -> bool:
    """Return True if the text is empty or only whitespace."""
    return text.strip() == ""
