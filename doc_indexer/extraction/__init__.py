"""Text extraction dispatch for supported document types."""
from __future__ import annotations

from pathlib import Path

from ..errors import ValidationError
from ..models import ExtractedText
from . import docx as _docx
from . import pdf as _pdf


def extract(path: Path, file_type: str) -> ExtractedText:
    """Dispatch extraction based on the resolved file type."""
    if file_type == "pdf":
        return _pdf.extract(path)
    if file_type == "docx":
        return _docx.extract(path)
    raise ValidationError(f"Unsupported file type for extraction: {file_type}")
