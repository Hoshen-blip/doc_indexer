"""PDF text extraction with per-page provenance using pypdf.

No OCR is performed. A PDF with no extractable text layer raises
``EmptyTextError`` (it is never silently treated as empty or OCR'd).
"""
from __future__ import annotations

import struct
from pathlib import Path

import pypdf
from pypdf.errors import PyPdfError

from ..cleaning import normalize_whitespace
from ..errors import EmptyTextError, ExtractionError
from ..models import ExtractedText, PageText

_PAGE_SEPARATOR = "\n\n"


def extract(path: Path) -> ExtractedText:
    """Extract text from a PDF, preserving 1-based page provenance."""
    try:
        reader = pypdf.PdfReader(str(path))
        raw_pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except PyPdfError as exc:
        raise ExtractionError(f"Could not read PDF '{path.name}': {exc}") from exc
    except (OSError, ValueError, KeyError, IndexError, struct.error) as exc:
        # Malformed PDFs can surface as low-level parsing errors; report clearly
        # (cause preserved) rather than leaking a raw traceback.
        raise ExtractionError(
            f"Could not parse PDF '{path.name}': {type(exc).__name__}: {exc}"
        ) from exc

    cleaned = [(num, normalize_whitespace(text)) for num, text in raw_pages]
    non_empty = [(num, text) for num, text in cleaned if text]

    if not non_empty:
        raise EmptyTextError(
            f"No usable text layer was found in PDF '{path.name}'. "
            "This tool does not perform OCR."
        )

    texts = [text for _, text in non_empty]
    full_text = _PAGE_SEPARATOR.join(texts)

    # Build contiguous page spans covering [0, len(full_text)); the separator
    # between pages is attributed to the preceding page.
    spans: list[tuple[int | None, int, int]] = []
    starts: list[int] = []
    pos = 0
    for i, text in enumerate(texts):
        starts.append(pos)
        pos += len(text)
        if i < len(texts) - 1:
            pos += len(_PAGE_SEPARATOR)
    for i, (num, _text) in enumerate(non_empty):
        start = starts[i]
        end = starts[i + 1] if i + 1 < len(texts) else len(full_text)
        spans.append((num, start, end))

    pages = tuple(PageText(page_number=num, text=text) for num, text in non_empty)
    return ExtractedText(
        file_type="pdf",
        pages=pages,
        full_text=full_text,
        page_spans=tuple(spans),
    )
