"""Immutable data structures passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """Text of a single logical page.

    ``page_number`` is 1-based for PDF pages and ``None`` for DOCX (pagination
    is renderer-dependent and therefore not stored).
    """

    page_number: int | None
    text: str


@dataclass(frozen=True)
class ExtractedText:
    """Result of extracting a document.

    ``full_text`` is the cleaned concatenation of the pages; ``page_spans`` maps
    each page to its ``[start, end)`` character offsets within ``full_text`` so
    chunk provenance can be derived from character positions. DOCX has a single
    span with page_number ``None``.
    """

    file_type: str
    pages: tuple[PageText, ...]
    full_text: str
    page_spans: tuple[tuple[int | None, int, int], ...]  # (page_number, start, end)


@dataclass(frozen=True)
class Chunk:
    """A single stored chunk with provenance."""

    split_strategy: str
    chunk_index: int
    chunk_text: str
    char_count: int
    source_page: int | None
    source_page_end: int | None


@dataclass(frozen=True)
class SearchResult:
    """A single ranked search hit for display."""

    rank: int
    filename: str
    file_type: str
    split_strategy: str
    chunk_index: int
    source_page: int | None
    similarity: float
    distance: float
    chunk_text: str
