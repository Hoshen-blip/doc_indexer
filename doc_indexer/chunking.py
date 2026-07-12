"""Three deterministic chunking strategies over extracted document text.

All strategies operate on ``ExtractedText.full_text`` and yield character
offset ranges, which a common finalizer turns into ``Chunk`` objects with:
- text stripped of surrounding whitespace (never mid-content truncation),
- a hard character cap (``EMBED_MAX_CHARS``) enforced by deterministic
  subdivision so every chunk respects the embedding model's input limit,
- zero-based ``chunk_index`` assigned per strategy,
- ``char_count`` computed from the exact stored text,
- page provenance derived from character offsets against page spans.
"""
from __future__ import annotations

import re

from .constants import (
    EMBED_MAX_CHARS,
    FIXED_CHUNK_OVERLAP,
    FIXED_CHUNK_SIZE,
    PARAGRAPH_MAX_CHARS,
    SENTENCE_TARGET_CHARS,
    VALID_STRATEGIES,
)
from .errors import ChunkingError, ValidationError
from .models import Chunk, ExtractedText

Range = tuple[int, int]

_SENTENCE_RE = re.compile(r".+?(?:[.!?]+(?=\s|$)|$)", re.DOTALL)
_PARAGRAPH_RE = re.compile(r"(?:[^\n]+\n?)+")


# ---- strategy: fixed ----------------------------------------------------------

def _fixed_ranges(n: int) -> list[Range]:
    step = FIXED_CHUNK_SIZE - FIXED_CHUNK_OVERLAP
    if step <= 0:  # defensive: guarantees forward progress
        raise ChunkingError(
            "Invalid fixed-chunk configuration: overlap must be smaller than size."
        )
    ranges: list[Range] = []
    i = 0
    while True:
        end = min(i + FIXED_CHUNK_SIZE, n)
        ranges.append((i, end))
        if end >= n:
            break
        i += step
    return ranges


# ---- strategy: sentence -------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    """Deterministically split text into ordered sentences (terminators kept)."""
    return [m.group(0) for m in _SENTENCE_RE.finditer(text) if m.group(0).strip()]


def _sentence_spans(text: str) -> list[Range]:
    return [(m.start(), m.end()) for m in _SENTENCE_RE.finditer(text) if m.group(0).strip()]


def _sentence_ranges(text: str) -> list[Range]:
    spans = _sentence_spans(text)
    if not spans:
        return []
    groups: list[Range] = []
    g_start, g_end = spans[0]
    for s, e in spans[1:]:
        # Close the current group when adding this sentence would exceed the
        # target size (but every group keeps at least one sentence).
        if (e - g_start) > SENTENCE_TARGET_CHARS:
            groups.append((g_start, g_end))
            g_start, g_end = s, e
        else:
            g_end = e
    groups.append((g_start, g_end))
    return groups


# ---- strategy: paragraph ------------------------------------------------------

def _paragraph_ranges(text: str) -> list[Range]:
    ranges: list[Range] = []
    for m in _PARAGRAPH_RE.finditer(text):
        start, end = m.start(), m.end()
        if not text[start:end].strip():
            continue
        # Subdivide unusually large paragraphs deterministically.
        if end - start > PARAGRAPH_MAX_CHARS:
            i = start
            while i < end:
                ranges.append((i, min(i + PARAGRAPH_MAX_CHARS, end)))
                i += PARAGRAPH_MAX_CHARS
        else:
            ranges.append((start, end))
    return ranges


# ---- provenance ---------------------------------------------------------------

def _page_at(pos: int, page_spans: tuple[tuple[int | None, int, int], ...]) -> int | None:
    for num, start, end in page_spans:
        if start <= pos < end:
            return num
    return page_spans[-1][0] if page_spans else None


def _provenance(
    start: int, end: int, page_spans: tuple[tuple[int | None, int, int], ...]
) -> tuple[int | None, int | None]:
    source_page = _page_at(start, page_spans)
    source_page_end = _page_at(max(start, end - 1), page_spans)
    return source_page, source_page_end


# ---- finalization -------------------------------------------------------------

def _cap_ranges(start: int, end: int) -> list[Range]:
    if end - start <= EMBED_MAX_CHARS:
        return [(start, end)]
    out: list[Range] = []
    i = start
    while i < end:
        out.append((i, min(i + EMBED_MAX_CHARS, end)))
        i += EMBED_MAX_CHARS
    return out


def _finalize(strategy: str, ranges: list[Range], extracted: ExtractedText) -> list[Chunk]:
    full = extracted.full_text
    chunks: list[Chunk] = []
    index = 0
    for start, end in ranges:
        for cap_start, cap_end in _cap_ranges(start, end):
            text = full[cap_start:cap_end].strip()
            if not text:
                continue
            source_page, source_page_end = _provenance(cap_start, cap_end, extracted.page_spans)
            chunks.append(
                Chunk(
                    split_strategy=strategy,
                    chunk_index=index,
                    chunk_text=text,
                    char_count=len(text),
                    source_page=source_page,
                    source_page_end=source_page_end,
                )
            )
            index += 1
    if not chunks:
        raise ChunkingError(
            f"Strategy '{strategy}' produced no usable chunks from the document."
        )
    return chunks


# ---- public API ---------------------------------------------------------------

def chunk(extracted: ExtractedText, strategy: str) -> list[Chunk]:
    """Chunk the extracted text with a single strategy."""
    text = extracted.full_text
    if strategy == "fixed":
        ranges = _fixed_ranges(len(text))
    elif strategy == "sentence":
        ranges = _sentence_ranges(text)
    elif strategy == "paragraph":
        ranges = _paragraph_ranges(text)
    else:
        raise ValidationError(
            f"Unknown split strategy '{strategy}'. Valid: {', '.join(VALID_STRATEGIES)}"
        )
    return _finalize(strategy, ranges, extracted)


def chunk_all(extracted: ExtractedText) -> dict[str, list[Chunk]]:
    """Chunk with all three strategies; returns strategy -> chunks."""
    return {strategy: chunk(extracted, strategy) for strategy in VALID_STRATEGIES}
