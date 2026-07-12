"""Tests for the three chunking strategies and provenance mapping."""
import pytest

from doc_indexer import chunking
from doc_indexer.constants import EMBED_MAX_CHARS, PARAGRAPH_MAX_CHARS
from doc_indexer.errors import ChunkingError
from doc_indexer.models import ExtractedText, PageText


def make_docx_extracted(text: str) -> ExtractedText:
    return ExtractedText(
        file_type="docx",
        pages=(PageText(None, text),),
        full_text=text,
        page_spans=((None, 0, len(text)),),
    )


def make_two_page_pdf_extracted(p1: str, p2: str) -> ExtractedText:
    sep = "\n\n"
    full = p1 + sep + p2
    spans = (
        (1, 0, len(p1) + len(sep)),
        (2, len(p1) + len(sep), len(full)),
    )
    return ExtractedText(
        file_type="pdf",
        pages=(PageText(1, p1), PageText(2, p2)),
        full_text=full,
        page_spans=spans,
    )


# ---- fixed --------------------------------------------------------------------

def test_fixed_overlap_content():
    text = "abcdefghij" * 180  # 1800 chars, no whitespace
    chunks = chunking.chunk(make_docx_extracted(text), "fixed")
    assert chunks[0].chunk_text == text[0:1000]
    assert chunks[1].chunk_text == text[800:1800]
    # 200-char overlap between consecutive chunks.
    assert chunks[0].chunk_text[800:] == chunks[1].chunk_text[:200]


def test_fixed_forward_progress_tiny_text():
    chunks = chunking.chunk(make_docx_extracted("hello"), "fixed")
    assert len(chunks) == 1
    assert chunks[0].chunk_text == "hello"
    assert chunks[0].chunk_index == 0


def test_fixed_indexes_zero_based_contiguous():
    text = "x" * 5000
    chunks = chunking.chunk(make_docx_extracted(text), "fixed")
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


# ---- sentence -----------------------------------------------------------------

def test_split_sentences_basic():
    sents = chunking.split_sentences("First one. Second two! Third three?")
    stripped = [s.strip() for s in sents]
    assert stripped == ["First one.", "Second two!", "Third three?"]


def test_sentence_grouping_preserves_order_and_groups():
    sentences = " ".join(f"This is sentence number {i}." for i in range(100))
    chunks = chunking.chunk(make_docx_extracted(sentences), "sentence")
    assert len(chunks) > 1  # grouped into multiple retrieval chunks
    # Order preserved: sentence 0 appears in the first chunk.
    assert "number 0." in chunks[0].chunk_text
    assert "number 99." in chunks[-1].chunk_text


def test_single_sentence_over_embed_limit_subdivided():
    # One "sentence" with no terminator, longer than the embedding cap.
    text = "y" * (EMBED_MAX_CHARS + 1500)
    chunks = chunking.chunk(make_docx_extracted(text), "sentence")
    assert all(c.char_count <= EMBED_MAX_CHARS for c in chunks)
    # No truncation: concatenating the chunks reconstructs the text.
    assert "".join(c.chunk_text for c in chunks) == text


# ---- paragraph ----------------------------------------------------------------

def test_paragraph_split_order():
    text = "Para one.\n\nPara two.\n\nPara three."
    chunks = chunking.chunk(make_docx_extracted(text), "paragraph")
    assert [c.chunk_text for c in chunks] == ["Para one.", "Para two.", "Para three."]


def test_paragraph_no_empty_chunks():
    text = "Alpha.\n\n\n\n\nBeta."
    chunks = chunking.chunk(make_docx_extracted(text), "paragraph")
    assert [c.chunk_text for c in chunks] == ["Alpha.", "Beta."]
    assert all(c.char_count > 0 for c in chunks)


def test_large_paragraph_subdivided_no_truncation():
    text = "z" * 5000  # single paragraph, no blank lines
    chunks = chunking.chunk(make_docx_extracted(text), "paragraph")
    assert all(c.char_count <= PARAGRAPH_MAX_CHARS for c in chunks)
    assert "".join(c.chunk_text for c in chunks) == text


# ---- common -------------------------------------------------------------------

def test_determinism():
    text = "Sentence one. Sentence two.\n\nA new paragraph here."
    a = chunking.chunk(make_docx_extracted(text), "sentence")
    b = chunking.chunk(make_docx_extracted(text), "sentence")
    assert [c.chunk_text for c in a] == [c.chunk_text for c in b]


def test_char_count_matches_stored_text():
    text = "Some words here. More words there.\n\nAnother block."
    for strategy in ("fixed", "sentence", "paragraph"):
        for c in chunking.chunk(make_docx_extracted(text), strategy):
            assert c.char_count == len(c.chunk_text)


def test_chunk_all_returns_three_strategies():
    text = "Photosynthesis. Mitochondria.\n\nEnergy flows."
    result = chunking.chunk_all(make_docx_extracted(text))
    assert set(result) == {"fixed", "sentence", "paragraph"}
    for chunks in result.values():
        assert len(chunks) >= 1


def test_docx_provenance_is_none():
    text = "Alpha content.\n\nBeta content."
    for strategy in ("fixed", "sentence", "paragraph"):
        for c in chunking.chunk(make_docx_extracted(text), strategy):
            assert c.source_page is None
            assert c.source_page_end is None


def test_pdf_provenance_single_page():
    ext = make_two_page_pdf_extracted("Alpha page one text.", "Beta page two text.")
    chunks = chunking.chunk(ext, "paragraph")
    assert chunks[0].source_page == 1
    assert chunks[1].source_page == 2


def test_pdf_provenance_multi_page_chunk():
    ext = make_two_page_pdf_extracted("Alpha page one.", "Beta page two.")
    # A fixed chunk over this short text spans both pages.
    chunks = chunking.chunk(ext, "fixed")
    assert chunks[0].source_page == 1
    assert chunks[0].source_page_end == 2


def test_empty_text_raises_chunking_error():
    empty = ExtractedText("docx", (), "", ((None, 0, 0),))
    with pytest.raises(ChunkingError):
        chunking.chunk(empty, "fixed")
