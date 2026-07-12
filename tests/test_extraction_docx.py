"""Tests for DOCX extraction and container safety."""
import pytest

from doc_indexer.errors import EmptyTextError, ExtractionError
from doc_indexer.extraction import docx


def test_extracts_paragraphs_in_order(sample_docx):
    result = docx.extract(sample_docx)
    assert result.file_type == "docx"
    text = result.full_text.lower()
    # Known phrases present and in document order.
    assert "photosynthesis" in text
    assert "mitochondria" in text
    assert text.index("photosynthesis") < text.index("mitochondria")


def test_source_page_is_null_for_docx(sample_docx):
    result = docx.extract(sample_docx)
    assert all(p.page_number is None for p in result.pages)
    assert all(span[0] is None for span in result.page_spans)


def test_empty_paragraphs_ignored(sample_docx):
    result = docx.extract(sample_docx)
    # The trailing empty paragraph must not create a blank trailing block.
    assert result.full_text == result.full_text.strip()
    assert result.full_text != ""


def test_corrupt_docx_raises(corrupt_docx):
    with pytest.raises(ExtractionError):
        docx.extract(corrupt_docx)


def test_traversal_entry_rejected(traversal_docx):
    with pytest.raises(ExtractionError):
        docx.validate_container(traversal_docx)


def test_zipbomb_rejected(zipbomb_docx):
    with pytest.raises(ExtractionError):
        docx.validate_container(zipbomb_docx)


def test_valid_container_passes(sample_docx):
    # Should not raise for a well-formed docx.
    docx.validate_container(sample_docx)
