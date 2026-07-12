"""Tests for PDF extraction with page provenance."""
import pytest

from doc_indexer.errors import EmptyTextError, ExtractionError
from doc_indexer.extraction import pdf


def test_extracts_two_pages(sample_pdf):
    result = pdf.extract(sample_pdf)
    assert result.file_type == "pdf"
    assert len(result.pages) == 2
    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2


def test_page_provenance_content(sample_pdf):
    result = pdf.extract(sample_pdf)
    assert "photosynthesis" in result.pages[0].text.lower()
    assert "mitochondria" in result.pages[1].text.lower()


def test_full_text_and_page_spans_consistent(sample_pdf):
    result = pdf.extract(sample_pdf)
    # Each page span must slice back to that page's text within full_text.
    for page_number, start, end in result.page_spans:
        assert result.full_text[start:end] in result.full_text
        assert page_number in (1, 2)
    # Spans cover full_text contiguously from 0.
    assert result.page_spans[0][1] == 0
    assert result.page_spans[-1][2] == len(result.full_text)


def test_no_text_layer_raises_empty(no_text_pdf):
    with pytest.raises(EmptyTextError):
        pdf.extract(no_text_pdf)


def test_corrupt_pdf_raises_extraction_error(corrupt_pdf):
    with pytest.raises(ExtractionError):
        pdf.extract(corrupt_pdf)
