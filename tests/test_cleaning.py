"""Tests for conservative whitespace cleaning."""
from doc_indexer import cleaning


def test_collapses_horizontal_runs():
    assert cleaning.normalize_whitespace("a   b\t\tc") == "a b c"


def test_normalizes_crlf():
    assert cleaning.normalize_whitespace("a\r\nb") == "a\nb"


def test_strips_trailing_line_spaces():
    assert cleaning.normalize_whitespace("a   \nb  ") == "a\nb"


def test_preserves_single_paragraph_break():
    assert cleaning.normalize_whitespace("para1\n\npara2") == "para1\n\npara2"


def test_collapses_excess_blank_lines():
    assert cleaning.normalize_whitespace("a\n\n\n\n\nb") == "a\n\nb"


def test_strips_document_ends():
    assert cleaning.normalize_whitespace("\n\n  hello  \n\n") == "hello"


def test_idempotent():
    text = "a  b\n\n\n\nc   d\r\n"
    once = cleaning.normalize_whitespace(text)
    assert cleaning.normalize_whitespace(once) == once


def test_is_empty_true_for_whitespace():
    assert cleaning.is_empty("   \n\t  ")


def test_is_empty_false_for_content():
    assert not cleaning.is_empty("  x  ")


def test_does_not_alter_content_words():
    text = "Photosynthesis converts sunlight into energy."
    assert cleaning.normalize_whitespace(text) == text
