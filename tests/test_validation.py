"""Tests for path/type/size validation and hashing."""
import hashlib

import pytest

from doc_indexer import validation
from doc_indexer.errors import FileSizeError, ValidationError


def _write(path, data=b"hello"):
    path.write_bytes(data)
    return path


def test_resolve_file_type_pdf(tmp_path):
    p = _write(tmp_path / "doc.PDF")
    assert validation.resolve_file_type(p) == "pdf"


def test_resolve_file_type_docx(tmp_path):
    p = _write(tmp_path / "doc.docx")
    assert validation.resolve_file_type(p) == "docx"


def test_resolve_file_type_unsupported(tmp_path):
    p = _write(tmp_path / "doc.txt")
    with pytest.raises(ValidationError):
        validation.resolve_file_type(p)


def test_validate_input_path_missing(tmp_path):
    with pytest.raises(ValidationError) as exc:
        validation.validate_input_path(tmp_path / "nope.pdf")
    assert "not exist" in str(exc.value).lower() or "does not exist" in str(exc.value).lower()


def test_validate_input_path_directory(tmp_path):
    d = tmp_path / "adir.pdf"
    d.mkdir()
    with pytest.raises(ValidationError):
        validation.validate_input_path(d)


def test_validate_input_path_unsupported_ext(tmp_path):
    p = _write(tmp_path / "doc.txt")
    with pytest.raises(ValidationError):
        validation.validate_input_path(p)


def test_validate_input_path_ok(tmp_path):
    p = _write(tmp_path / "doc.pdf")
    # Should return the file type without raising.
    assert validation.validate_input_path(p) == "pdf"


def test_file_size_bytes(tmp_path):
    p = _write(tmp_path / "doc.pdf", b"x" * 123)
    assert validation.file_size_bytes(p) == 123


def test_size_within_limit_below(tmp_path):
    validation.check_size_within_limit(99, 100)  # no raise


def test_size_within_limit_equal(tmp_path):
    validation.check_size_within_limit(100, 100)  # equal allowed, no raise


def test_size_within_limit_over(tmp_path):
    with pytest.raises(FileSizeError) as exc:
        validation.check_size_within_limit(101, 100)
    msg = str(exc.value)
    assert "101" in msg and "100" in msg


def test_sha256_of_file(tmp_path):
    data = b"the quick brown fox"
    p = _write(tmp_path / "doc.pdf", data)
    digest = validation.sha256_of_file(p)
    assert digest == hashlib.sha256(data).hexdigest()
    assert len(digest) == 64
    assert digest == digest.lower()
