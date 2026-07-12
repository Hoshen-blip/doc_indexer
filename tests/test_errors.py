"""Tests for the exception hierarchy and exit-code mapping."""
import pytest

from doc_indexer import errors


def test_base_error_default_exit_code():
    err = errors.DocIndexerError("boom")
    assert err.exit_code == 1
    assert str(err) == "boom"


@pytest.mark.parametrize(
    "cls",
    [
        errors.ConfigError,
        errors.ValidationError,
        errors.FileSizeError,
        errors.ExtractionError,
        errors.EmptyTextError,
        errors.ChunkingError,
        errors.EmbeddingError,
        errors.DatabaseError,
        errors.SchemaIncompatibleError,
        errors.IndexIntegrityError,
        errors.QueryError,
    ],
)
def test_subclasses_have_nonzero_exit_codes(cls):
    err = cls("message")
    assert isinstance(err, errors.DocIndexerError)
    assert isinstance(err.exit_code, int)
    assert err.exit_code != 0


def test_exit_codes_are_distinct():
    classes = [
        errors.ConfigError,
        errors.ValidationError,
        errors.FileSizeError,
        errors.ExtractionError,
        errors.EmptyTextError,
        errors.ChunkingError,
        errors.EmbeddingError,
        errors.DatabaseError,
        errors.SchemaIncompatibleError,
        errors.IndexIntegrityError,
        errors.QueryError,
    ]
    codes = [c("x").exit_code for c in classes]
    assert len(set(codes)) == len(codes)
