"""Pure-logic unit tests for the database module (no live database)."""
import pytest

from doc_indexer import database
from doc_indexer.constants import EMBEDDING_MODEL


def stats(count, models, min_index, max_index, distinct_count):
    return database.StrategyStats(
        count=count,
        models=frozenset(models),
        min_index=min_index,
        max_index=max_index,
        distinct_count=distinct_count,
    )


def test_complete_and_compatible_true():
    summary = {
        "fixed": stats(3, {EMBEDDING_MODEL}, 0, 2, 3),
        "sentence": stats(2, {EMBEDDING_MODEL}, 0, 1, 2),
        "paragraph": stats(1, {EMBEDDING_MODEL}, 0, 0, 1),
    }
    assert database.is_complete_and_compatible(summary, ["fixed", "sentence", "paragraph"])


def test_missing_strategy_is_incomplete():
    summary = {"fixed": stats(3, {EMBEDDING_MODEL}, 0, 2, 3)}
    assert not database.is_complete_and_compatible(summary, ["fixed", "sentence"])


def test_non_contiguous_indexes_incomplete():
    summary = {"fixed": stats(3, {EMBEDDING_MODEL}, 0, 5, 3)}  # gap: max 5 but count 3
    assert not database.is_complete_and_compatible(summary, ["fixed"])


def test_wrong_model_is_incompatible():
    summary = {"fixed": stats(3, {"some-other-model"}, 0, 2, 3)}
    assert not database.is_complete_and_compatible(summary, ["fixed"])


def test_mixed_models_incompatible():
    summary = {"fixed": stats(3, {EMBEDDING_MODEL, "old-model"}, 0, 2, 3)}
    assert not database.is_complete_and_compatible(summary, ["fixed"])


def test_describe_incompatibility_reports_model():
    summary = {"fixed": stats(3, {"old-model"}, 0, 2, 3)}
    msg = database.describe_incompatibility(summary, ["fixed"])
    assert msg is not None
    assert "old-model" in msg or "model" in msg.lower()


def test_describe_incompatibility_none_when_ok():
    summary = {"fixed": stats(1, {EMBEDDING_MODEL}, 0, 0, 1)}
    assert database.describe_incompatibility(summary, ["fixed"]) is None


def test_similarity_from_distance():
    assert database.similarity_from_distance(0.0) == 1.0
    assert database.similarity_from_distance(0.25) == 0.75


def test_insert_sql_is_parameterized():
    # Exactly 12 bound columns, all via %s placeholders (no interpolation).
    assert database.INSERT_SQL.count("%s") == 12
    assert "format(" not in database.INSERT_SQL.lower()


def test_search_sql_uses_named_placeholders():
    sql = database.SEARCH_SQL
    for token in ("%(qv)s", "%(model)s", "%(k)s", "%(max_distance)s"):
        assert token in sql
    # Cosine distance operator is used.
    assert "<=>" in sql
