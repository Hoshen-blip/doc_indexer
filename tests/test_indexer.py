"""Tests for the indexing orchestration."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from doc_indexer import database, indexer, validation
from doc_indexer.constants import VALID_STRATEGIES
from doc_indexer.errors import FileSizeError
from tests.conftest import DATABASE_AVAILABLE, DeterministicEmbedder

requires_database = pytest.mark.skipif(
    not DATABASE_AVAILABLE, reason="database not reachable"
)


def test_oversized_file_short_circuits_before_db_and_gemini(sample_pdf, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("POSTGRES_URL", "postgresql://u:p@localhost/db")
    connect_spy = MagicMock()
    embedder_spy = MagicMock()

    with pytest.raises(FileSizeError):
        indexer.run(
            Path(sample_pdf),
            reindex=False,
            max_file_size_mb=0.00001,  # ~10 bytes limit; the pdf is larger
            strategies=None,
            embedder_factory=embedder_spy,
            connect_fn=connect_spy,
        )
    connect_spy.assert_not_called()
    embedder_spy.assert_not_called()


def test_oversized_file_does_not_extract(sample_pdf, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("POSTGRES_URL", "postgresql://u:p@localhost/db")
    extract_spy = MagicMock()
    monkeypatch.setattr("doc_indexer.indexer.extract_document", extract_spy)

    with pytest.raises(FileSizeError):
        indexer.run(
            Path(sample_pdf),
            max_file_size_mb=0.00001,
            embedder_factory=MagicMock(),
            connect_fn=MagicMock(),
        )
    extract_spy.assert_not_called()


@requires_database
def test_fresh_index_then_skip_then_reindex(sample_pdf):
    file_hash = validation.sha256_of_file(Path(sample_pdf))
    conn = database.connect(__import__("os").environ["POSTGRES_URL"])
    with conn.transaction():
        conn.execute("DELETE FROM document_chunks WHERE file_hash=%s", (file_hash,))
    conn.close()

    embedder = DeterministicEmbedder()

    try:
        rc = indexer.run(
            Path(sample_pdf),
            embedder_factory=lambda key: embedder,
            connect_fn=database.connect,
        )
        assert rc == 0

        # All three strategies present.
        conn = database.connect(__import__("os").environ["POSTGRES_URL"])
        strategies = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT split_strategy FROM document_chunks WHERE file_hash=%s",
                (file_hash,),
            ).fetchall()
        }
        assert strategies == set(VALID_STRATEGIES)
        # embedding_model recorded correctly.
        models = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT embedding_model FROM document_chunks WHERE file_hash=%s",
                (file_hash,),
            ).fetchall()
        }
        assert models == {"gemini-embedding-001"}
        # source_page populated for pdf.
        pages = conn.execute(
            "SELECT count(*) FROM document_chunks WHERE file_hash=%s AND source_page IS NULL",
            (file_hash,),
        ).fetchone()[0]
        assert pages == 0
        conn.close()

        # Second run without --reindex must skip (no embedding call).
        def boom(key):
            raise AssertionError("embedder must not be constructed when already indexed")

        rc2 = indexer.run(
            Path(sample_pdf), embedder_factory=boom, connect_fn=database.connect
        )
        assert rc2 == 0

        # Reindex replaces atomically.
        rc3 = indexer.run(
            Path(sample_pdf),
            reindex=True,
            embedder_factory=lambda key: embedder,
            connect_fn=database.connect,
        )
        assert rc3 == 0
    finally:
        conn = database.connect(__import__("os").environ["POSTGRES_URL"])
        with conn.transaction():
            conn.execute("DELETE FROM document_chunks WHERE file_hash=%s", (file_hash,))
        conn.close()


@requires_database
def test_docx_source_page_is_null(sample_docx):
    file_hash = validation.sha256_of_file(Path(sample_docx))
    embedder = DeterministicEmbedder()
    try:
        rc = indexer.run(
            Path(sample_docx),
            embedder_factory=lambda key: embedder,
            connect_fn=database.connect,
        )
        assert rc == 0
        conn = database.connect(__import__("os").environ["POSTGRES_URL"])
        non_null = conn.execute(
            "SELECT count(*) FROM document_chunks WHERE file_hash=%s AND source_page IS NOT NULL",
            (file_hash,),
        ).fetchone()[0]
        assert non_null == 0
        conn.close()
    finally:
        conn = database.connect(__import__("os").environ["POSTGRES_URL"])
        with conn.transaction():
            conn.execute("DELETE FROM document_chunks WHERE file_hash=%s", (file_hash,))
        conn.close()
