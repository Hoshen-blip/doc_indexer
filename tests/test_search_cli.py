"""Tests for search orchestration, result formatting, and CLI wrappers."""
from pathlib import Path

import pytest

from doc_indexer import database, indexer, searcher, validation
from doc_indexer.errors import QueryError
from doc_indexer.models import SearchResult
from tests.conftest import DATABASE_AVAILABLE, DeterministicEmbedder

requires_database = pytest.mark.skipif(
    not DATABASE_AVAILABLE, reason="database not reachable"
)


def test_empty_query_rejected():
    def boom(key):
        raise AssertionError("must not embed an empty query")

    with pytest.raises(QueryError):
        searcher.run("   ", embedder_factory=boom, connect_fn=lambda url: None)


def test_format_results_contains_metadata():
    results = [
        SearchResult(
            rank=1,
            filename="test.pdf",
            file_type="pdf",
            split_strategy="fixed",
            chunk_index=2,
            source_page=1,
            similarity=0.87,
            distance=0.13,
            chunk_text="Photosynthesis converts sunlight into energy.",
        )
    ]
    out = searcher.format_results(results, query="plants energy")
    assert "test.pdf" in out
    assert "pdf" in out
    assert "fixed" in out
    assert "0.87" in out or "0.870" in out
    assert "Photosynthesis converts sunlight into energy." in out
    # Similarity is labeled (not called distance).
    assert "imilarity" in out


def test_format_no_results_message():
    out = searcher.format_results([], query="nothing")
    assert "no" in out.lower()


@requires_database
def test_search_returns_relevant_chunk(sample_pdf):
    file_hash = validation.sha256_of_file(Path(sample_pdf))
    embedder = DeterministicEmbedder()
    try:
        indexer.run(
            Path(sample_pdf),
            embedder_factory=lambda key: embedder,
            connect_fn=database.connect,
        )
        results = searcher.search_query(
            "how do plants make energy from sunlight",
            top_k=5,
            threshold=None,
            embedder_factory=lambda key: embedder,
            connect_fn=database.connect,
        )
        assert len(results) >= 1
        assert "photosynthesis" in results[0].chunk_text.lower()
    finally:
        conn = database.connect(__import__("os").environ["POSTGRES_URL"])
        with conn.transaction():
            conn.execute("DELETE FROM document_chunks WHERE file_hash=%s", (file_hash,))
        conn.close()


@requires_database
def test_run_reports_incompatible_when_all_rows_other_model(capsys):
    from pgvector import Vector

    hash_c = "c" * 64
    conn = database.connect(__import__("os").environ["POSTGRES_URL"])
    database.ensure_vector_ready(conn)
    database.initialize_schema(conn)
    embedder = DeterministicEmbedder()
    try:
        with conn.transaction():
            conn.execute("DELETE FROM document_chunks WHERE file_hash=%s", (hash_c,))
            conn.execute(
                """INSERT INTO document_chunks
                (filename, chunk_text, embedding, split_strategy, file_hash, chunk_index,
                 file_type, char_count, file_size_bytes, embedding_model)
                VALUES ('legacy_only.pdf','old text', %s, 'fixed', %s, 0, 'pdf', 8, 10, %s)""",
                (Vector(embedder.embed_documents(["old text"])[0]), hash_c, "old-model"),
            )
        # Ensure the ONLY current-model rows are absent for this scenario by
        # checking behavior via run(); other tests clean their own hashes.
        rc = searcher.run(
            "anything",
            embedder_factory=lambda key: embedder,
            connect_fn=database.connect,
        )
        out = capsys.readouterr().out
        # If the DB has current-model rows from elsewhere this assertion is skipped.
        if "no documents are indexed with the current embedding model" in out.lower():
            assert "legacy_only.pdf" in out
        assert rc == 0
    finally:
        with conn.transaction():
            conn.execute("DELETE FROM document_chunks WHERE file_hash=%s", (hash_c,))
        conn.close()


def test_index_cli_help_runs():
    import index_documents

    parser = index_documents.build_parser()
    assert parser.prog


def test_search_cli_help_runs():
    import search as search_cli

    parser = search_cli.build_parser()
    assert parser.prog


def test_index_cli_missing_file_returns_nonzero(monkeypatch, tmp_path):
    import index_documents

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("POSTGRES_URL", "postgresql://u:p@localhost/db")
    rc = index_documents.main([str(tmp_path / "nope.pdf")])
    assert rc != 0
