"""Integration tests against a real PostgreSQL/pgvector database.

Skipped automatically when POSTGRES_URL is not set or the database is
unreachable. Uses test-only file_hash values and cleans them up so it can run
against the same database used for live verification without polluting it.
"""
import os

import pytest

from doc_indexer import database
from doc_indexer.constants import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    HNSW_INDEX_NAME,
    TABLE_NAME,
    UNIQUE_CONSTRAINT_NAME,
)
from doc_indexer.errors import IndexIntegrityError
from doc_indexer.models import Chunk
from tests.conftest import DATABASE_AVAILABLE, DeterministicEmbedder

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not DATABASE_AVAILABLE, reason="POSTGRES_URL not set or database not reachable"
    ),
]

HASH_A = "a" * 64
HASH_B = "b" * 64
TEST_HASHES = (HASH_A, HASH_B)


@pytest.fixture
def conn():
    url = os.environ["POSTGRES_URL"]
    connection = database.connect(url)
    database.ensure_vector_ready(connection)
    database.initialize_schema(connection)
    database.check_schema_compatible(connection)
    # Clean any leftover test rows before and after.
    _cleanup(connection)
    try:
        yield connection
    finally:
        _cleanup(connection)
        connection.close()


def _cleanup(connection):
    with connection.transaction():
        connection.execute(
            f"DELETE FROM {TABLE_NAME} WHERE file_hash = ANY(%s)", (list(TEST_HASHES),)
        )


def _vec(embedder, text):
    return embedder.embed_documents([text])[0]


def _rows_for(embedder, file_hash, strategy, texts, model=EMBEDDING_MODEL):
    rows = []
    for i, text in enumerate(texts):
        chunk = Chunk(
            split_strategy=strategy,
            chunk_index=i,
            chunk_text=text,
            char_count=len(text),
            source_page=(i + 1),
            source_page_end=(i + 1),
        )
        rows.append((chunk, _vec(embedder, text)))
    return rows


# ---- schema ------------------------------------------------------------------

def test_extension_and_table_exist(conn):
    ext = conn.execute("SELECT 1 FROM pg_extension WHERE extname='vector'").fetchone()
    assert ext is not None
    tbl = conn.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name=%s", (TABLE_NAME,)
    ).fetchone()
    assert tbl is not None


def test_required_columns_present(conn):
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name=%s",
        (TABLE_NAME,),
    ).fetchall()
    columns = {r[0] for r in rows}
    required = {
        "id", "filename", "chunk_text", "embedding", "split_strategy", "created_at",
        "file_hash", "chunk_index", "file_type", "char_count", "source_page",
        "file_size_bytes", "embedding_model",
    }
    assert required.issubset(columns)


def test_embedding_is_vector_768(conn):
    typ = conn.execute(
        """
        SELECT format_type(a.atttypid, a.atttypmod)
        FROM pg_attribute a JOIN pg_class c ON a.attrelid=c.oid
        WHERE c.relname=%s AND a.attname='embedding'
        """,
        (TABLE_NAME,),
    ).fetchone()[0]
    assert typ == f"vector({EMBEDDING_DIM})"


def test_unique_constraint_exact_columns(conn):
    cols = conn.execute(
        """
        SELECT a.attname
        FROM pg_constraint con
        JOIN pg_class c ON con.conrelid=c.oid
        JOIN unnest(con.conkey) WITH ORDINALITY k(attnum, ord) ON true
        JOIN pg_attribute a ON a.attrelid=c.oid AND a.attnum=k.attnum
        WHERE c.relname=%s AND con.conname=%s
        ORDER BY k.ord
        """,
        (TABLE_NAME, UNIQUE_CONSTRAINT_NAME),
    ).fetchall()
    assert [r[0] for r in cols] == ["file_hash", "split_strategy", "chunk_index"]


def test_hnsw_index_exists(conn):
    assert database.vector_index_exists(conn)
    idx = conn.execute(
        "SELECT 1 FROM pg_indexes WHERE tablename=%s AND indexname=%s",
        (TABLE_NAME, HNSW_INDEX_NAME),
    ).fetchone()
    assert idx is not None


def test_check_constraints_enforced(conn):
    # char_count must be > 0.
    with pytest.raises(Exception):
        with conn.transaction():
            conn.execute(
                f"""INSERT INTO {TABLE_NAME}
                (filename, chunk_text, embedding, split_strategy, file_hash,
                 chunk_index, file_type, char_count, file_size_bytes, embedding_model)
                VALUES ('f','t', %s, 'fixed', %s, 0, 'pdf', 0, 10, %s)""",
                ([0.0] * EMBEDDING_DIM, HASH_A, EMBEDDING_MODEL),
            )


# ---- insert / idempotency / reindex ------------------------------------------

def test_insert_and_commit(conn, deterministic_embedder):
    rows = _rows_for(deterministic_embedder, HASH_A, "fixed", ["one", "two", "three"])
    database.replace_file_index(
        conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=rows, reindex=False,
    )
    n = conn.execute(
        f"SELECT count(*) FROM {TABLE_NAME} WHERE file_hash=%s", (HASH_A,)
    ).fetchone()[0]
    assert n == 3


def test_duplicate_insert_without_reindex_raises(conn, deterministic_embedder):
    rows = _rows_for(deterministic_embedder, HASH_A, "fixed", ["one", "two"])
    database.replace_file_index(
        conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=rows, reindex=False,
    )
    with pytest.raises(IndexIntegrityError):
        database.replace_file_index(
            conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
            file_size_bytes=100, rows=rows, reindex=False,
        )


def test_reindex_replaces_atomically(conn, deterministic_embedder):
    rows1 = _rows_for(deterministic_embedder, HASH_A, "fixed", ["one", "two", "three"])
    database.replace_file_index(
        conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=rows1, reindex=False,
    )
    rows2 = _rows_for(deterministic_embedder, HASH_A, "fixed", ["alpha"])
    database.replace_file_index(
        conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=rows2, reindex=True,
    )
    stored = conn.execute(
        f"SELECT chunk_text FROM {TABLE_NAME} WHERE file_hash=%s ORDER BY chunk_index",
        (HASH_A,),
    ).fetchall()
    assert [r[0] for r in stored] == ["alpha"]


def test_failed_insert_rolls_back(conn, deterministic_embedder):
    # First a good insert.
    good = _rows_for(deterministic_embedder, HASH_A, "fixed", ["keep"])
    database.replace_file_index(
        conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=good, reindex=False,
    )
    # Now a reindex whose second row violates a CHECK (empty text) -> rollback.
    bad_chunk = Chunk("fixed", 1, "   ", 3, None, None)  # btrim empty -> CHECK fails
    ok_chunk = Chunk("fixed", 0, "valid", 5, None, None)
    bad_rows = [
        (ok_chunk, _vec(deterministic_embedder, "valid")),
        (bad_chunk, _vec(deterministic_embedder, "x")),
    ]
    with pytest.raises(Exception):
        database.replace_file_index(
            conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
            file_size_bytes=100, rows=bad_rows, reindex=True,
        )
    # Original row must still be intact (atomic rollback).
    stored = conn.execute(
        f"SELECT chunk_text FROM {TABLE_NAME} WHERE file_hash=%s", (HASH_A,)
    ).fetchall()
    assert [r[0] for r in stored] == ["keep"]


def test_existing_index_summary(conn, deterministic_embedder):
    rows = _rows_for(deterministic_embedder, HASH_A, "fixed", ["one", "two"])
    database.replace_file_index(
        conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=rows, reindex=False,
    )
    summary = database.existing_index_summary(conn, HASH_A)
    assert "fixed" in summary
    assert summary["fixed"].count == 2
    assert summary["fixed"].models == frozenset({EMBEDDING_MODEL})
    assert database.is_complete_and_compatible(summary, ["fixed"])


# ---- search ------------------------------------------------------------------

def test_search_excludes_other_model_rows(conn, deterministic_embedder):
    # One current-model row and one row from a different model.
    rows = _rows_for(deterministic_embedder, HASH_A, "fixed", ["photosynthesis energy"])
    database.replace_file_index(
        conn, filename="good.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=rows, reindex=False,
    )
    other_vec = deterministic_embedder.embed_documents(["photosynthesis energy"])[0]
    from pgvector import Vector

    with conn.transaction():
        conn.execute(
            f"""INSERT INTO {TABLE_NAME}
            (filename, chunk_text, embedding, split_strategy, file_hash, chunk_index,
             file_type, char_count, file_size_bytes, embedding_model)
            VALUES ('legacy.pdf','photosynthesis energy', %s, 'fixed', %s, 0, 'pdf', 20, 10, %s)""",
            (Vector(other_vec), HASH_B, "old-embedding-model"),
        )
    qvec = deterministic_embedder.embed_query("photosynthesis energy")
    results = database.search(conn, qvec, top_k=10, threshold=None)
    filenames = {r.filename for r in results}
    assert "good.pdf" in filenames
    assert "legacy.pdf" not in filenames  # different model excluded
    # And the incompatibility is detectable for reporting.
    assert "legacy.pdf" in database.incompatible_model_filenames(conn)


def test_cosine_search_orders_by_similarity(conn, deterministic_embedder):
    texts = [
        "photosynthesis converts sunlight into energy for plants",
        "mitochondria produce atp through cellular respiration",
        "the stock market fell sharply on tuesday",
    ]
    rows = _rows_for(deterministic_embedder, HASH_A, "fixed", texts)
    database.replace_file_index(
        conn, filename="f.pdf", file_hash=HASH_A, file_type="pdf",
        file_size_bytes=100, rows=rows, reindex=False,
    )
    qvec = deterministic_embedder.embed_query("how do plants make energy from sunlight")
    results = database.search(conn, qvec, top_k=3, threshold=None)
    assert len(results) >= 1
    # The photosynthesis chunk should rank first for this query.
    assert "photosynthesis" in results[0].chunk_text
    # Distances are non-decreasing (most similar first).
    distances = [r.distance for r in results]
    assert distances == sorted(distances)
    # Similarity is correctly labeled (1 - distance).
    for r in results:
        assert abs(r.similarity - (1 - r.distance)) < 1e-9
