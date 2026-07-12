"""PostgreSQL/pgvector persistence: schema init, compatibility checks,
idempotency inspection, atomic (re)indexing, and cosine similarity search.

All data/user values are bound as SQL parameters. Object identifiers come only
from internal constants (never user input). Secret values are never included in
error messages.
"""
from __future__ import annotations

from dataclasses import dataclass

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from .constants import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    FILE_HASH_INDEX_NAME,
    HNSW_INDEX_NAME,
    TABLE_NAME,
    UNIQUE_CONSTRAINT_NAME,
    VALID_STRATEGIES,
)
from .errors import DatabaseError, IndexIntegrityError, SchemaIncompatibleError
from .models import Chunk, SearchResult

# --- DDL ----------------------------------------------------------------------

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    id BIGSERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding VECTOR({EMBEDDING_DIM}) NOT NULL,
    split_strategy TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    file_hash CHAR(64) NOT NULL,
    chunk_index INTEGER NOT NULL,
    file_type TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    source_page INTEGER NULL,
    file_size_bytes BIGINT NOT NULL,
    embedding_model TEXT NOT NULL,
    source_page_end INTEGER NULL,
    CONSTRAINT {UNIQUE_CONSTRAINT_NAME}
        UNIQUE (file_hash, split_strategy, chunk_index),
    CONSTRAINT ck_document_chunks_split_strategy
        CHECK (split_strategy IN ('fixed', 'sentence', 'paragraph')),
    CONSTRAINT ck_document_chunks_file_type
        CHECK (file_type IN ('pdf', 'docx')),
    CONSTRAINT ck_document_chunks_chunk_index CHECK (chunk_index >= 0),
    CONSTRAINT ck_document_chunks_char_count CHECK (char_count > 0),
    CONSTRAINT ck_document_chunks_file_size CHECK (file_size_bytes > 0),
    CONSTRAINT ck_document_chunks_source_page
        CHECK (source_page IS NULL OR source_page > 0),
    CONSTRAINT ck_document_chunks_file_hash
        CHECK (file_hash ~ '^[0-9a-f]{{64}}$'),
    CONSTRAINT ck_document_chunks_chunk_text
        CHECK (length(btrim(chunk_text)) > 0),
    CONSTRAINT ck_document_chunks_embedding_model
        CHECK (length(btrim(embedding_model)) > 0)
)
"""

CREATE_HNSW_SQL = (
    f"CREATE INDEX IF NOT EXISTS {HNSW_INDEX_NAME} "
    f"ON {TABLE_NAME} USING hnsw (embedding vector_cosine_ops)"
)

CREATE_HASH_INDEX_SQL = (
    f"CREATE INDEX IF NOT EXISTS {FILE_HASH_INDEX_NAME} ON {TABLE_NAME} (file_hash)"
)

INSERT_SQL = f"""
INSERT INTO {TABLE_NAME}
    (filename, chunk_text, embedding, split_strategy, file_hash, chunk_index,
     file_type, char_count, source_page, file_size_bytes, embedding_model,
     source_page_end)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

SEARCH_SQL = f"""
SELECT filename, file_type, split_strategy, chunk_index, source_page, chunk_text,
       embedding <=> %(qv)s AS distance
FROM {TABLE_NAME}
WHERE embedding_model = %(model)s
  AND (%(max_distance)s::float8 IS NULL
       OR (embedding <=> %(qv)s) <= %(max_distance)s::float8)
ORDER BY embedding <=> %(qv)s
LIMIT %(k)s
"""

REQUIRED_COLUMNS = {
    "id", "filename", "chunk_text", "embedding", "split_strategy", "created_at",
    "file_hash", "chunk_index", "file_type", "char_count", "source_page",
    "file_size_bytes", "embedding_model",
}


# --- pure logic helpers -------------------------------------------------------

@dataclass(frozen=True)
class StrategyStats:
    count: int
    models: frozenset[str]
    min_index: int
    max_index: int
    distinct_count: int


def is_complete_and_compatible(summary: dict[str, StrategyStats], strategies) -> bool:
    """True only if every requested strategy is fully and compatibly stored."""
    for strategy in strategies:
        stats = summary.get(strategy)
        if stats is None or stats.count == 0:
            return False
        if stats.models != frozenset({EMBEDDING_MODEL}):
            return False
        contiguous = (
            stats.min_index == 0
            and stats.max_index == stats.count - 1
            and stats.distinct_count == stats.count
        )
        if not contiguous:
            return False
    return True


def describe_incompatibility(summary: dict[str, StrategyStats], strategies) -> str | None:
    """Return a human message explaining why an existing index is not usable,
    or None if it is complete and compatible."""
    if is_complete_and_compatible(summary, strategies):
        return None
    problems: list[str] = []
    for strategy in strategies:
        stats = summary.get(strategy)
        if stats is None or stats.count == 0:
            problems.append(f"strategy '{strategy}' has no stored chunks")
            continue
        other_models = stats.models - {EMBEDDING_MODEL}
        if other_models:
            problems.append(
                f"strategy '{strategy}' contains chunks from a different embedding "
                f"model ({', '.join(sorted(other_models))})"
            )
        elif stats.models != frozenset({EMBEDDING_MODEL}):
            problems.append(f"strategy '{strategy}' has missing embedding-model metadata")
        contiguous = (
            stats.min_index == 0
            and stats.max_index == stats.count - 1
            and stats.distinct_count == stats.count
        )
        if not contiguous:
            problems.append(
                f"strategy '{strategy}' has an incomplete/inconsistent chunk sequence"
            )
    return "; ".join(problems) if problems else "existing index is inconsistent"


def similarity_from_distance(distance: float) -> float:
    """Cosine similarity from pgvector cosine distance."""
    return 1.0 - distance


# --- connection / schema ------------------------------------------------------

def connect(url: str) -> psycopg.Connection:
    """Open a PostgreSQL connection. Never echoes the URL.

    Uses autocommit so that read queries don't hold an implicit transaction open;
    multi-statement atomic operations use explicit ``with conn.transaction()``
    blocks (which still issue BEGIN/COMMIT under autocommit).
    """
    try:
        return psycopg.connect(url, autocommit=True)
    except psycopg.OperationalError as exc:
        raise DatabaseError(
            "Could not connect to PostgreSQL. Verify POSTGRES_URL, that the server "
            "is running, and that the credentials are correct."
        ) from exc


def ensure_vector_ready(conn: psycopg.Connection) -> None:
    """Register the pgvector type, creating the extension if necessary."""
    try:
        register_vector(conn)
        return
    except psycopg.Error:
        conn.rollback()
    # The vector type is not available yet; try to create the extension.
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
    except psycopg.errors.InsufficientPrivilege as exc:
        conn.rollback()
        raise DatabaseError(
            "The pgvector extension is not installed and the current database user "
            "lacks privilege to run CREATE EXTENSION. Install pgvector (e.g. via the "
            "'vector' extension package) or connect as a user that can create it."
        ) from exc
    except psycopg.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Could not enable the pgvector extension: {exc}") from exc
    try:
        register_vector(conn)
    except psycopg.Error as exc:
        conn.rollback()
        raise DatabaseError(
            "pgvector is enabled but its type could not be registered."
        ) from exc


def initialize_schema(conn: psycopg.Connection) -> None:
    """Create the table (with inline named constraints) and indexes idempotently."""
    try:
        with conn.transaction():
            conn.execute(CREATE_TABLE_SQL)
            conn.execute(CREATE_HNSW_SQL)
            conn.execute(CREATE_HASH_INDEX_SQL)
    except psycopg.errors.InsufficientPrivilege as exc:
        raise DatabaseError(
            "Insufficient privilege to create the required table or indexes."
        ) from exc
    except psycopg.Error as exc:
        raise DatabaseError(f"Schema initialization failed: {exc}") from exc


def check_schema_compatible(conn: psycopg.Connection) -> None:
    """Validate an existing table against the required schema."""
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = %s",
        (TABLE_NAME,),
    ).fetchall()
    columns = {r[0] for r in rows}
    missing = REQUIRED_COLUMNS - columns
    if missing:
        raise SchemaIncompatibleError(
            f"Existing table '{TABLE_NAME}' is missing required column(s): "
            f"{', '.join(sorted(missing))}. Migrate or drop the table and re-index."
        )
    if "embedding_model" not in columns:
        raise SchemaIncompatibleError(
            f"Existing table '{TABLE_NAME}' lacks the 'embedding_model' column. "
            "Migrate or drop and re-index; data is not modified automatically."
        )
    embedding_type = conn.execute(
        """
        SELECT format_type(a.atttypid, a.atttypmod)
        FROM pg_attribute a JOIN pg_class c ON a.attrelid = c.oid
        WHERE c.relname = %s AND a.attname = 'embedding'
        """,
        (TABLE_NAME,),
    ).fetchone()
    if embedding_type is None or embedding_type[0] != f"vector({EMBEDDING_DIM})":
        found = embedding_type[0] if embedding_type else "missing"
        raise SchemaIncompatibleError(
            f"Column 'embedding' must be vector({EMBEDDING_DIM}); found {found}. "
            "Migrate or drop and re-index."
        )


def table_exists(conn: psycopg.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = %s", (TABLE_NAME,)
    ).fetchone()
    return row is not None


def vector_index_exists(conn: psycopg.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM pg_indexes WHERE tablename = %s AND indexname = %s",
        (TABLE_NAME, HNSW_INDEX_NAME),
    ).fetchone()
    return row is not None


# --- idempotency inspection ---------------------------------------------------

def existing_index_summary(conn: psycopg.Connection, file_hash: str) -> dict[str, StrategyStats]:
    """Summarize stored rows for a file_hash, grouped by split strategy."""
    rows = conn.execute(
        f"""
        SELECT split_strategy, count(*), COALESCE(min(chunk_index), 0),
               COALESCE(max(chunk_index), -1), count(DISTINCT chunk_index),
               array_agg(DISTINCT embedding_model)
        FROM {TABLE_NAME}
        WHERE file_hash = %s
        GROUP BY split_strategy
        """,
        (file_hash,),
    ).fetchall()
    summary: dict[str, StrategyStats] = {}
    for strategy, count, min_i, max_i, distinct_i, models in rows:
        summary[strategy] = StrategyStats(
            count=count,
            models=frozenset(m for m in models if m is not None),
            min_index=min_i,
            max_index=max_i,
            distinct_count=distinct_i,
        )
    return summary


def count_indexed_rows(conn: psycopg.Connection) -> int:
    return conn.execute(
        f"SELECT count(*) FROM {TABLE_NAME} WHERE embedding_model = %s",
        (EMBEDDING_MODEL,),
    ).fetchone()[0]


def incompatible_model_filenames(conn: psycopg.Connection) -> list[str]:
    """Distinct filenames whose rows use a different/unknown embedding model."""
    rows = conn.execute(
        f"""
        SELECT DISTINCT filename FROM {TABLE_NAME}
        WHERE embedding_model IS DISTINCT FROM %s
        ORDER BY filename
        """,
        (EMBEDDING_MODEL,),
    ).fetchall()
    return [r[0] for r in rows]


# --- write path ---------------------------------------------------------------

def _row_params(
    chunk: Chunk, embedding: list[float], *, filename: str, file_hash: str,
    file_type: str, file_size_bytes: int,
) -> tuple:
    return (
        filename,
        chunk.chunk_text,
        Vector(embedding),
        chunk.split_strategy,
        file_hash,
        chunk.chunk_index,
        file_type,
        chunk.char_count,
        chunk.source_page,
        file_size_bytes,
        EMBEDDING_MODEL,
        chunk.source_page_end,
    )


def replace_file_index(
    conn: psycopg.Connection,
    *,
    filename: str,
    file_hash: str,
    file_type: str,
    file_size_bytes: int,
    rows: list[tuple[Chunk, list[float]]],
    reindex: bool,
) -> int:
    """Insert all chunk rows for a file in a single atomic transaction.

    If rows already exist for the file_hash and ``reindex`` is False, raises
    IndexIntegrityError. If ``reindex`` is True, existing rows are deleted and
    replaced within the same transaction (atomic replace). Returns rows written.
    """
    params = [
        _row_params(
            chunk, embedding, filename=filename, file_hash=file_hash,
            file_type=file_type, file_size_bytes=file_size_bytes,
        )
        for chunk, embedding in rows
    ]
    try:
        with conn.transaction():
            existing = conn.execute(
                f"SELECT count(*) FROM {TABLE_NAME} WHERE file_hash = %s", (file_hash,)
            ).fetchone()[0]
            if existing > 0 and not reindex:
                raise IndexIntegrityError(
                    f"{existing} row(s) already exist for this file. Use --reindex to "
                    "replace them."
                )
            if reindex and existing > 0:
                conn.execute(
                    f"DELETE FROM {TABLE_NAME} WHERE file_hash = %s", (file_hash,)
                )
            with conn.cursor() as cur:
                cur.executemany(INSERT_SQL, params)
        return len(params)
    except IndexIntegrityError:
        raise
    except psycopg.Error as exc:
        raise DatabaseError(f"Database write failed: {exc}") from exc


# --- search -------------------------------------------------------------------

def search(
    conn: psycopg.Connection,
    query_vector: list[float],
    top_k: int,
    threshold: float | None,
) -> list[SearchResult]:
    """Cosine similarity search returning ranked raw chunks."""
    max_distance = None if threshold is None else (1.0 - threshold)
    try:
        rows = conn.execute(
            SEARCH_SQL,
            {
                "qv": Vector(query_vector),
                "model": EMBEDDING_MODEL,
                "k": top_k,
                "max_distance": max_distance,
            },
        ).fetchall()
    except psycopg.Error as exc:
        raise DatabaseError(f"Search query failed: {exc}") from exc

    results: list[SearchResult] = []
    for rank, (filename, file_type, strategy, chunk_index, source_page, chunk_text, distance) in enumerate(
        rows, start=1
    ):
        dist = float(distance)
        results.append(
            SearchResult(
                rank=rank,
                filename=filename,
                file_type=file_type,
                split_strategy=strategy,
                chunk_index=chunk_index,
                source_page=source_page,
                similarity=similarity_from_distance(dist),
                distance=dist,
                chunk_text=chunk_text,
            )
        )
    return results
