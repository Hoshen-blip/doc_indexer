"""Indexing orchestration.

Enforces the required ordering:
1. Validate configuration (secrets + size) before any extraction/API/DB work.
2. Validate the input path and reject oversized files (via filesystem metadata)
   before parsing, connecting, or calling Gemini.
3. Hash the file, connect, initialize + validate schema.
4. Decide idempotency BEFORE any Gemini call (skip / integrity error / proceed).
5. Extract -> clean -> chunk -> embed (validated) -> atomic insert/replace.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterable

from . import config, database, validation
from .chunking import chunk as chunk_strategy
from .constants import VALID_STRATEGIES
from .embeddings import Embedder, build_gemini_embedder
from .errors import IndexIntegrityError
from .extraction import extract as extract_document
from .logging_config import configure_logging, get_logger

logger = get_logger()

ConnectFn = Callable[[str], "database.psycopg.Connection"]
EmbedderFactory = Callable[[str], Embedder]


def _resolve_strategies(strategies: Iterable[str] | None) -> list[str]:
    if strategies is None:
        return list(VALID_STRATEGIES)
    return [s for s in VALID_STRATEGIES if s in set(strategies)]


def run(
    path: Path,
    *,
    reindex: bool = False,
    max_file_size_mb: float | None = None,
    strategies: Iterable[str] | None = None,
    embedder_factory: EmbedderFactory = build_gemini_embedder,
    connect_fn: ConnectFn = database.connect,
) -> int:
    """Index a single document. Returns 0 on success (including a skip)."""
    path = Path(path)
    requested = _resolve_strategies(strategies)

    # 1. Configuration (secrets + size) — validated before any work.
    config.load_env()
    api_key = config.get_gemini_api_key()
    postgres_url = config.get_postgres_url()
    limit_bytes = config.resolve_max_file_size_bytes_from_env(max_file_size_mb)

    # 2. Path + size validation (no parsing, no network, no DB).
    file_type = validation.validate_input_path(path)
    size = validation.file_size_bytes(path)
    validation.check_size_within_limit(size, limit_bytes)

    # 3. Identity + connect + schema.
    file_hash = validation.sha256_of_file(path)
    conn = connect_fn(postgres_url)
    try:
        database.ensure_vector_ready(conn)
        database.initialize_schema(conn)
        database.check_schema_compatible(conn)

        # 4. Idempotency decision — before any Gemini call.
        summary = database.existing_index_summary(conn, file_hash)
        if not reindex and summary:
            if database.is_complete_and_compatible(summary, requested):
                _report_skip(path, summary, requested)
                return 0
            detail = database.describe_incompatibility(summary, requested)
            raise IndexIntegrityError(
                f"Existing stored index for '{path.name}' is not usable: {detail}. "
                "Use --reindex to regenerate and atomically replace it."
            )

        # 5. Extract -> chunk -> embed -> store.
        logger.info("Extracting text from %s", path.name)
        extracted = extract_document(path, file_type)

        chunks_by_strategy = {s: chunk_strategy(extracted, s) for s in requested}
        ordered_chunks = [c for s in requested for c in chunks_by_strategy[s]]
        total = len(ordered_chunks)
        logger.info("Created %d chunks across %d strategies", total, len(requested))

        embedder = embedder_factory(api_key)
        logger.info("Requesting %d embeddings from Gemini", total)
        vectors = embedder.embed_documents([c.chunk_text for c in ordered_chunks])
        rows = list(zip(ordered_chunks, vectors))

        written = database.replace_file_index(
            conn,
            filename=path.name,
            file_hash=file_hash,
            file_type=file_type,
            file_size_bytes=size,
            rows=rows,
            reindex=reindex,
        )
        _report_success(path, chunks_by_strategy, written, reindex)
        return 0
    finally:
        conn.close()


def _report_skip(path: Path, summary, requested) -> None:
    print(f"'{path.name}' is already indexed with a complete, compatible index.")
    print("Existing rows by split strategy:")
    for strategy in requested:
        stats = summary.get(strategy)
        count = stats.count if stats else 0
        print(f"  {strategy:<10} {count} chunk(s)")


def _report_success(path: Path, chunks_by_strategy, written: int, reindex: bool) -> None:
    action = "Re-indexed" if reindex else "Indexed"
    print(f"{action} '{path.name}': {written} chunk(s) stored.")
    for strategy, chunks in chunks_by_strategy.items():
        print(f"  {strategy:<10} {len(chunks)} chunk(s)")
