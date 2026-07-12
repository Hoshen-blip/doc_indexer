"""Search orchestration: query embedding + cosine retrieval of raw chunks.

No LLM is used to generate, summarize, rewrite, or translate an answer. Results
are the raw stored chunk text and metadata, ranked by cosine similarity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import config, database
from .constants import DEFAULT_TOP_K, EMBEDDING_MODEL
from .embeddings import Embedder, build_gemini_embedder
from .errors import QueryError
from .logging_config import get_logger
from .models import SearchResult

logger = get_logger()

ConnectFn = Callable[[str], object]
EmbedderFactory = Callable[[str], Embedder]

_NO_INDEX_MESSAGE = "The database contains no indexed documents. Index a file first."


@dataclass(frozen=True)
class SearchOutcome:
    results: list[SearchResult]
    total_indexed: int
    incompatible_files: list[str]
    table_present: bool


def _validate_query(query: str) -> str:
    if query is None or query.strip() == "":
        raise QueryError("Search query must be a non-empty, non-whitespace string.")
    return query


def _execute_search(
    query: str,
    *,
    top_k: int,
    threshold: float | None,
    embedder_factory: EmbedderFactory,
    connect_fn: ConnectFn,
) -> SearchOutcome:
    """Validate, embed (only if there is data), and run cosine search."""
    _validate_query(query)

    config.load_env()
    api_key = config.get_gemini_api_key()
    postgres_url = config.get_postgres_url()

    conn = connect_fn(postgres_url)
    try:
        database.ensure_vector_ready(conn)
        if not database.table_exists(conn):
            return SearchOutcome([], 0, [], table_present=False)
        incompatible = database.incompatible_model_filenames(conn)
        total = database.count_indexed_rows(conn)
        if total == 0:
            # No rows for the current model; don't call Gemini.
            return SearchOutcome([], 0, incompatible, table_present=True)
        database.check_schema_compatible(conn)
        embedder = embedder_factory(api_key)
        query_vector = embedder.embed_query(query)
        results = database.search(conn, query_vector, top_k, threshold)
        return SearchOutcome(results, total, incompatible, table_present=True)
    finally:
        conn.close()


def search_query(
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    threshold: float | None = None,
    embedder_factory: EmbedderFactory = build_gemini_embedder,
    connect_fn: ConnectFn = database.connect,
) -> list[SearchResult]:
    """Validate, embed, and run cosine search; returns ranked raw results."""
    return _execute_search(
        query,
        top_k=top_k,
        threshold=threshold,
        embedder_factory=embedder_factory,
        connect_fn=connect_fn,
    ).results


def format_results(results: list[SearchResult], query: str, threshold: float | None = None) -> str:
    """Render results for display (raw chunk text, no synthesis)."""
    if not results:
        if threshold is not None:
            return f"No results met the similarity threshold for query: {query!r}"
        return f"No matching chunks found for query: {query!r}"

    lines = [f"Top {len(results)} result(s) for query: {query!r}", ""]
    for r in results:
        page = r.source_page if r.source_page is not None else "-"
        lines.append(
            f"#{r.rank}  similarity={r.similarity:.4f} (distance={r.distance:.4f})"
        )
        lines.append(
            f"    file={r.filename}  type={r.file_type}  strategy={r.split_strategy}"
            f"  chunk_index={r.chunk_index}  source_page={page}"
        )
        lines.append(f"    text: {r.chunk_text}")
        lines.append("")
    return "\n".join(lines).rstrip()


def run(
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    threshold: float | None = None,
    embedder_factory: EmbedderFactory = build_gemini_embedder,
    connect_fn: ConnectFn = database.connect,
) -> int:
    """CLI entry: run a search and print results. Returns 0 on success."""
    outcome = _execute_search(
        query,
        top_k=top_k,
        threshold=threshold,
        embedder_factory=embedder_factory,
        connect_fn=connect_fn,
    )

    if not outcome.table_present or outcome.total_indexed == 0:
        if outcome.incompatible_files:
            print(
                f"No documents are indexed with the current embedding model "
                f"({EMBEDDING_MODEL}). {len(outcome.incompatible_files)} document(s) "
                "were indexed with a different or unknown model and must be "
                f"re-indexed: {', '.join(outcome.incompatible_files)}"
            )
        else:
            print(_NO_INDEX_MESSAGE)
        return 0

    if outcome.incompatible_files:
        print(
            f"Note: {len(outcome.incompatible_files)} document(s) indexed with a "
            "different or unknown embedding model are excluded from search "
            f"(re-index to include them): {', '.join(outcome.incompatible_files)}"
        )
    print(format_results(outcome.results, query, threshold))
    return 0
