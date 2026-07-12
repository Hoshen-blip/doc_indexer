#!/usr/bin/env python
"""CLI: semantic search over indexed chunks using cosine similarity.

Returns the most relevant raw stored chunks and metadata. No LLM is used to
generate, summarize, rewrite, or translate an answer.

Usage:
    python search.py "how do plants make energy"
    python search.py "cellular respiration" --top-k 10
    python search.py "photosynthesis" --threshold 0.5
"""
from __future__ import annotations

import argparse
import sys

from doc_indexer import searcher
from doc_indexer.constants import DEFAULT_TOP_K
from doc_indexer.errors import DocIndexerError
from doc_indexer.logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="search.py",
        description=(
            "Embed a natural-language query with Gemini gemini-embedding-001 (768 "
            "dims) and return the most similar stored chunks via pgvector cosine "
            "search. Retrieval only — no generated answer."
        ),
    )
    parser.add_argument("query", help="Natural-language search query.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        dest="top_k",
        help=f"Number of results to return (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional minimum cosine similarity in [0, 1]; drops less similar rows.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose (DEBUG) logging."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)

    if args.top_k <= 0:
        print("Error: --top-k must be a positive integer.", file=sys.stderr)
        return 2
    if args.threshold is not None and not (0.0 <= args.threshold <= 1.0):
        print("Error: --threshold must be between 0 and 1.", file=sys.stderr)
        return 2

    try:
        return searcher.run(args.query, top_k=args.top_k, threshold=args.threshold)
    except DocIndexerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
