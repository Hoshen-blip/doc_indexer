#!/usr/bin/env python
"""CLI: index a PDF or DOCX file into PostgreSQL/pgvector using Gemini embeddings.

Usage:
    python index_documents.py test.pdf
    python index_documents.py test.docx --reindex
    python index_documents.py big.pdf --max-file-size-mb 100
    python index_documents.py test.pdf --strategy sentence
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from doc_indexer import indexer
from doc_indexer.errors import DocIndexerError
from doc_indexer.logging_config import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="index_documents.py",
        description=(
            "Extract text from a PDF or DOCX file, chunk it with three strategies "
            "(fixed, sentence, paragraph), embed each chunk with Gemini "
            "gemini-embedding-001 (768 dims), and store chunks + vectors in "
            "PostgreSQL/pgvector."
        ),
    )
    parser.add_argument("path", help="Path to the PDF or DOCX file to index.")
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Atomically replace any existing stored index for this file.",
    )
    parser.add_argument(
        "--max-file-size-mb",
        type=float,
        default=None,
        dest="max_file_size_mb",
        help="Override the maximum input file size in MiB (default: 50 or MAX_FILE_SIZE_MB).",
    )
    parser.add_argument(
        "--strategy",
        choices=["fixed", "sentence", "paragraph", "all"],
        default="all",
        help="Chunking strategy to use (default: all three).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose (DEBUG) logging."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    strategies = None if args.strategy == "all" else [args.strategy]
    try:
        return indexer.run(
            Path(args.path),
            reindex=args.reindex,
            max_file_size_mb=args.max_file_size_mb,
            strategies=strategies,
        )
    except DocIndexerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
