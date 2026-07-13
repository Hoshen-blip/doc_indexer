# RAG Document Indexer

A command-line tool that indexes **PDF** and **DOCX** documents for
retrieval-augmented generation (RAG) and performs **semantic search** over the
stored chunks.

It extracts text, splits it with three chunking strategies, creates
768-dimensional embeddings with Google Gemini (`gemini-embedding-001`), and
stores the chunks, vectors, and provenance metadata in PostgreSQL using
`pgvector`. A separate command embeds a natural-language query and returns the
most similar **raw** stored chunks using cosine similarity.

Search is **retrieval only**: it never uses an LLM to generate, summarize,
rewrite, or translate an answer.

## Contents
- [Features](#features)
- [Requirements](#requirements)
- [Setup (Windows PowerShell)](#setup-windows-powershell)
- [Configuration](#configuration)
- [Database initialization](#database-initialization)
- [Indexing](#indexing)
- [Searching](#searching)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Error behavior](#error-behavior)
- [Testing](#testing)
- [Live end-to-end verification](#live-end-to-end-verification)
- [Limitations](#limitations)

## Features
- Supported input types: **PDF** and **DOCX** only (all other types rejected).
- Three chunking strategies, all run **by default**: `fixed`, `sentence`,
  `paragraph`.
- Gemini `gemini-embedding-001`, exactly **768 dimensions**, L2-normalized.
- PostgreSQL + `pgvector` storage with an HNSW cosine index.
- Idempotent indexing: duplicate files are detected and skipped; `--reindex`
  atomically replaces a file's stored index.
- Strict validation, clear errors, and non-zero exit codes on failure.
- No secrets are printed or logged.

## Requirements
- **Python 3.11**
- **PostgreSQL** (a running server you can connect to)
- **pgvector** extension available to that PostgreSQL server
- A **Google Gemini API key**

## Setup (Windows PowerShell)

Create and activate a virtual environment, then install dependencies:

```powershell
# From the project root
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Runtime dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# (Optional) test/dev dependencies, needed to run the tests and generate fixtures
python -m pip install -r requirements-dev.txt
```

If PowerShell blocks activation, allow it for the current user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

## Configuration

Configuration is read from a local `.env` file. Copy the example and fill in
your real values (the real `.env` is git-ignored and never overwritten by this
project):

```powershell
Copy-Item .env.example .env
notepad .env
```

Required variables (exact names):

| Variable | Purpose |
|---|---|
| `POSTGRES_URL` | PostgreSQL connection string passed directly to psycopg 3 |
| `GEMINI_API_KEY` | Google Gemini API key used for embeddings |

Optional variable:

| Variable | Default | Purpose |
|---|---|---|
| `MAX_FILE_SIZE_MB` | `50` | Maximum input document size in **MiB** (1 MiB = 1024×1024 bytes) |

Example `.env`:

```
# Database
POSTGRES_URL=postgresql://user:password@localhost:5432/your_database

# AI
GEMINI_API_KEY=your_gemini_api_key_here

# Optional non-secret configuration
MAX_FILE_SIZE_MB=50
```

If `GEMINI_API_KEY` or `POSTGRES_URL` is missing or empty, the affected command
names the missing variable, exits with a non-zero status, and does not begin the
operation. No other configuration values are printed.

### Maximum file size and precedence

The maximum input file size is resolved with this precedence:

1. `--max-file-size-mb VALUE` command-line argument (if supplied)
2. `MAX_FILE_SIZE_MB` environment variable (if supplied)
3. Built-in default of **50 MiB**

The value must be a finite positive number. Zero, negative, empty, non-numeric,
`NaN`, and infinite values are rejected. A file whose size **equals** the limit
is allowed; a file that **exceeds** it is rejected before it is parsed, before
any Gemini call, and before any database access.

## Database initialization

Initialization happens automatically on the first successful connection during
indexing. It is safe to run repeatedly and will:

- run `CREATE EXTENSION IF NOT EXISTS vector`,
- create the `document_chunks` table (if absent) with all required columns and
  named CHECK/UNIQUE constraints,
- create the HNSW cosine index and a `file_hash` lookup index.

If the configured PostgreSQL user cannot create the `vector` extension, the tool
reports the error and the required remediation and does not continue without
pgvector. If an existing table is incompatible (missing columns, wrong vector
dimension, or missing `embedding_model`), it reports the incompatibility and
exits non-zero **without** modifying your data.

### Stored schema

Table `document_chunks` columns: `id`, `filename`, `chunk_text`,
`embedding VECTOR(768)`, `split_strategy`, `created_at`, `file_hash CHAR(64)`,
`chunk_index`, `file_type`, `char_count`, `source_page` (NULL for DOCX),
`file_size_bytes`, `embedding_model`, `source_page_end` (optional last page for
multi-page chunks).

Unique key: **exactly** `(file_hash, split_strategy, chunk_index)`.

## Indexing

```powershell
# Index a PDF (all three strategies by default)
python index_documents.py test.pdf

# Index a DOCX
python index_documents.py test.docx

# Use a single strategy
python index_documents.py test.pdf --strategy sentence

# Override the size limit
python index_documents.py big.pdf --max-file-size-mb 100

# Replace an existing index atomically
python index_documents.py test.pdf --reindex
```

Options:

| Option | Description |
|---|---|
| `--reindex` | Re-extract, re-embed, and atomically replace the file's stored rows |
| `--max-file-size-mb VALUE` | Override the maximum input file size in MiB |
| `--strategy {fixed,sentence,paragraph,all}` | Chunking strategy (default `all`) |
| `-v`, `--verbose` | Verbose (DEBUG) logging to stderr |

### Duplicate prevention

A file's identity is its SHA-256 digest. Before indexing, the tool inspects
existing rows for that digest:

- If a **complete and compatible** index already exists for every requested
  strategy, indexing is skipped, Gemini is not called, existing counts are
  reported, and the command exits successfully.
- If rows exist but are **incomplete or inconsistent** (missing strategies,
  non-contiguous indexes, or a different/unknown `embedding_model`), an integrity
  error is reported and `--reindex` is required.

### `--reindex`

`--reindex` re-extracts the document, recreates every chunk and embedding, and
replaces the stored rows for the file's hash **atomically** in a single
transaction. If any step fails, the whole operation rolls back and no partial
index is left behind.

### Example output

A successful first index (all three strategies) prints the total stored and a
per-strategy breakdown to stdout:

```
$ python index_documents.py test.pdf
Indexed 'test.pdf': 29 chunk(s) stored.
  fixed      11 chunk(s)
  sentence   10 chunk(s)
  paragraph  8 chunk(s)
```

Running the same command again detects the existing complete index, skips the
Gemini call, and exits successfully:

```
$ python index_documents.py test.pdf
'test.pdf' is already indexed with a complete, compatible index.
Existing rows by split strategy:
  fixed      11 chunk(s)
  sentence   10 chunk(s)
  paragraph  8 chunk(s)
```

(Chunk counts are document-dependent; the numbers above are illustrative.)

## Searching

```powershell
python search.py "how do plants make energy"
python search.py "cellular respiration" --top-k 10
python search.py "photosynthesis" --threshold 0.5
```

Options:

| Option | Default | Description |
|---|---|---|
| `--top-k N` | `5` | Number of results to return |
| `--threshold S` | none | Minimum cosine **similarity** in `[0, 1]`; less similar rows are dropped |
| `-v`, `--verbose` | | Verbose logging |

### Output format

For each result (most relevant first) the tool prints:

- Rank
- Cosine **similarity** and the underlying cosine **distance** (correctly
  labeled — similarity = 1 − distance)
- Filename, file type, split strategy, chunk index, and source page (when
  available)
- The **original stored chunk text** (never summarized, rewritten, or
  translated)

If there are no indexed documents, or no rows meet a supplied threshold, a clear
message is printed.

### Example output

A successful search prints the ranked raw chunks (most similar first). The query
is echoed exactly as given, and each hit shows its similarity, provenance, and
stored text:

```
$ python search.py "how do plants make energy" --top-k 2
Top 2 result(s) for query: 'how do plants make energy'

#1  similarity=0.8123 (distance=0.1877)
    file=test.pdf  type=pdf  strategy=paragraph  chunk_index=3  source_page=1
    text: Photosynthesis converts light energy into chemical energy stored in glucose.

#2  similarity=0.7440 (distance=0.2560)
    file=test.pdf  type=pdf  strategy=sentence  chunk_index=7  source_page=2
    text: The light-dependent reactions capture energy that powers the Calvin cycle.
```

When nothing is indexed yet, or no rows meet a supplied `--threshold`:

```
$ python search.py "unrelated query"
The database contains no indexed documents. Index a file first.

$ python search.py "photosynthesis" --threshold 0.99
No results met the similarity threshold for query: 'photosynthesis'
```

(Similarity scores and chunk text are document-dependent; the values above are
illustrative.)

## How it works
1. **Validate** the path, type, and size (size via filesystem metadata, before
   any read/parse).
2. **Extract** text: PDF page-by-page with page provenance; DOCX paragraphs in
   order (`source_page` is NULL for DOCX because pagination is renderer-dependent).
3. **Chunk** with three deterministic strategies; oversized chunks are
   subdivided (never truncated) to respect the model input limit.
4. **Embed** each chunk with Gemini `gemini-embedding-001`
   (`RETRIEVAL_DOCUMENT` task type), validate exactly 768 finite values, and
   L2-normalize.
5. **Store** all rows in one transaction with `embedding_model` recorded.
6. **Search** embeds the query (`RETRIEVAL_QUERY` task type, same normalization),
   runs a pgvector cosine search, and returns raw chunks.

## Project structure

Thin CLI wrappers (`index_documents.py`, `search.py`) parse arguments and
delegate to the `doc_indexer/` package, which holds all logic in single-purpose
modules. The two external boundaries — Gemini and the database — are injectable
so unit tests can run without either.

```
doc_indexer/
├── index_documents.py         # CLI entry point: argparse -> indexer.run
├── search.py                  # CLI entry point: argparse -> searcher.run
├── requirements.txt           # Runtime dependencies (pinned ranges)
├── requirements-dev.txt       # Runtime + pytest + reportlab (fixtures)
├── .env.example               # Template for the git-ignored .env
├── pytest.ini                 # Test config and integration/live markers
├── doc_indexer/               # Application package
│   ├── config.py              # .env loading + secret/size resolution
│   ├── constants.py           # Single source of truth: model, dims, params, DB names
│   ├── validation.py          # Path/type/size checks + SHA-256 hashing
│   ├── extraction/
│   │   ├── __init__.py        # Dispatch by file type
│   │   ├── pdf.py             # PDF text + per-page provenance (pypdf)
│   │   └── docx.py            # DOCX text + ZIP-container safety (python-docx)
│   ├── cleaning.py            # Conservative whitespace normalization
│   ├── chunking.py            # fixed / sentence / paragraph strategies
│   ├── embeddings.py          # Gemini embedder: batching, retry, validation
│   ├── database.py            # pgvector schema, idempotency, atomic store, search
│   ├── indexer.py             # Indexing orchestration (ordering contract)
│   ├── searcher.py            # Search orchestration (retrieval only)
│   ├── models.py              # Immutable dataclasses passed between stages
│   ├── errors.py              # Error hierarchy with stable exit codes
│   └── logging_config.py      # stderr logging setup (never logs secrets)
├── tests/                     # Deterministic unit tests + DB/live integration tests
└── docs/                      # SPECIFICATION.md, IMPLEMENTATION_PLAN.md, security_audit.md
```

## Error behavior

Failures produce a clear message on stderr and a non-zero exit code. Handled
cases include: missing/invalid/oversized files, invalid size configuration,
corrupt or text-less PDFs, corrupt/unsafe/text-less DOCX archives, empty chunk
output, missing/invalid Gemini credentials, Gemini rate-limiting/network/timeout
failures, invalid or wrong-dimension embeddings, database connection failures,
missing pgvector, insufficient privileges, incompatible schema, incomplete
existing data, empty search queries, and no indexed documents. The tool never
silently truncates content, stores placeholder embeddings, changes the model or
vector dimensions, falls back to keyword search, or commits a partial document.

## Testing

```powershell
# All tests. Database tests run when POSTGRES_URL is reachable; the live Gemini
# smoke test runs when a real GEMINI_API_KEY is set. Otherwise they are skipped.
python -m pytest

# Only the deterministic unit tests (skip DB/live)
python -m pytest -m "not integration and not live"
```

The regular unit tests are deterministic and mock the Gemini network boundary.
Integration tests use a real PostgreSQL/pgvector database only when
`POSTGRES_URL` is reachable, and clean up their own test rows.

## Live end-to-end verification

With `.env` configured and PostgreSQL + pgvector available:

```powershell
# Generate the deterministic sample documents at the repo root
python tests\fixtures\generate.py

# Index them
python index_documents.py test.pdf
python index_documents.py test.docx

# Re-run without --reindex: detected as already indexed (no Gemini call)
python index_documents.py test.pdf

# Re-index atomically
python index_documents.py test.pdf --reindex

# Search
python search.py "how do plants make energy" --top-k 5
```

## Limitations
- **No OCR.** Scanned or image-only PDFs with no text layer are rejected, not
  OCR'd.
- One embedding-model version is retained per file identity at a time; indexing
  the same file with a different model requires `--reindex`.
- Paragraph boundaries depend on the extractor's output (PDFs without blank-line
  structure are treated as large paragraphs and subdivided deterministically).
- DOCX extraction reads body **paragraphs** in document order. Text inside
  tables, headers/footers, and text boxes is not indexed.
- HNSW index build parameters use pgvector defaults.
