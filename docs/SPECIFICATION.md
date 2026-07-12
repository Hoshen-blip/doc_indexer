# RAG Document Indexer — Specification

Status: Approved (autonomous execution mode). This document captures the
brainstorming analysis, resolved ambiguities, and the locked design decisions
that the implementation plan (`docs/IMPLEMENTATION_PLAN.md`) executes.

## 1. Purpose

A command-line RAG (retrieval-augmented generation) **indexing and semantic
search** application. It ingests a PDF or DOCX file, extracts text, chunks it
with three strategies, embeds each chunk with Google Gemini, and stores chunks +
768‑dim vectors + provenance in PostgreSQL/pgvector. A second command embeds a
natural-language query and returns the most similar **raw** stored chunks.

The search command performs **retrieval only** — it never uses an LLM to
generate, summarize, rewrite, or translate an answer.

## 2. Execution-mode reconciliation (brainstorming skill vs. project prompt)

The brainstorming skill defaults to interactive design approval. The governing
project prompt explicitly authorizes autonomous planning **and** implementation
and instructs asking the user only on genuine external blockers. The project
prompt is the direct user instruction and takes precedence: the brainstorming
*analysis* is performed and recorded here, and implementation proceeds without a
manual approval gate. No genuine blocker was found (Python 3.11, PostgreSQL 18,
git are all available; Gemini/DB connectivity are exercised only in live
verification).

## 3. Requirements analysis

### 3.1 Functional
- Accept a single PDF or DOCX path; reject all other types.
- Validate path (exists, regular file, readable, supported extension, size).
- Compute SHA‑256 of original bytes; record `file_size_bytes`.
- Extract text with page provenance (PDF) / paragraph order (DOCX).
- Conservative whitespace cleaning; never paraphrase/summarize/translate.
- Three chunk strategies by default: `fixed`, `sentence`, `paragraph`.
- Embed each chunk (task type = document-retrieval), 768 dims, L2-normalized.
- Store chunks/vectors/metadata; enforce schema, constraints, indexes.
- Idempotency: detect complete+compatible existing index and skip; require
  `--reindex` for incomplete/incompatible; `--reindex` replaces atomically.
- Search: embed query (task type = query-retrieval), cosine search, return raw
  chunks + metadata ranked most→least relevant.

### 3.2 Non-functional
- Deterministic chunking; forward progress guaranteed; no infinite loops.
- Windows-safe paths via `pathlib`; PowerShell-friendly docs.
- Clear user-facing errors, non-zero exit codes, no secret leakage.
- Minimal dependencies; no ORM/web/queue/migration frameworks.
- Testable via dependency injection at the Gemini and DB boundaries.

### 3.3 Security
- Load `GEMINI_API_KEY`, `POSTGRES_URL` from `.env`; never print/log them.
- Validate required config before any extraction/API/DB work.
- Parameterized SQL for all data/user values (queries, filenames, hashes).
- DOCX ZIP-container safety: reject corrupt, encrypted, path-traversal, and
  zip-bomb (unreasonable uncompressed expansion) archives; never extract to
  arbitrary filesystem paths (parse in-memory).
- Size check via filesystem metadata **before** reading/parsing the file.
- No broad exception swallowing; sanitize any DB error text that could echo the
  connection string.

### 3.4 Failure modes handled
Missing/invalid path, non-file, unreadable, unsupported ext, oversized,
invalid size config (zero/neg/empty/non-numeric/NaN/±inf), corrupt PDF,
PDF with no text layer, corrupt/unsafe/empty DOCX, non-progressing chunk config,
empty chunk output, over-limit chunk content, missing/invalid API key, auth/
authz failure, rate limiting, network failure, timeout, invalid/missing/empty
embedding, wrong dims, NaN/inf values, DB connect failure, missing pgvector,
insufficient privilege, incompatible existing schema, insertion failure,
rollback, empty query, no indexed documents, incompatible embedding-model rows.

### 3.5 External-service boundaries
- **Gemini**: `google-genai` SDK, model `gemini-embedding-001`,
  `output_dimensionality=768`, task types `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`.
  Wrapped behind an injectable `Embedder` protocol so unit tests mock it.
- **PostgreSQL**: `psycopg` (v3, `psycopg[binary]`) + `pgvector` adapter. All DB
  access behind a thin module; integration tests use a real DB when
  `POSTGRES_URL` is available, else skip (never faked).

### 3.6 Database lifecycle
DDL (extension, table, constraints, indexes) is idempotent and run on first
connection. Data writes happen in a single transaction after all embeddings are
validated. `--reindex` deletes prior rows for the `file_hash` and inserts new
rows in the same transaction (atomic replace). Schema-compatibility check runs
before treating existing data as authoritative.

### 3.7 Idempotency
Existing index for a `file_hash` is "complete + compatible" only when, for every
requested strategy, rows exist, all use `embedding_model = gemini-embedding-001`,
and chunk indexes are contiguous from 0. Then indexing is skipped (no Gemini
call). Incomplete/inconsistent/incompatible → integrity error requiring
`--reindex`.

### 3.8 File-processing risks
Oversized files rejected pre-parse. PDFs without a text layer are **not** OCR'd
(no OCR in this version) — reported and rejected. DOCX archives validated before
parsing. Chunk char length capped below the embedding input limit by
deterministic subdivision (never truncation).

### 3.9 Windows compatibility
`pathlib` everywhere; UTF‑8 file reads; no POSIX-only calls; readability probed
via an actual open attempt; docs use PowerShell.

### 3.10 Testing strategy
TDD. Deterministic unit tests mock Gemini. DB integration tests gated on a
reachable `POSTGRES_URL`. Fixtures generated deterministically (reportlab for
PDF, python-docx for DOCX). Live Gemini/DB smoke + end-to-end only when
credentials/services are present; mocked tests never described as live.

## 4. Locked design decisions

| Area | Decision | Rationale |
|---|---|---|
| Package layout | `doc_indexer/` package + thin `index_documents.py`, `search.py` CLIs | Separation of concerns, testability |
| PDF library | `pypdf` | Pure-Python, maintained, per-page text + provenance, light |
| DOCX library | `python-docx` + custom `zipfile` pre-validation | Standard; add explicit container safety |
| Gemini SDK | `google-genai` (`from google import genai`) | Current official SDK; not the deprecated `google-generativeai` |
| Embedding model | `gemini-embedding-001` (constant `EMBEDDING_MODEL`) | Required; single source of truth |
| Dimensions | 768 (`output_dimensionality=768`), L2-normalized | Required; API doesn't auto-normalize non-3072 dims |
| DB driver | `psycopg` v3 `psycopg[binary]` + `pgvector` | Required |
| Env loading | `python-dotenv` | Simple `.env` support |
| Table name | `document_chunks` | Clear |
| Vector index | HNSW `vector_cosine_ops`, name `document_chunks_embedding_hnsw_idx` | Production-suitable cosine ANN |
| Unique key | `(file_hash, split_strategy, chunk_index)` named `uq_document_chunks_identity` | Exactly as required |
| Fixed chunk | size 1000 chars, overlap 200 (step 800) | Overlap<size; forward progress |
| Sentence chunk | regex sentence segmentation, greedy-group to ~1000 chars (min 1 sentence) | Retrieval-sized groups, order preserved |
| Paragraph chunk | split on blank lines; subdivide >2000 chars via fixed-size rule | No empty chunks; deterministic subdivision |
| Embedding input cap | `EMBED_MAX_CHARS = 6000`; subdivide larger deterministically | Conservative bound under the 2048-token model limit; never truncate |
| Batching | Gemini embed in batches of 32, order preserved, per-index error attribution | Efficiency without hiding failures |
| Retry | ≤3 tries, exponential backoff (1s,2s,4s) on transient (rate/network/timeout/5xx) only | Bounded resilience |
| Logging | stdlib `logging` to stderr, INFO default; secrets never logged | Observability, safety |
| Default top-k | 5 | Sensible default |
| Search threshold | optional `--threshold` = min cosine **similarity** in [0,1] | Documented, correctly labeled |
| Multi-page chunk `source_page` | first page contributing to the chunk (deterministic); optional `source_page_end` for range | Satisfies integer `source_page` |

## 5. Database schema (authoritative)

Table `document_chunks`:

| Column | Type | Notes |
|---|---|---|
| id | BIGSERIAL PRIMARY KEY | row id |
| filename | TEXT NOT NULL | original filename |
| chunk_text | TEXT NOT NULL | exact stored text |
| embedding | VECTOR(768) NOT NULL | normalized Gemini vector |
| split_strategy | TEXT NOT NULL | fixed/sentence/paragraph |
| created_at | TIMESTAMPTZ NOT NULL DEFAULT now() | |
| file_hash | CHAR(64) NOT NULL | sha256 hex lowercase |
| chunk_index | INTEGER NOT NULL | 0-based per file+strategy |
| file_type | TEXT NOT NULL | pdf/docx |
| char_count | INTEGER NOT NULL | len(chunk_text) |
| source_page | INTEGER NULL | PDF page (1-based); NULL for docx |
| file_size_bytes | BIGINT NOT NULL | original byte size |
| embedding_model | TEXT NOT NULL | exactly `gemini-embedding-001` |
| source_page_end | INTEGER NULL | optional last page for multi-page chunks |

Named constraints:
- `uq_document_chunks_identity` UNIQUE (file_hash, split_strategy, chunk_index)
- `ck_document_chunks_split_strategy` CHECK split_strategy IN ('fixed','sentence','paragraph')
- `ck_document_chunks_file_type` CHECK file_type IN ('pdf','docx')
- `ck_document_chunks_chunk_index` CHECK chunk_index >= 0
- `ck_document_chunks_char_count` CHECK char_count > 0
- `ck_document_chunks_file_size` CHECK file_size_bytes > 0
- `ck_document_chunks_source_page` CHECK source_page IS NULL OR source_page > 0
- `ck_document_chunks_file_hash` CHECK file_hash ~ '^[0-9a-f]{64}$'
- `ck_document_chunks_chunk_text` CHECK length(btrim(chunk_text)) > 0
- `ck_document_chunks_embedding_model` CHECK length(btrim(embedding_model)) > 0

Index: `document_chunks_embedding_hnsw_idx` USING hnsw (embedding vector_cosine_ops).
Secondary btree index `document_chunks_file_hash_idx` on (file_hash) for
idempotency lookups.

Search operator: `<=>` (cosine distance). Reported `similarity = 1 - distance`.

## 6. CLI contracts

`index_documents.py PATH [--reindex] [--max-file-size-mb V] [--strategy {fixed,sentence,paragraph,all}]`
- default `--strategy all` (runs all three).
- exit 0 success (incl. already-indexed skip), non-zero on any failure.

`search.py "QUERY" [--top-k N] [--threshold S]`
- `--top-k` default 5; `--threshold` optional min similarity in [0,1].
- exit 0 on success (incl. no-results), non-zero on failure (empty query, config).

## 7. Definition-of-Done mapping
Every DoD bullet in the project prompt maps to a plan step and at least one
test or live-verification command; see `docs/IMPLEMENTATION_PLAN.md` §
"Definition-of-Done traceability".

## 8. Deliberate limitations
- No OCR (scanned/image-only PDFs are rejected, not OCR'd).
- Single embedding-model version per file identity at a time.
- No cross-document dedupe beyond `file_hash` identity.
- HNSW index build parameters use pgvector defaults.
