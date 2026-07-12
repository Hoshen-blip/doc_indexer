# RAG Document Indexer — Implementation Plan

> **For agentic workers:** Execute task-by-task with TDD (write failing test →
> confirm failure → minimal implementation → confirm pass → refactor green).
> Steps use checkbox (`- [ ]`) syntax. Locked design decisions live in
> `docs/SPECIFICATION.md`; this plan does not restate rationale.

**Goal:** Build a CLI RAG indexer + semantic-search tool over PostgreSQL/pgvector
using Gemini `gemini-embedding-001` (768‑dim), with three chunking strategies,
strict validation, idempotency, and atomic re-indexing.

**Architecture:** A `doc_indexer/` package with focused modules (config,
constants, errors, validation, extraction, cleaning, chunking, embeddings,
database, models, logging) plus two thin CLI entry points. Gemini and DB are
behind injectable seams so unit tests are deterministic and mocked; live checks
run only when services/credentials are present.

**Tech Stack:** Python 3.11, `pypdf`, `python-docx`, `google-genai`,
`psycopg[binary]`, `pgvector`, `python-dotenv`, `pytest`, `reportlab` (dev).

---

## File structure & responsibilities

| File | Responsibility |
|---|---|
| `doc_indexer/__init__.py` | package marker, version |
| `doc_indexer/constants.py` | `EMBEDDING_MODEL`, `EMBEDDING_DIM=768`, chunk params, table/index/constraint names, batch/retry consts |
| `doc_indexer/errors.py` | exception hierarchy + `exit_code` mapping |
| `doc_indexer/logging_config.py` | stderr logging setup; secret-safe |
| `doc_indexer/config.py` | load `.env`, resolve+validate `GEMINI_API_KEY`, `POSTGRES_URL`, `MAX_FILE_SIZE_MB`, file-size precedence |
| `doc_indexer/models.py` | `Chunk`, `ExtractedText`, `PageText`, `SearchResult` dataclasses |
| `doc_indexer/validation.py` | path/type/size validation, sha256, byte size |
| `doc_indexer/cleaning.py` | conservative whitespace normalization |
| `doc_indexer/extraction/pdf.py` | per-page PDF text + provenance; empty/corrupt handling |
| `doc_indexer/extraction/docx.py` | ZIP-container safety + paragraph extraction |
| `doc_indexer/extraction/__init__.py` | dispatch by file type |
| `doc_indexer/chunking.py` | `fixed`, `sentence`, `paragraph` strategies → `Chunk[]` |
| `doc_indexer/embeddings.py` | `Embedder` protocol, `GeminiEmbedder`, normalization, validation, batching, retry |
| `doc_indexer/database.py` | connect, schema init/compat, idempotency, atomic insert/reindex, cosine search |
| `doc_indexer/indexer.py` | orchestration used by `index_documents.py` |
| `doc_indexer/searcher.py` | orchestration used by `search.py` |
| `index_documents.py` | argparse CLI → `indexer.run` |
| `search.py` | argparse CLI → `searcher.run` |
| `tests/…` | unit + integration + fixtures |
| `requirements.txt` / `requirements-dev.txt` | runtime / dev deps |

## Implementation order (tasks)

1. Scaffolding: requirements, `.env.example`, `.gitignore`, package skeleton, git init.
2. `constants`, `errors`, `logging_config`.
3. `config` (env + size precedence/validation).
4. `validation` (path/type/size/sha256).
5. `models`, `cleaning`.
6. `extraction/pdf`, `extraction/docx`, dispatch.
7. `chunking` (three strategies).
8. `embeddings` (normalize/validate/batch/retry; mocked).
9. `database` (schema, compat, idempotency, insert/reindex, search) — unit + integration.
10. `indexer` + `search` orchestration + CLIs.
11. Fixtures (PDF/DOCX generation).
12. Reviews (code + security), verification loop, README, branch completion.

---

### Task 1: Scaffolding

**Files:** Create `requirements.txt`, `requirements-dev.txt`, update `.env.example`,
`.gitignore`; create `doc_indexer/__init__.py`, `tests/__init__.py`, `pytest.ini`.

- [ ] `requirements.txt`: `pypdf`, `python-docx`, `google-genai`, `psycopg[binary]`,
  `pgvector`, `python-dotenv` with `>=,<` bounds.
- [ ] `requirements-dev.txt`: `-r requirements.txt`, `pytest`, `reportlab`.
- [ ] `.env.example` matches spec structure exactly (placeholders only).
- [ ] `.gitignore` adds `.pytest_cache/`, `.coverage`, `htmlcov/`, `build/`,
  `dist/`, `*.egg-info/`, `.idea/`, `.vscode/`. Do **not** blanket-ignore
  `*.pdf`/`*.docx`: `test.pdf` and `test.docx` at repo root are generated for the
  documented live-verification commands and are kept (regenerable via
  `tests/fixtures/generate.py`). Unit-test fixtures are built into tmp dirs at
  test time, so nothing under `tests/fixtures/` needs ignoring.
- [ ] `git init`; initial commit.

Verify: `py -3.11 -m venv .venv; .venv\Scripts\python -m pip install -r requirements-dev.txt` (later in verification).

### Task 2: constants, errors, logging

**Files:** Create `doc_indexer/constants.py`, `errors.py`, `logging_config.py`;
`tests/test_errors.py`.

- [ ] `constants.py`: `EMBEDDING_MODEL="gemini-embedding-001"`, `EMBEDDING_DIM=768`,
  `FIXED_CHUNK_SIZE=1000`, `FIXED_CHUNK_OVERLAP=200`, `SENTENCE_TARGET_CHARS=1000`,
  `PARAGRAPH_MAX_CHARS=2000`, `EMBED_MAX_CHARS=8000`, `EMBED_BATCH_SIZE=32`,
  `MAX_RETRIES=3`, `RETRY_BASE_DELAY=1.0`, `DEFAULT_MAX_FILE_SIZE_MB=50`,
  `DEFAULT_TOP_K=5`, `TABLE_NAME="document_chunks"`, index/constraint names,
  `SUPPORTED_EXTENSIONS={".pdf":"pdf",".docx":"docx"}`.
- [ ] `errors.py`: base `DocIndexerError(exit_code:int)`; subclasses
  `ConfigError`, `ValidationError`, `FileSizeError`, `ExtractionError`,
  `EmptyTextError`, `ChunkingError`, `EmbeddingError`, `DatabaseError`,
  `SchemaIncompatibleError`, `IndexIntegrityError`, `QueryError`. Each with a
  stable non-zero exit code.
- [ ] Test: each error carries expected `exit_code`; base default = 1.

### Task 3: config

**Files:** Create `doc_indexer/config.py`; `tests/test_config.py`.

- [ ] `load_env(dotenv_path=None)` uses `python-dotenv` (`override=False`).
- [ ] `require_secret(name)` → value or `ConfigError(f"Missing required configuration: {name}")`;
  message names only the missing var, never values.
- [ ] `resolve_max_file_size_mb(cli_value, env_value)` precedence CLI→env→50;
  parse via `float()`; reject zero/neg/empty/non-numeric/NaN/±inf with
  `ConfigError`. Returns bytes = `int(mb * 1024 * 1024)`.
- [ ] `get_gemini_api_key()`, `get_postgres_url()` validate non-empty.
- [ ] Tests: precedence matrix; every invalid size case (`0`,`-1`,``,`abc`,`nan`,
  `inf`,`-inf`); default 50 → 52428800 bytes; missing var names only that var.

### Task 4: validation

**Files:** Create `doc_indexer/validation.py`; `tests/test_validation.py`.

- [ ] `resolve_file_type(path)` → `"pdf"|"docx"` from suffix (lowercased) or
  `ValidationError`.
- [ ] `validate_input_path(path)` checks exists, is_file, readable (open+close),
  supported ext; raises `ValidationError` with specific message per failure.
- [ ] `file_size_bytes(path)` via `path.stat().st_size` (metadata, no read).
- [ ] `check_size_within_limit(size, limit_bytes)` → raises `FileSizeError`
  printing actual + limit when `size > limit`; equal is allowed.
- [ ] `sha256_of_file(path)` streamed 64‑KiB chunks → 64‑char lowercase hex.
- [ ] Tests: supported/unsupported ext, missing file, dir path, size boundary
  (limit-1, limit, limit+1), sha256 known-vector, size via metadata.

### Task 5: models, cleaning

**Files:** Create `doc_indexer/models.py`, `cleaning.py`; `tests/test_cleaning.py`.

- [ ] `models.py`: `@dataclass(frozen=True)` `PageText(page_number:int|None, text:str)`,
  `ExtractedText(file_type:str, pages:list[PageText], full_text:str)`,
  `Chunk(split_strategy, chunk_index, chunk_text, char_count, source_page,
  source_page_end)`, `SearchResult(rank, filename, file_type, split_strategy,
  chunk_index, source_page, similarity, distance, chunk_text)`.
- [ ] `cleaning.py`: `normalize_whitespace(text)` — collapse runs of spaces/tabs,
  normalize CRLF→LF, strip trailing spaces per line, collapse 3+ blank lines to
  one blank line, strip ends. No content changes. `is_empty(text)` = strip empty.
- [ ] Tests: collapses spaces, preserves paragraph breaks, empty detection,
  idempotent (f(f(x))==f(x)).

### Task 6: extraction

**Files:** Create `doc_indexer/extraction/{__init__,pdf,docx}.py`;
`tests/test_extraction_pdf.py`, `tests/test_extraction_docx.py`.

- [ ] `pdf.extract(path)`: `pypdf.PdfReader`; per page `extract_text()`; build
  `PageText(page_number=i+1, text=clean)`. If total cleaned text empty →
  `EmptyTextError("No usable text layer found …")`. Corrupt → `ExtractionError`.
- [ ] `docx.validate_container(path)`: open with `zipfile`; reject `BadZipFile`
  (`ExtractionError`), detect encryption, reject entries with absolute/`..`
  paths, reject total uncompressed/compressed ratio > 200 or uncompressed > 500 MiB
  (`ExtractionError`), require `word/document.xml` present.
- [ ] `docx.extract(path)`: validate_container then `python-docx`; collect
  non-empty paragraph texts in order; join with `\n\n`; `PageText(page_number=None,…)`.
  Empty → `EmptyTextError`.
- [ ] `extraction.extract(path, file_type)` dispatch.
- [ ] Tests use generated fixtures (Task 11 helpers): multi-page PDF provenance,
  empty-text PDF path, corrupt PDF bytes, docx paragraph order + NULL page,
  corrupt docx, traversal entry, zip-bomb ratio.

### Task 7: chunking

**Files:** Create `doc_indexer/chunking.py`; `tests/test_chunking.py`.

- [ ] `chunk_fixed(text)`: window size 1000, step 800 (`step = size - overlap`,
  asserted `> 0` for forward progress). For each window, `strip()` the slice; if
  empty, emit nothing for it; otherwise store the stripped text. `chunk_index` is
  assigned sequentially (0,1,2…) to **emitted** chunks only, so indexes stay
  contiguous; `char_count = len(stored_text)`.
- [ ] `split_sentences(text)`: deterministic regex split on `[.!?]+` followed by
  whitespace/EOL, keeping terminators; preserve order.
- [ ] `chunk_sentence(text)`: greedy-group sentences until adding the next would
  exceed `SENTENCE_TARGET_CHARS` (always ≥1 sentence per group); subdivide any
  single sentence > `EMBED_MAX_CHARS` via fixed rule.
- [ ] `chunk_paragraph(text)`: split on blank-line boundaries; drop empties;
  subdivide paragraphs > `PARAGRAPH_MAX_CHARS` via fixed rule deterministically.
- [ ] All strategies map page provenance: track char offsets → owning page(s);
  `source_page` = first contributing page, `source_page_end` = last (PDF); both
  None for docx. `chunk_index` starts at 0 per strategy.
- [ ] `chunk(extracted, strategy)` + `chunk_all(extracted)`; enforce
  `EMBED_MAX_CHARS` cap on every emitted chunk (subdivide, never truncate);
  raise `ChunkingError` if no chunks produced.
- [ ] Tests: fixed overlap content, forward progress on tiny text, sentence
  order+grouping, paragraph order+no-empty, large-paragraph subdivision,
  determinism (equal input→equal output), zero-based indexes, char counts exact,
  provenance mapping, over-limit subdivision.

### Task 8: embeddings

**Files:** Create `doc_indexer/embeddings.py`; `tests/test_embeddings.py`.

- [ ] `l2_normalize(vec)`: raise `EmbeddingError` on wrong length, non-finite
  (NaN/±inf), or zero-norm; else return unit vector (list[float] len 768).
- [ ] `validate_embedding(vec)`: length==768 and all finite.
- [ ] `Embedder` `Protocol` with `embed_documents(texts)->list[list[float]]`,
  `embed_query(text)->list[float]`.
- [ ] `GeminiEmbedder(client, model=EMBEDDING_MODEL)`: batches of 32, task types
  `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY`, `output_dimensionality=768`; validates
  each returned vector, normalizes; maps API errors → typed `EmbeddingError`
  (auth/authz/rate/network/timeout/invalid) with **bounded** retry+backoff on
  transient only; per-index attribution on batch failure. Never returns
  placeholder/zero vectors. Backoff uses an injectable `sleep_fn=time.sleep`
  (tests pass a no-op) so unit tests don't actually sleep.
- [ ] Tests (mock client): batching preserves order, dimension mismatch rejected,
  NaN/inf rejected, zero-norm rejected, normalization unit-length, retry stops
  after MAX_RETRIES, non-transient error not retried, task types passed through.

### Task 9: database

**Files:** Create `doc_indexer/database.py`; `tests/test_database_unit.py`
(pure-logic helpers only — no DB), `tests/test_database_integration.py`
(gated on a reachable `POSTGRES_URL`).

- [ ] `connect(url)`: `psycopg.connect(url)` (autocommit off); map connect
  failure → `DatabaseError` (sanitized, never echo the URL). Does **not** touch
  the vector type.
- [ ] `ensure_vector_ready(conn)`: try `register_vector(conn)`; if the vector
  type is undefined, run `CREATE EXTENSION IF NOT EXISTS vector` (catch
  insufficient-privilege → `DatabaseError` with remediation), commit, then
  `register_vector`. This guarantees the extension exists **before** registration.
  Indexing calls this before schema creation; search calls it before querying (if
  the type still can't be registered, there is no pgvector/data → clear message).
- [ ] `initialize_schema(conn)`: assumes `ensure_vector_ready` ran. `CREATE TABLE
  IF NOT EXISTS document_chunks (…)` with **all named constraints inline** (so an
  existing incompatible table is never mutated — it is caught by the compat
  check). Then `CREATE INDEX IF NOT EXISTS` for HNSW + btree. Commit. No
  `ALTER TABLE ADD CONSTRAINT`.
- [ ] `check_schema_compatible(conn)`: introspect columns/types/constraints;
  ensure `embedding` is `vector(768)` and `embedding_model` exists; raise
  `SchemaIncompatibleError` with remediation otherwise.
- [ ] `existing_index_summary(conn, file_hash)`: return per-strategy counts +
  distinct embedding_models + contiguity/index-max; used for idempotency +
  model-compat.
- [ ] `is_complete_and_compatible(summary, strategies)`: all requested strategies
  present, contiguous 0..n-1, every model == EMBEDDING_MODEL.
- [ ] `replace_file_index(conn, rows, file_hash, reindex)`: single transaction;
  if existing rows and not reindex → `IndexIntegrityError`; if reindex → DELETE
  by file_hash; `executemany` parameterized INSERT; commit; rollback on error.
- [ ] `search(conn, query_vec, top_k, threshold)`: parameterized
  `ORDER BY embedding <=> %s LIMIT %s` filtered `WHERE embedding_model=%s`;
  compute `similarity=1-distance`; optional threshold filter; detect incompatible
  model rows and surface affected filenames.
- [ ] `vector_index_exists(conn)`: verify HNSW index present (used by inspection).
- [ ] Unit tests (pure, no DB): `is_complete_and_compatible` decision matrix,
  similarity math (`similarity=1-distance`), and that data SQL statements bind
  user/data values as parameters (assert built statements contain `%s`
  placeholders / no f-string interpolation of filenames, hashes, query text).
- [ ] Integration tests (skip if no DB): extension, table, columns, vector(768),
  constraints incl. exact UNIQUE, vector registration, insert, commit, rollback,
  duplicate prevention, incomplete-data detection, reindex replace, cosine
  ordering, index existence, embedding_model compat.

### Task 10: orchestration + CLIs

**Files:** Create `doc_indexer/indexer.py`, `searcher.py`, `index_documents.py`,
`search.py`; `tests/test_indexer.py`, `tests/test_search_cli.py`.

- [ ] `indexer.run(path, reindex, max_file_size_mb, strategies, embedder_factory,
  db_connect)`: order — load/validate config → validate path/type → size check
  (pre-parse) → sha256 + size → connect → init schema → compat check →
  idempotency (skip/or integrity error) → extract → clean → chunk → embed
  (validated) → atomic insert/reindex → report counts. Returns exit code.
- [ ] `searcher.run(query, top_k, threshold, embedder_factory, db_connect)`:
  validate non-empty query → config → connect → compat check → embed query →
  cosine search → format raw results (rank, filename, file_type, strategy,
  chunk_index, source_page, similarity, text) → no-results message. Returns code.
- [ ] `index_documents.py`/`search.py`: argparse (`--help`), map exceptions to
  message+exit code via a shared `main()` wrapper; never print secrets.
- [ ] Tests (mocked embedder + gated DB or fake): oversized file makes **no**
  extraction/Gemini/DB calls (assert via spies); already-indexed skip → no
  Gemini; reindex path; empty-query rejection; result formatting; exit codes.

### Task 11: fixtures

**Files:** Create `tests/fixtures/generate.py`, `tests/conftest.py`.

- [ ] `generate.py`: reportlab builds `sample.pdf` (2 pages, page1 mentions
  "photosynthesis converts sunlight", page2 mentions "mitochondria produce ATP");
  python-docx builds `sample.docx` (ordered paragraphs incl. those phrases).
  Deterministic content.
- [ ] `conftest.py`: session fixtures returning generated file paths (built into
  a tmp path), plus corrupt/traversal/zip-bomb docx byte builders, and a
  `DeterministicEmbedder` (hash-seeded 768-dim unit vectors) for search-order
  tests.

### Task 12: reviews, verification, docs, completion

- [ ] `anthropic-skills:code-review`; fix findings; rerun tests.
- [ ] `anthropic-skills:security-review` (all listed items); fix; rerun.
- [ ] README.md (all required sections, PowerShell examples).
- [ ] Verification loop (below), twice clean.
- [ ] `anthropic-skills:finishing-a-development-branch`.

---

## Transaction boundary (explicit)
Schema DDL committed first (idempotent). Data path: build+validate all
embeddings **before** opening the write transaction; then one transaction does
optional DELETE (reindex) + all INSERTs + COMMIT; any exception → ROLLBACK, no
partial rows. Already-indexed detection happens before any Gemini call.

## Verification commands (exact)
- Install: `.venv\Scripts\python -m pip install -r requirements-dev.txt`
- Unit tests: `.venv\Scripts\python -m pytest -q`
- Coverage (optional): `.venv\Scripts\python -m pytest --cov=doc_indexer`
- Live index PDF: `.venv\Scripts\python index_documents.py test.pdf`
- Live index DOCX: `.venv\Scripts\python index_documents.py test.docx`
- Duplicate run: rerun index (expect skip, no Gemini)
- Reindex: `.venv\Scripts\python index_documents.py test.pdf --reindex`
- Search: `.venv\Scripts\python search.py "how do plants make energy" --top-k 5`
- DB inspection: psql queries for extension, columns, vector(768), constraints,
  unique key, index, row counts.

## Definition-of-Done traceability (summary)
Each DoD bullet → task: config/secret handling (T3), size precedence+reject
pre-parse (T3,T4,T10), extraction+provenance (T6), three strategies (T7),
Gemini 768/normalize/model (T8), psycopg+pgvector+schema+unique+index (T9),
idempotency+atomic reindex+no-partial (T9,T10), cosine search raw results (T9,T10),
error messages+exit codes (T2 + all), no secret exposure (T3,logging), no silent
fallback (T7,T8,T9), embedding_model column+compat (T9), reviews/verification
(T12). Live checks gated on services; blockers recorded in final report.
