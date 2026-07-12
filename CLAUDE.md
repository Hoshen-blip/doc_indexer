# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A CLI RAG tool: index PDF/DOCX → chunk (3 strategies) → embed with Gemini
`gemini-embedding-001` (768-dim) → store in PostgreSQL/pgvector; and semantic
cosine search returning **raw** stored chunks (no LLM answer synthesis). Full
design rationale lives in `docs/SPECIFICATION.md`; the build plan in
`docs/IMPLEMENTATION_PLAN.md`. Windows/PowerShell + Python 3.11 target.

## Commands

Environment (PowerShell); note this machine's default `python` is 3.14, so use
the `py -3.11` launcher and the venv explicitly:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt   # runtime + pytest + reportlab
```

Tests (from the repo root):

```powershell
python -m pytest                                   # full suite
python -m pytest -m "not integration and not live" # deterministic only (mocks Gemini, no DB)
python -m pytest tests/test_chunking.py -q          # one module
python -m pytest tests/test_config.py::test_cli_overrides_env -q  # one test
```

- `integration`-marked tests are **skipped** unless `POSTGRES_URL` (from `.env`)
  points at a reachable DB; `live`-marked tests are **skipped** unless a real
  `GEMINI_API_KEY` is present. `tests/conftest.py` loads `.env` and computes
  `DATABASE_AVAILABLE` / `GEMINI_KEY_PRESENT` used by the skip markers.
- Regenerate the deterministic fixtures + root `test.pdf`/`test.docx`:
  `python tests\fixtures\generate.py`.

Run the app: `python index_documents.py test.pdf [--reindex] [--max-file-size-mb N] [--strategy {fixed,sentence,paragraph,all}]`
and `python search.py "query" [--top-k N] [--threshold S]`.

There is no separate lint/format/type step configured; correctness is enforced by
the test suite.

## Architecture (the non-obvious parts)

**Layering + injectable seams.** `doc_indexer/` is a package of single-purpose
modules; `index_documents.py` / `search.py` are thin argparse wrappers that call
`indexer.run` / `searcher.run`. The two external boundaries — Gemini and the DB —
are injected as `embedder_factory` and `connect_fn` parameters. Unit tests pass a
`DeterministicEmbedder` (bag-of-words 768-d unit vectors, in `conftest.py`) and/or
the real `database.connect`; production defaults are `build_gemini_embedder` and
`database.connect`. Preserve these seams when adding features.

**Ordering contract in `indexer.run` is load-bearing** (do not reorder): config
(secrets + size) → path/type validation → **size check via `stat()` before any
read/parse** → sha256 → connect → schema init/compat → **idempotency decision
before any Gemini call** → extract → chunk → embed → atomic store. This is what
makes oversized files reject before touching Gemini/DB, and already-indexed files
skip without embedding. Tests assert these short-circuits with spies.

**DB transactions: `connect()` uses `autocommit=True`** and every atomic
operation uses an explicit `with conn.transaction()` block. This is deliberate —
without autocommit, bare `SELECT`s open an implicit transaction and a later
`with conn.transaction()` nests as a *savepoint*, so inserts never commit and are
lost on `close()`. If you change connection handling, keep this invariant.

**pgvector usage.** Vectors are wrapped in `pgvector.Vector(...)` for both INSERT
and search params so they bind as `vector` (a plain list binds as `float8[]` and
the `<=>` operator then fails). `ensure_vector_ready` registers the type *after*
ensuring the extension exists (registration needs the type to be present);
`initialize_schema` defines all named constraints **inline in `CREATE TABLE`** so
a pre-existing incompatible table is detected by `check_schema_compatible` rather
than mutated.

**Chunking.** Each strategy in `chunking.py` yields character offset ranges into
`ExtractedText.full_text`; a shared `_finalize` maps offsets → `source_page(_end)`
via contiguous `page_spans`, strips text, computes `char_count` from the stored
text, enforces the `EMBED_MAX_CHARS` cap by deterministic subdivision (never
truncation), and assigns 0-based `chunk_index` per strategy. PDF extraction builds
`page_spans` (separators attributed to the preceding page); DOCX uses a single
`None` page span so `source_page` is always NULL.

**Single source of truth.** `constants.py` holds `EMBEDDING_MODEL`,
`EMBEDDING_DIM=768`, chunk params, and all DB object names. `embedding_model` is
written from that one constant (never a duplicated literal). Idempotency treats a
file as "already indexed" only when every requested strategy is present,
contiguous from 0, and all rows use the current `EMBEDDING_MODEL`; otherwise it
raises `IndexIntegrityError` requiring `--reindex`. Search filters to the current
model and separately reports filenames indexed under a different model.

**Errors → exit codes.** All user-facing failures subclass
`errors.DocIndexerError` with a stable `exit_code`; the CLI `main()` wrappers catch
it, print `Error: <message>`, and return that code. Catch specific exception types
(the code deliberately avoids broad `except Exception`); secrets are never placed
in messages (`connect()` never echoes the URL; the embedding error describer omits
any string that could contain a request URL).

## Gotchas

- `.env` is user-managed and git-ignored — never print, overwrite, or commit it.
- Gemini occasionally returns a spurious `400`; it is (correctly) classified
  non-transient and not retried — a re-run succeeds. Don't "fix" this by retrying
  4xx.
- Integration tests use fixed test `file_hash` values (`"a"*64`, etc.) and clean
  up after themselves; keep new DB tests hermetic the same way.
