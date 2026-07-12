# security_audit.md

## Security Audit Summary

This project is a **local command-line tool**, not a network-facing web
application. It is operated by a trusted user who supplies the input file and the
credentials in a local `.env`. There is no authentication surface, no session
handling, no multi-tenant data, and no HTTP endpoints. The relevant attack
surface is therefore: (a) handling of secrets (`GEMINI_API_KEY`, `POSTGRES_URL`),
(b) parsing of untrusted document files (PDF/DOCX), (c) SQL construction, and
(d) information disclosure through errors/logs. All four were reviewed against
the code as committed.

The tool handles secrets safely (loaded from a git-ignored `.env`, never printed
or logged, missing-variable errors name only the variable), uses fully
parameterized SQL for all data/user values, validates document containers before
parsing (including DOCX zip-bomb and path-traversal defenses), enforces a
pre-parse file-size limit via filesystem metadata, and writes atomically so a
failed run leaves no partial rows.

## Risk Rating

**Low.** No critical or high-severity issues were found. The residual items are
hardening/robustness notes appropriate to a single-user local tool.

## Production Readiness

**READY WITH CONDITIONS** — "production" here means distribution/use as a local
CLI. It is safe to use provided the operator keeps their real `.env` private (it
is already git-ignored) and runs against a database they control. No changes are
required before use; the items below are optional hardening.

## Security Issues

### S001 — DOCX absolute uncompressed-size ceiling permits large in-memory parse
Severity: Low
Production classification: Acceptable for MVP
Area: File Uploads / Abuse Protection
Where it appears: `doc_indexer/constants.py` (`DOCX_MAX_UNCOMPRESSED_BYTES = 500 MiB`,
`DOCX_MAX_EXPANSION_RATIO = 200`), enforced in `doc_indexer/extraction/docx.py:validate_container`
Risk: A crafted DOCX near the input byte-size limit with a compression ratio just
under 200× could still expand `word/document.xml` to a few hundred MiB, which
python-docx/lxml parse fully in memory — potential high memory use.
Attack scenario: A user is tricked into indexing a malicious ~50 MiB DOCX whose
`document.xml` inflates to ~400–500 MiB, spiking memory.
Recommendation: This is bounded by both the input file-size limit (default 50 MiB
compressed) and the 200× ratio + 500 MiB absolute caps, so it cannot be
unbounded. For stricter environments, lower `DOCX_MAX_UNCOMPRESSED_BYTES` (e.g.
to 100 MiB). Accepted as-is for a single-user local tool; documented.
Verification: Attempt to index a DOCX whose `document.xml` uncompressed size
exceeds the configured ceiling and confirm it is rejected with `ExtractionError`
(covered by `tests/test_extraction_docx.py::test_zipbomb_rejected`).

### S002 — Chained exception tracebacks retain the original library error (info only)
Severity: Low
Production classification: Acceptable for MVP
Area: Logging / Error Handling
Where it appears: `raise ... from exc` throughout (`database.py`, `embeddings.py`,
`extraction/*.py`)
Risk: `from exc` preserves the original exception in the traceback chain. The CLI
only prints the sanitized user-facing message (not the chain), but a stack trace
would appear if an *unhandled* exception type escaped.
Attack scenario: Not exploitable for secret disclosure — `connect()` never puts
the URL in its message, and the network-error describer omits the exception
string. Low residual risk of internal detail exposure on an unexpected error.
Recommendation: None required. The CLI wrappers catch `DocIndexerError` and print
only its message; keep it that way.
Verification: Trigger a DB connect failure with a bad `POSTGRES_URL` and confirm
the printed message does not contain the URL, host, or password.

## Authentication and Authorization Review
Not applicable. This is a local CLI with no login, sessions, tokens, roles, or
multi-user data. Access control is delegated to the operating system (file
permissions) and to PostgreSQL (the credentials in `POSTGRES_URL`).

## Input Validation Review
Strong. Input path is validated (exists, regular file, readable, supported
extension) before use. File size is checked from filesystem metadata **before**
any read/parse/network/DB work. Configuration values are validated (size must be
finite/positive; NaN/±inf/empty/non-numeric rejected). Document containers are
validated before parsing. No user input is interpolated into SQL.

## API Security Review
Not applicable (no exposed API). The only external calls are outbound to the
Gemini API using the official SDK.

## Secrets and Environment Variables Review
Safe. `GEMINI_API_KEY` and `POSTGRES_URL` are loaded from a local `.env`
(git-ignored and confirmed untracked). They are never printed or logged. Missing
required variables produce an error that names only the variable, never other
values. `.env.example` contains only placeholders. No hardcoded secrets in source
or tests (test files use obvious dummy values, and one dummy password exists
specifically to assert it is *not* leaked).

## Database Security Review
All data/user values (filenames, chunk text, file hashes, query vectors,
strategies, sizes) are bound as SQL parameters. Object identifiers in SQL come
only from internal constants, never user input. Writes are atomic within a single
transaction; failures roll back with no partial rows. Schema is validated for
compatibility before existing data is treated as authoritative, and incompatible
schemas are reported rather than silently altered.

## Client vs Server Trust Boundary Review
Not applicable (no client/server split).

## Abuse and Rate Limiting Review
Not applicable for a local CLI. Outbound Gemini calls use bounded retries with
exponential backoff on transient errors only, so the tool does not hammer the API
on failure. Batch size is bounded (32).

## Logging and Error Handling Review
Logs go to stderr and contain no secrets. Error messages are user-facing and
sanitized: connection failures do not echo the URL; network-error descriptions
omit any exception string that could carry a request URL; the missing-secret
error names only the variable. Unexpected PDF parser errors are wrapped as
`ExtractionError` with a clear message and non-zero exit code.

## Dependency and Configuration Review
Dependencies are reputable and version-bounded: `pypdf`, `python-docx`,
`google-genai`, `psycopg[binary]`, `pgvector`, `python-dotenv` (runtime);
`pytest`, `reportlab` (dev). `psycopg[binary]` bundles libpq. No unmaintained or
known-critical packages. No lockfile is used, but bounded ranges provide
reasonable reproducibility for a Python 3.11 environment.

## Production Security Checklist
- [x] Authentication is enforced server-side — N/A (local CLI; OS + PostgreSQL creds)
- [x] Authorization checks exist for protected data/actions — N/A (single user)
- [x] Object-level ownership checks are enforced — N/A
- [x] Server-side input validation exists for user inputs — Yes (path/type/size/config/containers)
- [x] No secrets are exposed in client code — Yes (no client; not logged/printed)
- [x] Environment variables are correctly separated — Yes (`.env` secret; `.env.example` placeholders)
- [x] Database access rules are safe — Yes (parameterized SQL, atomic writes)
- [x] Sensitive API responses are minimized — N/A
- [x] Error messages do not leak internals — Yes (sanitized; no secrets)
- [x] Rate limiting is added where needed — Bounded retry/backoff on outbound Gemini
- [x] File uploads are restricted if relevant — Yes (type + size + container safety)
- [x] HTTPS and secure cookies are configured — N/A (Gemini SDK uses HTTPS)
- [x] Dependencies have no obvious critical risks — Yes

## Must-Fix Before Production
None.

## Acceptable MVP Risks
- S001 (DOCX uncompressed ceiling) — bounded by input-size + ratio + absolute
  caps; acceptable for a single-user local tool.
- S002 (chained tracebacks) — not exploitable for secret disclosure; CLI prints
  only sanitized messages.

## Assumptions
- The tool is run by a trusted operator on their own machine against a database
  they control; the input document, while parsed defensively, is chosen by that
  operator.
- `POSTGRES_URL` points at a database the operator is authorized to use.

## Final Security Verdict
**PASS** — No critical or high issues. Secrets management, SQL safety, input/
container validation, transaction integrity, and error handling all hold up for
this local CLI. The two low-severity items are documented, bounded, and
acceptable.
