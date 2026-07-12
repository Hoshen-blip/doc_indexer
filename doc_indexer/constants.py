"""Central constants and single-source-of-truth identifiers.

Keeping model id, dimensions, chunking parameters, and database object names in
one module avoids duplicated string literals drifting apart across the codebase.
"""

# --- Embedding model (single source of truth) --------------------------------
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768

# Gemini task types (google-genai EmbedContentConfig.task_type values).
TASK_TYPE_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_TYPE_QUERY = "RETRIEVAL_QUERY"

# --- Chunking parameters (characters) ----------------------------------------
FIXED_CHUNK_SIZE = 1000
FIXED_CHUNK_OVERLAP = 200  # must be < FIXED_CHUNK_SIZE
SENTENCE_TARGET_CHARS = 1000
PARAGRAPH_MAX_CHARS = 2000
# Conservative upper bound on characters per chunk. gemini-embedding-001 accepts
# up to 2048 input tokens; 6000 characters keeps typical prose safely under that
# limit. Chunks larger than this are subdivided (never truncated) using a
# deterministic fixed-size rule. This is the documented "content exceeds model
# input constraint" subdivision rule.
EMBED_MAX_CHARS = 6000

# --- Embedding request behavior ----------------------------------------------
EMBED_BATCH_SIZE = 32
MAX_RETRIES = 3
RETRY_BASE_DELAY = 1.0  # seconds; exponential backoff base

# --- File-size configuration -------------------------------------------------
DEFAULT_MAX_FILE_SIZE_MB = 50
BYTES_PER_MIB = 1024 * 1024

# --- Search defaults ---------------------------------------------------------
DEFAULT_TOP_K = 5

# --- Supported input types ---------------------------------------------------
# Maps lowercased file extension -> stored file_type value.
SUPPORTED_EXTENSIONS = {".pdf": "pdf", ".docx": "docx"}
VALID_STRATEGIES = ("fixed", "sentence", "paragraph")

# --- Database object names ---------------------------------------------------
TABLE_NAME = "document_chunks"
HNSW_INDEX_NAME = "document_chunks_embedding_hnsw_idx"
FILE_HASH_INDEX_NAME = "document_chunks_file_hash_idx"
UNIQUE_CONSTRAINT_NAME = "uq_document_chunks_identity"

# --- DOCX container safety limits --------------------------------------------
# Reject archives whose total uncompressed size or expansion ratio is
# unreasonable (zip-bomb protection).
DOCX_MAX_UNCOMPRESSED_BYTES = 500 * 1024 * 1024
DOCX_MAX_EXPANSION_RATIO = 200
