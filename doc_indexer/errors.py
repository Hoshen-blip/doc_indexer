"""Exception hierarchy with stable, distinct non-zero exit codes.

Every user-facing failure raises a subclass of ``DocIndexerError``; the CLI
wrappers translate these into a printed message plus the carried ``exit_code``.
Messages must never contain secret values.
"""


class DocIndexerError(Exception):
    """Base class for all application errors. Default exit code is 1."""

    exit_code = 1


class ConfigError(DocIndexerError):
    """Missing/invalid configuration (e.g. required env var, size setting)."""

    exit_code = 2


class ValidationError(DocIndexerError):
    """Input path/type validation failure."""

    exit_code = 3


class FileSizeError(DocIndexerError):
    """Input file exceeds the configured maximum size."""

    exit_code = 4


class ExtractionError(DocIndexerError):
    """Failure while extracting text (corrupt/unsafe document)."""

    exit_code = 5


class EmptyTextError(DocIndexerError):
    """No usable text could be extracted from the document."""

    exit_code = 6


class ChunkingError(DocIndexerError):
    """Chunking produced no usable chunks or cannot make progress."""

    exit_code = 7


class EmbeddingError(DocIndexerError):
    """Embedding generation/validation failure (Gemini boundary)."""

    exit_code = 8


class DatabaseError(DocIndexerError):
    """Database connection or operation failure."""

    exit_code = 9


class SchemaIncompatibleError(DocIndexerError):
    """Existing database schema is incompatible with requirements."""

    exit_code = 10


class IndexIntegrityError(DocIndexerError):
    """Existing stored index for a file is incomplete/inconsistent."""

    exit_code = 11


class QueryError(DocIndexerError):
    """Invalid search query (e.g. empty/whitespace-only)."""

    exit_code = 12
