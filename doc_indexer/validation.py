"""Input path/type/size validation and file hashing.

All checks use filesystem metadata where possible; the size limit is enforced
via ``stat()`` before the file is ever read or handed to a parser.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .constants import SUPPORTED_EXTENSIONS
from .errors import FileSizeError, ValidationError

_HASH_CHUNK_BYTES = 64 * 1024


def resolve_file_type(path: Path) -> str:
    """Map a path's extension to a stored file_type ('pdf'/'docx')."""
    ext = path.suffix.lower()
    file_type = SUPPORTED_EXTENSIONS.get(ext)
    if file_type is None:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValidationError(
            f"Unsupported file type '{path.suffix}'. Supported extensions: {supported}"
        )
    return file_type


def validate_input_path(path: Path) -> str:
    """Validate the input path and return its file_type.

    Checks existence, regular-file, readability, and supported extension.
    """
    if not path.exists():
        raise ValidationError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise ValidationError(f"Input path is not a regular file: {path}")
    file_type = resolve_file_type(path)
    try:
        with path.open("rb"):
            pass
    except OSError as exc:
        raise ValidationError(f"Input file is not readable: {path} ({exc.strerror})")
    return file_type


def file_size_bytes(path: Path) -> int:
    """Return the original file size from filesystem metadata (no read)."""
    return path.stat().st_size


def check_size_within_limit(size: int, limit_bytes: int) -> None:
    """Raise FileSizeError if ``size`` exceeds ``limit_bytes`` (equal is allowed)."""
    if size > limit_bytes:
        raise FileSizeError(
            f"File size {size} bytes exceeds the configured maximum of "
            f"{limit_bytes} bytes."
        )


def sha256_of_file(path: Path) -> str:
    """Compute the SHA-256 of the original file bytes as 64-char lowercase hex."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
            h.update(block)
    return h.hexdigest()
