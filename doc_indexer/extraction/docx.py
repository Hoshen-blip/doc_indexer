"""DOCX extraction with ZIP-container safety validation.

DOCX is an Office Open XML ZIP container. Before parsing, the archive is
validated for corruption, encryption, path traversal, and unreasonable
uncompressed expansion (zip-bomb). Entries are never extracted to the
filesystem; python-docx reads them in memory.
"""
from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from ..cleaning import normalize_whitespace
from ..constants import DOCX_MAX_EXPANSION_RATIO, DOCX_MAX_UNCOMPRESSED_BYTES
from ..errors import EmptyTextError, ExtractionError
from ..models import ExtractedText, PageText

_ENCRYPTED_FLAG = 0x1


def _is_unsafe_name(name: str) -> bool:
    if name.startswith("/") or name.startswith("\\"):
        return True
    if ":" in name:  # Windows drive-letter style
        return True
    return any(part == ".." for part in PurePosixPath(name).parts)


def validate_container(path: Path) -> None:
    """Validate the DOCX archive; raise ExtractionError if unsafe/invalid."""
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            names = zf.namelist()
            total_uncompressed = 0
            total_compressed = 0
            for info in infos:
                if info.flag_bits & _ENCRYPTED_FLAG:
                    raise ExtractionError(
                        f"DOCX '{path.name}' is encrypted, which is not supported."
                    )
                if _is_unsafe_name(info.filename):
                    raise ExtractionError(
                        f"DOCX '{path.name}' contains an unsafe archive path: "
                        f"{info.filename!r}"
                    )
                total_uncompressed += info.file_size
                total_compressed += info.compress_size

            if total_uncompressed > DOCX_MAX_UNCOMPRESSED_BYTES:
                raise ExtractionError(
                    f"DOCX '{path.name}' uncompressed size ({total_uncompressed} bytes) "
                    "exceeds the safety limit."
                )
            if (
                total_compressed > 0
                and total_uncompressed / total_compressed > DOCX_MAX_EXPANSION_RATIO
            ):
                raise ExtractionError(
                    f"DOCX '{path.name}' has an unreasonable compression ratio "
                    "and was rejected as a potential zip bomb."
                )
            if "word/document.xml" not in names:
                raise ExtractionError(
                    f"DOCX '{path.name}' is missing 'word/document.xml' and is not a "
                    "valid document."
                )
    except zipfile.BadZipFile as exc:
        raise ExtractionError(f"DOCX '{path.name}' is not a valid ZIP archive: {exc}") from exc


def extract(path: Path) -> ExtractedText:
    """Extract ordered paragraph text from a validated DOCX."""
    validate_container(path)
    try:
        document = Document(str(path))
    except PackageNotFoundError as exc:
        raise ExtractionError(f"Could not open DOCX '{path.name}': {exc}") from exc

    paragraphs = [p.text.strip() for p in document.paragraphs]
    non_empty = [p for p in paragraphs if p]
    full_text = normalize_whitespace("\n\n".join(non_empty))

    if not full_text:
        raise EmptyTextError(f"No usable text was found in DOCX '{path.name}'.")

    pages = (PageText(page_number=None, text=full_text),)
    page_spans = ((None, 0, len(full_text)),)
    return ExtractedText(
        file_type="docx",
        pages=pages,
        full_text=full_text,
        page_spans=page_spans,
    )
