"""Shared pytest fixtures: generated documents, malformed archives, a
deterministic offline embedder, and database availability detection."""
from __future__ import annotations

import io
import math
import os
import zipfile
from pathlib import Path

import pytest
from dotenv import load_dotenv

from doc_indexer.constants import EMBEDDING_DIM
from tests.fixtures import generate

# Load the local .env so integration/live tests can reach real services when
# credentials are present. Values are used, never printed by the test suite.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


# --- Well-formed generated documents -----------------------------------------

@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("docs") / "sample.pdf"
    return generate.build_sample_pdf(path)


@pytest.fixture(scope="session")
def no_text_pdf(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("docs") / "no_text.pdf"
    return generate.build_no_text_pdf(path)


@pytest.fixture(scope="session")
def sample_docx(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("docs") / "sample.docx"
    return generate.build_sample_docx(path)


# --- Malformed / unsafe archives ---------------------------------------------

@pytest.fixture
def corrupt_pdf(tmp_path) -> Path:
    p = tmp_path / "corrupt.pdf"
    p.write_bytes(b"%PDF-1.4 this is not a real pdf body \x00\x01\x02")
    return p


@pytest.fixture
def corrupt_docx(tmp_path) -> Path:
    p = tmp_path / "corrupt.docx"
    p.write_bytes(b"this is definitely not a zip archive")
    return p


@pytest.fixture
def traversal_docx(tmp_path) -> Path:
    """A ZIP with a path-traversal entry name."""
    p = tmp_path / "traversal.docx"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<document/>")
        zf.writestr("../evil.xml", "malicious")
    p.write_bytes(buf.getvalue())
    return p


@pytest.fixture
def zipbomb_docx(tmp_path) -> Path:
    """A ZIP whose uncompressed/compressed ratio is unreasonably high."""
    p = tmp_path / "bomb.docx"
    buf = io.BytesIO()
    payload = ("a" * (4 * 1024 * 1024)).encode("ascii")  # 4 MiB, highly compressible
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", payload)
    p.write_bytes(buf.getvalue())
    return p


# --- Deterministic offline embedder ------------------------------------------

class DeterministicEmbedder:
    """Offline embedder producing 768-dim L2-normalized bag-of-words vectors.

    Texts sharing words get higher cosine similarity, which is enough to verify
    search ordering without calling the real Gemini API. Implements the same
    interface as ``embeddings.Embedder``.
    """

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in text.lower().split():
            vec[hash(token) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            # Non-empty inputs always have tokens; guard anyway.
            vec[0] = 1.0
            norm = 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vector(text)


@pytest.fixture
def deterministic_embedder() -> DeterministicEmbedder:
    return DeterministicEmbedder()


# --- Database availability ----------------------------------------------------

def _database_available() -> bool:
    url = os.environ.get("POSTGRES_URL")
    if not url:
        return False
    try:
        import psycopg

        with psycopg.connect(url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


DATABASE_AVAILABLE = _database_available()

requires_database = pytest.mark.skipif(
    not DATABASE_AVAILABLE,
    reason="POSTGRES_URL not set or database not reachable",
)


def _gemini_key_present() -> bool:
    key = os.environ.get("GEMINI_API_KEY", "")
    return bool(key) and key != "your_gemini_api_key_here"


GEMINI_KEY_PRESENT = _gemini_key_present()

requires_gemini = pytest.mark.skipif(
    not GEMINI_KEY_PRESENT, reason="GEMINI_API_KEY not set (real key required)"
)
