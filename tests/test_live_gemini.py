"""Live Gemini smoke test (real API). Skipped without a real GEMINI_API_KEY.

Network unavailability is treated as an environmental skip; a genuine dimension
mismatch or auth failure surfaces as a real failure.
"""
import math
import os

import httpx
import pytest

from doc_indexer.constants import EMBEDDING_DIM
from doc_indexer.embeddings import build_gemini_embedder
from tests.conftest import GEMINI_KEY_PRESENT

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not GEMINI_KEY_PRESENT, reason="real GEMINI_API_KEY required"),
]


def test_real_document_embedding_is_768_and_normalized():
    embedder = build_gemini_embedder(os.environ["GEMINI_API_KEY"])
    try:
        vectors = embedder.embed_documents(["Photosynthesis converts sunlight into energy."])
    except (httpx.HTTPError, TimeoutError, ConnectionError) as exc:
        pytest.skip(f"network unavailable for live Gemini test: {exc}")
    assert len(vectors) == 1
    assert len(vectors[0]) == EMBEDDING_DIM
    norm = math.sqrt(sum(x * x for x in vectors[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_real_query_embedding_is_768():
    embedder = build_gemini_embedder(os.environ["GEMINI_API_KEY"])
    try:
        vec = embedder.embed_query("how do plants make energy")
    except (httpx.HTTPError, TimeoutError, ConnectionError) as exc:
        pytest.skip(f"network unavailable for live Gemini test: {exc}")
    assert len(vec) == EMBEDDING_DIM
