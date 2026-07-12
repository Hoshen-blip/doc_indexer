"""Tests for embedding normalization, validation, batching, and retry."""
import math

import httpx
import pytest
from google.genai import errors as genai_errors

from doc_indexer import embeddings
from doc_indexer.constants import EMBEDDING_DIM, TASK_TYPE_DOCUMENT, TASK_TYPE_QUERY
from doc_indexer.errors import EmbeddingError


# ---- fakes -------------------------------------------------------------------

class _FakeEmbedding:
    def __init__(self, values):
        self.values = values


class _FakeResponse:
    def __init__(self, vectors):
        self.embeddings = [_FakeEmbedding(v) for v in vectors]


class _FakeModels:
    def __init__(self, behavior):
        self._behavior = behavior
        self.calls = []

    def embed_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return self._behavior(contents, config)


class _FakeClient:
    def __init__(self, behavior):
        self.models = _FakeModels(behavior)


def _unit_like(n, dim=EMBEDDING_DIM):
    """Return n distinct non-zero 768-vectors."""
    out = []
    for i in range(n):
        v = [0.0] * dim
        v[i % dim] = float(i + 1)
        out.append(v)
    return out


def _echo_behavior(contents, config):
    # Return one simple non-zero vector per input, encoding its position.
    vectors = []
    for idx, _text in enumerate(contents):
        v = [0.0] * EMBEDDING_DIM
        v[0] = 1.0
        v[1] = float(idx + 1)
        vectors.append(v)
    return _FakeResponse(vectors)


# ---- normalization / validation ----------------------------------------------

def test_normalize_unit_length():
    vec = [0.0] * EMBEDDING_DIM
    vec[0], vec[1] = 3.0, 4.0
    out = embeddings.l2_normalize(vec)
    assert math.isclose(math.sqrt(sum(x * x for x in out)), 1.0, rel_tol=1e-9)
    assert math.isclose(out[0], 0.6) and math.isclose(out[1], 0.8)


def test_normalize_wrong_dimension():
    with pytest.raises(EmbeddingError):
        embeddings.l2_normalize([1.0, 2.0, 3.0])


def test_normalize_nan_rejected():
    vec = [0.0] * EMBEDDING_DIM
    vec[0] = float("nan")
    with pytest.raises(EmbeddingError):
        embeddings.l2_normalize(vec)


def test_normalize_inf_rejected():
    vec = [0.0] * EMBEDDING_DIM
    vec[0] = float("inf")
    with pytest.raises(EmbeddingError):
        embeddings.l2_normalize(vec)


def test_normalize_zero_norm_rejected():
    with pytest.raises(EmbeddingError):
        embeddings.l2_normalize([0.0] * EMBEDDING_DIM)


# ---- GeminiEmbedder batching -------------------------------------------------

def test_embed_documents_batches_and_preserves_order():
    client = _FakeClient(_echo_behavior)
    emb = embeddings.GeminiEmbedder(client, sleep_fn=lambda s: None)
    texts = [f"text {i}" for i in range(40)]
    vectors = emb.embed_documents(texts)
    assert len(vectors) == 40
    # Two batches of 32 and 8.
    assert [len(c["contents"]) for c in client.models.calls] == [32, 8]
    # Order preserved: position encoding recoverable after normalization.
    for i, v in enumerate(vectors):
        assert len(v) == EMBEDDING_DIM
        # v[1]/v[0] preserves (idx+1)/1 ratio within each batch.
        batch_idx = i % 32
        assert math.isclose(v[1] / v[0], float(batch_idx + 1), rel_tol=1e-6)


def test_embed_documents_uses_document_task_type():
    client = _FakeClient(_echo_behavior)
    emb = embeddings.GeminiEmbedder(client, sleep_fn=lambda s: None)
    emb.embed_documents(["hello"])
    assert client.models.calls[0]["config"].task_type == TASK_TYPE_DOCUMENT


def test_embed_query_uses_query_task_type_and_normalizes():
    client = _FakeClient(_echo_behavior)
    emb = embeddings.GeminiEmbedder(client, sleep_fn=lambda s: None)
    out = emb.embed_query("a query")
    assert client.models.calls[0]["config"].task_type == TASK_TYPE_QUERY
    assert math.isclose(math.sqrt(sum(x * x for x in out)), 1.0, rel_tol=1e-9)


def test_dimension_mismatch_in_response_rejected():
    client = _FakeClient(lambda c, cfg: _FakeResponse([[0.1] * 500 for _ in c]))
    emb = embeddings.GeminiEmbedder(client, sleep_fn=lambda s: None)
    with pytest.raises(EmbeddingError):
        emb.embed_documents(["x"])


def test_nan_in_response_rejected():
    def behavior(contents, config):
        v = [0.0] * EMBEDDING_DIM
        v[0] = float("nan")
        return _FakeResponse([v for _ in contents])

    emb = embeddings.GeminiEmbedder(_FakeClient(behavior), sleep_fn=lambda s: None)
    with pytest.raises(EmbeddingError):
        emb.embed_documents(["x"])


def test_missing_embedding_count_rejected():
    # Response returns fewer embeddings than inputs.
    client = _FakeClient(lambda c, cfg: _FakeResponse(_unit_like(1)))
    emb = embeddings.GeminiEmbedder(client, sleep_fn=lambda s: None)
    with pytest.raises(EmbeddingError):
        emb.embed_documents(["a", "b"])


# ---- retry / error classification --------------------------------------------

def test_transient_error_is_retried_then_succeeds():
    calls = {"n": 0}
    sleeps = []

    def behavior(contents, config):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("temporary network failure")
        return _echo_behavior(contents, config)

    emb = embeddings.GeminiEmbedder(_FakeClient(behavior), sleep_fn=sleeps.append)
    out = emb.embed_documents(["x"])
    assert len(out) == 1
    assert calls["n"] == 3
    assert len(sleeps) == 2  # retried twice before success


def test_transient_error_exhausts_retries():
    def behavior(contents, config):
        raise httpx.ConnectError("always down")

    emb = embeddings.GeminiEmbedder(_FakeClient(behavior), sleep_fn=lambda s: None)
    with pytest.raises(EmbeddingError):
        emb.embed_documents(["x"])


def test_non_transient_error_not_retried():
    sleeps = []

    def behavior(contents, config):
        raise genai_errors.ClientError(400, {"error": {"message": "bad request"}})

    emb = embeddings.GeminiEmbedder(_FakeClient(behavior), sleep_fn=sleeps.append)
    with pytest.raises(EmbeddingError):
        emb.embed_documents(["x"])
    assert sleeps == []  # never retried


def test_auth_error_not_retried():
    def behavior(contents, config):
        raise genai_errors.ClientError(401, {"error": {"message": "invalid api key"}})

    emb = embeddings.GeminiEmbedder(_FakeClient(behavior), sleep_fn=lambda s: None)
    with pytest.raises(EmbeddingError):
        emb.embed_documents(["x"])


def test_rate_limit_is_transient():
    calls = {"n": 0}

    def behavior(contents, config):
        calls["n"] += 1
        if calls["n"] < 2:
            raise genai_errors.ClientError(429, {"error": {"message": "rate limit"}})
        return _echo_behavior(contents, config)

    emb = embeddings.GeminiEmbedder(_FakeClient(behavior), sleep_fn=lambda s: None)
    out = emb.embed_documents(["x"])
    assert len(out) == 1
    assert calls["n"] == 2
