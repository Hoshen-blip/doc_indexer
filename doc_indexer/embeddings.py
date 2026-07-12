"""Gemini embedding generation with validation, normalization, batching, and
bounded retries.

All vectors are validated (exactly 768 finite values) and L2-normalized so that
cosine distance in pgvector is consistent between stored chunks and queries.
The class never returns placeholder, zero, or substitute vectors: any failure
raises ``EmbeddingError`` with per-chunk attribution where relevant.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Protocol, Sequence

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .constants import (
    EMBED_BATCH_SIZE,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    MAX_RETRIES,
    RETRY_BASE_DELAY,
    TASK_TYPE_DOCUMENT,
    TASK_TYPE_QUERY,
)
from .errors import EmbeddingError

_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


def validate_embedding(vec: Sequence[float]) -> None:
    """Raise EmbeddingError unless ``vec`` has exactly 768 finite values."""
    if len(vec) != EMBEDDING_DIM:
        raise EmbeddingError(
            f"Embedding has {len(vec)} dimensions, expected {EMBEDDING_DIM}."
        )
    if not all(math.isfinite(x) for x in vec):
        raise EmbeddingError("Embedding contains non-finite (NaN or infinite) values.")


def l2_normalize(vec: Sequence[float]) -> list[float]:
    """Validate and L2-normalize a vector to unit length."""
    validate_embedding(vec)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        raise EmbeddingError("Embedding has zero norm and cannot be normalized.")
    return [x / norm for x in vec]


class Embedder(Protocol):
    """Interface used by the indexer/searcher so tests can inject a fake."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _TRANSIENT_STATUS
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return False


def _describe(exc: BaseException) -> str:
    """Produce a safe, secret-free description of an API/network error."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403):
            kind = "authentication/authorization failed"
        elif code == 429:
            kind = "rate limited"
        elif code is not None and code >= 500:
            kind = "server error"
        else:
            kind = "request rejected"
        return f"Gemini API {kind} (status {code})"
    # For network/transport errors, avoid echoing the exception string, which may
    # contain a request URL; the type name is enough and cannot leak a secret.
    return f"{type(exc).__name__} while contacting the embedding service"


class GeminiEmbedder:
    """Embedder backed by the official google-genai client."""

    def __init__(
        self,
        client: object,
        model: str = EMBEDDING_MODEL,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self._client = client
        self._model = model
        self._sleep = sleep_fn

    def _call_with_retry(self, contents: list[str], config: object) -> object:
        last: BaseException | None = None
        for attempt in range(MAX_RETRIES):
            try:
                return self._client.models.embed_content(
                    model=self._model, contents=list(contents), config=config
                )
            except (
                genai_errors.APIError,
                httpx.HTTPError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                if not _is_transient(exc):
                    raise EmbeddingError(_describe(exc)) from exc
                last = exc
                if attempt < MAX_RETRIES - 1:
                    self._sleep(RETRY_BASE_DELAY * (2**attempt))
        raise EmbeddingError(
            f"Embedding request failed after {MAX_RETRIES} attempts: {_describe(last)}"
        ) from last

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        config = types.EmbedContentConfig(
            task_type=task_type, output_dimensionality=EMBEDDING_DIM
        )
        response = self._call_with_retry(texts, config)
        embeddings_out = getattr(response, "embeddings", None)
        if embeddings_out is None:
            raise EmbeddingError("Gemini response contained no embeddings.")
        vectors = [list(e.values) for e in embeddings_out]
        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Gemini returned {len(vectors)} embeddings for {len(texts)} inputs."
            )
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            vectors = self._embed_batch(batch, TASK_TYPE_DOCUMENT)
            for offset, vec in enumerate(vectors):
                try:
                    results.append(l2_normalize(vec))
                except EmbeddingError as exc:
                    raise EmbeddingError(
                        f"Invalid embedding for chunk index {start + offset}: {exc}"
                    ) from exc
        return results

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed_batch([text], TASK_TYPE_QUERY)
        return l2_normalize(vectors[0])


def build_gemini_embedder(api_key: str) -> GeminiEmbedder:
    """Construct a GeminiEmbedder with a real google-genai client."""
    client = genai.Client(api_key=api_key)
    return GeminiEmbedder(client)
