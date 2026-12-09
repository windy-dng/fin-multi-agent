"""Shared Chinese tokenization, 1,024-dimensional embeddings and rank fusion."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import unicodedata
from collections.abc import Hashable, Mapping, Sequence
from functools import lru_cache
from typing import TypeVar

import httpx
import jieba

from app.core.config import get_settings

DIMENSIONS = 1024
FINANCIAL_TERMS = (
    "资本开支",
    "经营性现金流",
    "经营活动现金流",
    "自由现金流",
    "现金短债比",
    "债务契约",
    "在建工程",
    "产能扩张",
    "资产负债率",
    "授信敞口",
    "风险分类",
    "归母净利润",
    "拨备覆盖率",
    "短期借款",
    "抵质押",
    "资本充足率",
    "偿债压力",
    "货币资金",
    "应收账款",
    "存货跌价",
)
DocID = TypeVar("DocID", bound=Hashable)


@lru_cache(maxsize=1)
def _tokenizer() -> jieba.Tokenizer:
    tokenizer = jieba.Tokenizer()
    for word in FINANCIAL_TERMS:
        tokenizer.add_word(word, freq=100_000)
    return tokenizer


def tokenize(text: str) -> list[str]:
    """Return lowercase lexemes safe for both simple tsvector and tsquery."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [
        token
        for segment in _tokenizer().cut(normalized, HMM=False)
        for token in re.findall(r"[^\W_]+", segment)
    ]


def _normalized(vector: Sequence[float]) -> list[float]:
    if len(vector) != DIMENSIONS:
        raise ValueError(f"Expected a {DIMENSIONS}-dimensional embedding")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or not norm:
        raise ValueError("Embedding must be finite and non-zero")
    return [value / norm for value in vector]


@lru_cache(maxsize=1024)
def deterministic_embedding(text: str) -> tuple[float, ...]:
    """Feature-hash words and adjacent characters into a reproducible demo vector."""
    words = tokenize(text)
    if not words:
        raise ValueError("Embedding input contains no searchable text")
    vector = [0.0] * DIMENSIONS
    for word in words:
        # Distinct prefixes separate whole-term and character-bigram features.
        features = [(f"w:{word}", 2.0)]
        features.extend((f"b:{word[i : i + 2]}", 1.0) for i in range(len(word) - 1))
        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % DIMENSIONS
            vector[index] += weight if digest[4] & 1 else -weight
    return tuple(_normalized(vector))


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Use a configured OpenAI-compatible /embeddings endpoint or local feature hash.

    Errors from a configured endpoint propagate so seed and query vectors cannot
    silently switch embedding spaces. Reseed after changing the model.
    """
    if not texts:
        return []
    settings = get_settings()
    if not settings.embedding_base_url:
        return await asyncio.to_thread(lambda: [list(deterministic_embedding(t)) for t in texts])
    headers = {}
    if settings.embedding_api_key:
        headers["Authorization"] = f"Bearer {settings.embedding_api_key.get_secret_value()}"
    url = f"{str(settings.embedding_base_url).rstrip('/')}/embeddings"
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
        response = await client.post(url, json={"model": settings.embedding_model, "input": texts})
        response.raise_for_status()
    items = sorted(response.json()["data"], key=lambda item: item["index"])
    if [item["index"] for item in items] != list(range(len(texts))):
        raise ValueError("Embedding response has missing or duplicate input indices")
    return [_normalized(item["embedding"]) for item in items]


def compute_rrf_fusion(
    dense_ranks: Sequence[DocID] | Mapping[DocID, int],
    sparse_ranks: Sequence[DocID] | Mapping[DocID, int],
    k: int = 60,
) -> dict[DocID, float]:
    """Combine ordered IDs or explicit 1-based ranks into a descending score map.

    Each channel contributes 1/(k + rank) once per document. Equal totals
    retain their first appearance in the dense list, then the sparse list.
    """
    if k < 0:
        raise ValueError("RRF k must be non-negative")
    scores: dict[DocID, float] = {}
    for ranking in (dense_ranks, sparse_ranks):
        ranks = (
            ranking
            if isinstance(ranking, Mapping)
            else {key: rank for rank, key in enumerate(dict.fromkeys(ranking), 1)}
        )
        for key, rank in ranks.items():
            if not isinstance(rank, int) or rank < 1:
                raise ValueError("RRF ranks must be positive integers")
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda pair: pair[1], reverse=True))
