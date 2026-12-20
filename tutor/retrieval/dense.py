"""Task 3: meaning search with embeddings.

Level 1: cosine_similarity            -> how close are two lists of numbers?
Level 2: DenseRetriever.build/search  -> embed every chunk once, then find the closest to the question
Level 3: caching, other models, and combining with BM25 (reciprocal_rank_fusion)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """cos(angle between a and b) = (a . b) / (|a| * |b|).  1 = same direction, 0 = unrelated.
    Return 0.0 if either vector is all zeros."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0                      # a zero vector has no direction
    return float(np.dot(a, b) / (na * nb))


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Divide every row by its length so each row has length 1 (rows of zeros stay zero).
    After this, cosine similarity is just a dot product."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0             # zero rows stay zero instead of becoming NaN
    return matrix / norms


# ----------------------------------------------------------------------------
# The embedding model (given)
# ----------------------------------------------------------------------------
class SentenceTransformerEncoder:
    """Turns a list of texts into a (len(texts), dim) numpy array."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=batch_size,
                                            show_progress_bar=show_progress, convert_to_numpy=True))


# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
class DenseRetriever:
    name = "dense"

    def __init__(self, chunks, encoder, cache_dir: Path | None = None, query_prefix: str = ""):
        self.chunks = chunks
        self.encoder = encoder
        self.cache_dir = cache_dir
        self.query_prefix = query_prefix  # some models (e.g. bge, e5) want a prefix on queries
        self.matrix = self.build()

    def build(self) -> np.ndarray:
        """Embed the index_text() of every chunk and return the row-normalized matrix.
        (Level 3: load from / save to a cache file so we don't recompute every run.)"""
        # Level 3: the cache file name is a fingerprint of the model + every chunk's text, so
        # changing either gives a new file instead of silently reusing stale embeddings.
        path = self._cache_path()
        if path is not None and path.exists():
            matrix = np.load(path)
            if matrix.shape[0] == len(self.chunks):     # guard against a damaged file
                return matrix

        texts = [c.index_text() for c in self.chunks]
        matrix = normalize_rows(self.encoder.encode(texts, show_progress=True))

        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, matrix)
        return matrix

    def _cache_path(self) -> Path | None:
        """A cache file name that changes whenever the model or the chunks change."""
        if self.cache_dir is None:
            return None
        h = hashlib.md5()
        h.update(getattr(self.encoder, "model_name", type(self.encoder).__name__).encode())
        for c in self.chunks:
            h.update(c.id.encode())
            h.update(c.index_text().encode())
        return Path(self.cache_dir) / f"{h.hexdigest()[:16]}.npy"

    def search(self, query: str, k: int = 5):
        """Return [(chunk, similarity), ...] for the k most similar chunks, best first."""
        q = self.encoder.encode([self.query_prefix + query])[0]
        q = normalize_rows(q.reshape(1, -1))[0]       # the query must be unit length too
        sims = self.matrix @ q                        # all ~1,100 cosine similarities at once
        top = np.argsort(-sims, kind="stable")[:k]
        return [(self.chunks[i], float(sims[i])) for i in top]


# ----------------------------------------------------------------------------
# Level 3: a first taste of hybrid search (Week 3 goes much further)
# ----------------------------------------------------------------------------
def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Combine several ranked lists of chunk ids into one.

    Each list gives every id it contains a score of 1 / (k + rank), with rank starting at 1.
    An id's final score is the sum over all lists. Return (id, score) sorted best first
    (ties: the id that appeared first in the earliest list wins).
    """
    scores: dict[str, float] = {}       # dicts keep insertion order = order first seen
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    # sorted() is stable, so equal scores keep their first-seen order
    return sorted(scores.items(), key=lambda item: -item[1])


class HybridRetriever:
    """BM25 + dense, merged with reciprocal rank fusion (given; uses your function)."""
    name = "hybrid"

    def __init__(self, bm25_retriever, dense_retriever, depth: int = 30):
        self.a, self.b, self.depth = bm25_retriever, dense_retriever, depth
        self.by_id = {c.id: c for c in bm25_retriever.chunks}

    def search(self, query: str, k: int = 5):
        ra = [c.id for c, _ in self.a.search(query, self.depth)]
        rb = [c.id for c, _ in self.b.search(query, self.depth)]
        return [(self.by_id[cid], s) for cid, s in reciprocal_rank_fusion([ra, rb])[:k]]
