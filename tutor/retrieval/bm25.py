"""Task 2: keyword search, built from scratch.

Level 1: tokenize + overlap_score  -> "how many question words appear in this chunk?"
Level 2: BM25                      -> the three common-sense rules, as a formula
Level 3: BM25 with a fast matrix version + tuning k1 and b (see task2 Level 3)
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in", "on", "for",
    "and", "or", "it", "this", "that", "with", "as", "by", "at", "from", "we", "you", "i",
    "how", "what", "why", "when", "which", "do", "does", "can", "if", "then", "so", "its",
    "there", "their", "these", "those", "will", "would", "should", "into", "than", "not", "but",
    "me", "my", "our", "us", "use", "using",
}


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Turn text into a list of lowercase word tokens.

    - lowercase everything
    - a token is a run of letters/digits (regex [a-z0-9]+); everything else separates tokens
    - drop tokens that are in STOPWORDS
    tokenize("What is the Fenwick tree? O(log n)!") -> ["fenwick", "tree", "o", "log", "n"]
    """
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def overlap_score(query_tokens: list[str], doc_tokens: list[str]) -> int:
    """The simplest possible search score: how many DISTINCT query words appear in the doc."""
    return len(set(query_tokens) & set(doc_tokens))


# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
class BM25:
    """BM25 scoring over a list of tokenized documents.

    For a query q and a document d:
        score(q, d) = sum over each query token t of   idf(t) * tf_part(t, d)

        idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))       # rule 1: rare words matter more
        tf_part     = tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
                      # rule 2: repeats help, but less and less  (controlled by k1)
                      # rule 3: long documents don't win just by being long (controlled by b)
    where
        N      = number of documents
        df(t)  = number of documents containing t at least once
        tf     = how many times t occurs in d
        avgdl  = average document length (in tokens)
    A query token that appears twice in the query counts twice.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def fit(self, docs_tokens: list[list[str]]) -> "BM25":
        """Precompute everything that does not depend on the query."""
        self.N = len(docs_tokens)
        self.doc_lens = np.array([len(d) for d in docs_tokens], dtype=float)
        self.avgdl = float(self.doc_lens.mean()) if self.N and self.doc_lens.sum() else 1.0
        self.tfs = [Counter(d) for d in docs_tokens]
        self.df = Counter()
        for tf in self.tfs:
            self.df.update(tf.keys())            # keys() = each word once per document
        self.idf = {t: self._idf(n) for t, n in self.df.items()}

        # Level 3 (speed): an inverted index, word -> (indices of docs containing it, their tf).
        # A query then touches only the few documents that contain its words, not all N.
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, tf in enumerate(self.tfs):
            for t, n in tf.items():
                ids, counts = postings.setdefault(t, ([], []))
                ids.append(i)
                counts.append(n)
        self.postings = {t: (np.array(ids), np.array(counts, dtype=float))
                         for t, (ids, counts) in postings.items()}
        # The length part of rule 3 doesn't depend on the query either, so compute it once:
        #   k1 * (1 - b + b * len(d) / avgdl)   for every document d
        self.norm = self.k1 * (1 - self.b + self.b * self.doc_lens / self.avgdl)
        return self

    def _idf(self, df: int) -> float:
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str]) -> np.ndarray:
        """Return an array of length N with the BM25 score of every document."""
        # Level 3 (fast) version: same formula as score_slow(), but per query word it works on
        # NumPy arrays of only the documents that contain the word (from the inverted index).
        scores = np.zeros(self.N)
        for t in query_tokens:                  # a word repeated in the query counts twice
            if t not in self.postings:
                continue                        # in no document: adds nothing
            ids, tf = self.postings[t]
            scores[ids] += self.idf[t] * tf * (self.k1 + 1) / (tf + self.norm[ids])
        return scores

    def score_slow(self, query_tokens: list[str]) -> np.ndarray:
        """The Level 2 version: plain loops over every document. Kept to measure the speed-up."""
        scores = np.zeros(self.N)
        for t in query_tokens:
            if t not in self.idf:
                continue
            for i in range(self.N):
                tf = self.tfs[i][t]
                if tf:
                    scores[i] += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl))
        return scores

    def top_k(self, query_tokens: list[str], k: int = 5) -> list[tuple[int, float]]:
        """Indices and scores of the k best documents, best first (ties: lower index first)."""
        scores = self.score(query_tokens)
        # argsort of -scores = highest first; a *stable* sort keeps equal scores in index order.
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order]


# ----------------------------------------------------------------------------
# Wrapper used by the rest of the project (given)
# ----------------------------------------------------------------------------
class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.bm25 = BM25(k1, b).fit([tokenize(c.index_text()) for c in chunks])

    def search(self, query: str, k: int = 5):
        """Return [(chunk, score), ...] best first."""
        return [(self.chunks[i], s) for i, s in self.bm25.top_k(tokenize(query), k)]
