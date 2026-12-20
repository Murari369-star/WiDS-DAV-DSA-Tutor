"""Task 4: measuring whether search works.

Level 1: hit_at_k        -> did the right article show up in the top k?
Level 2: recall_at_k + evaluate_retriever -> the numbers for the results table
Level 3: reciprocal_rank (for MRR) -> HOW HIGH did the right article show up?
"""
from __future__ import annotations


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def hit_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> bool:
    """True if ANY of the first k retrieved docs is one of the gold (correct) docs.
    retrieved_docs is in rank order and may contain the same doc several times
    (several chunks from one article)."""
    gold = set(gold_docs)
    return any(d in gold for d in retrieved_docs[:k])


# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
def recall_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> float:
    """Fraction of the gold docs that appear somewhere in the first k retrieved docs.
    gold = [A, B], top-k contains A only -> 0.5.  Empty gold list -> 0.0."""
    gold = set(gold_docs)
    if not gold:
        return 0.0
    return len(gold & set(retrieved_docs[:k])) / len(gold)


# ----------------------------------------------------------------------------
# Level 3
# ----------------------------------------------------------------------------
def reciprocal_rank(retrieved_docs: list[str], gold_docs: list[str]) -> float:
    """1 / (position of the FIRST retrieved doc that is gold), positions start at 1.
    Gold at position 1 -> 1.0, at position 4 -> 0.25, never -> 0.0.
    The average of this over all questions is called MRR (Mean Reciprocal Rank)."""
    gold = set(gold_docs)
    for position, d in enumerate(retrieved_docs, start=1):
        if d in gold:
            return 1.0 / position
    return 0.0


# ----------------------------------------------------------------------------
# Running a full evaluation (given; uses your functions above)
# ----------------------------------------------------------------------------
def evaluate_retriever(retriever, questions: list[dict], ks=(1, 3, 5, 10)) -> dict:
    """questions: dicts with "question" and "gold_docs". Returns averages + per-question rows."""
    max_k = max(ks)
    rows = []
    for q in questions:
        results = retriever.search(q["question"], k=max_k)
        docs = [chunk.doc for chunk, _ in results]
        row = {"id": q["id"], "question": q["question"], "gold_docs": q["gold_docs"],
               "retrieved": docs, "top_chunks": [chunk.id for chunk, _ in results[:3]]}
        for k in ks:
            row[f"recall@{k}"] = recall_at_k(docs, q["gold_docs"], k)
        try:
            row["rr"] = reciprocal_rank(docs, q["gold_docs"])
        except NotImplementedError:
            row["rr"] = None
        rows.append(row)
    summary = {f"recall@{k}": sum(r[f"recall@{k}"] for r in rows) / max(len(rows), 1) for k in ks}
    if rows and rows[0]["rr"] is not None:
        summary["mrr"] = sum(r["rr"] for r in rows) / len(rows)
    return {"summary": summary, "rows": rows}
