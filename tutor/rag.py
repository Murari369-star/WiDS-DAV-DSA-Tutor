"""Task 5: RAG with citations (the open-book answer).

Level 1: extract_citations      -> find "[S1]", "[S2]" in the answer
Level 2: build_messages + check_citations -> the prompt, and catching fake citations
Level 3: refusal behaviour, see task5 (questions the notes can't answer)
"""
from __future__ import annotations

import re

from tutor import llm

NOT_FOUND = "I couldn't find this in my notes."

SYSTEM_PROMPT = f"""You are a tutor for data structures and algorithms.
Answer the student's question using ONLY the numbered sources below.
Rules:
- After every sentence that uses a source, cite it like [S1] or [S2][S3].
- Only cite sources from the list. Never invent a source number.
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be clear and short. Use simple words; the student is a beginner."""


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def extract_citations(answer: str) -> list[int]:
    """All source numbers cited in the answer, in order of first appearance, no repeats.
    "Use a heap [S2]. It is O(m log n) [S1][S2]." -> [2, 1]
    Also accept a lowercase 's' and spaces inside the brackets: "[ s3 ]" -> 3."""
    seen: list[int] = []
    for m in re.finditer(r"\[\s*[sS]\s*(\d+)\s*\]", answer):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
def format_sources(chunks) -> str:
    """Number the chunks as sources:

    [S1] (graph/dijkstra.md | Dijkstra Algorithm > Implementation)
    <chunk text>

    [S2] (...)
    ...
    Sources are separated by one blank line."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        where = f"{c.title} > {c.section}" if c.section else c.title
        parts.append(f"[S{i}] ({c.doc} | {where})\n{c.text}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks) -> list[dict]:
    """Two messages: the system prompt, then a user message containing the
    numbered sources (format_sources) followed by the question."""
    user = "Sources:\n\n" + format_sources(chunks) + "\n\nQuestion: " + question
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def check_citations(answer: str, num_sources: int) -> dict:
    """Check the citations in an answer that was given `num_sources` sources.

    Returns {"cited": [...], "invalid": [...], "has_citation": bool, "said_not_found": bool}
    - invalid: cited numbers that are < 1 or > num_sources (the model made them up)
    - said_not_found: the answer contains NOT_FOUND (ignoring case)"""
    cited = extract_citations(answer)
    return {
        "cited": cited,
        "invalid": [n for n in cited if n < 1 or n > num_sources],
        "has_citation": bool(cited),
        "said_not_found": NOT_FOUND.lower() in answer.lower(),
    }


# ----------------------------------------------------------------------------
# The full pipeline (given)
# ----------------------------------------------------------------------------
def answer_with_rag(question: str, retriever, k: int = 5) -> dict:
    results = retriever.search(question, k=k)
    chunks = [c for c, _ in results]
    answer = llm.chat(build_messages(question, chunks))
    return {"question": question, "answer": answer,
            "sources": [{"n": i + 1, "id": c.id, "doc": c.doc, "section": c.section}
                        for i, c in enumerate(chunks)],
            "check": check_citations(answer, len(chunks))}


def answer_without_rag(question: str) -> dict:
    """The plain-LLM baseline: same question, no sources."""
    return {"question": question, "answer": llm.ask(question)}
