# Week 1 Report: Nara Murari (Murari369-star)

**Roll no:** 24B0369

> Sections marked ⏳ need real LLM answers: Gemini 4 Hydrogen returned 503 "high demand" on the due date,
> so they will be filled in as soon as the model is available. Full details for every number are in `WORK_LOG.md`.

## Setup
- LLM provider and model: Google Gemini, `gemini-4-hydrogen` (via the OpenAI-compatible endpoint; switched from the course default Groq by editing only `.env`)
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (also tested `BAAI/bge-small-en-v1.5`)
- Levels completed per task: T0: 1 + 3 (code) · 2 ⏳ · T1: 1-2-3 · T2: 1-2-3 · T3: 1-2-3 · T4: 1-2-3 · T5: 1-2 (code) · real runs + 3 ⏳

## Task 0: First LLM call
- Best hallucination caught: ⏳ (needs real LLM calls)
- What changing the system prompt did: ⏳
- *(Level 3)* `chat()` retries only temporary errors (429, timeout, 5xx) with exponential backoff (5s, 10s, 20s) and fails fast on a wrong key or model. Every call is logged (latency, tokens) and `summary()` prints totals. A 60s request timeout replaced the library's 10-minute default after the first real call looked "stuck". Empty replies from the thinking model (token limit used up while thinking) are retried once with a bigger budget. Latency, tokens and temperature experiment: ⏳

## Task 1: Corpus and chunking
| | fixed-size | heading-based (+ merge/split) |
|---|---|---|
| chunks | 1,858 | 1,124 |
| min / median / max size | 108 / 1,000 / 1,000 | 62 / 1,191 / 7,061 |
| code blocks cut in half | 394 (21%) | 0 |

- A badly cut fixed-size chunk: `graph/dijkstra.md#f7` starts mid-word ("arch requires $O(n)$…") and ends in the middle of the C++ loop, so the explanation and the code it explains are separated and the code is unusable. `#f10` mixes the end of the code, the References and the Practice Problems links: mostly noise that still competes for a top-5 slot on "dijkstra" searches.
- Design decision: keep a single oversized code block whole instead of enforcing `max_chars`, because half a program is useless to the LLM and to the student. I also treated `~~~` as a code fence (one article uses it) and stripped HTML anchors from headings. Checking the real output found a bug the tests missed (code split in `sqrt-tree.md`), now fixed.

## Task 2: BM25
- Worked example ("negative weights"): idf(negative) = 0.470; scores **[0.963, 1.039, 0.0]**, matching the hand calculation.
- Worked: "fenwick tree prefix sum" (top 3 all from `fenwick.md`; rare word, textbook vocabulary). Failed: "order tasks so each comes after the ones it depends on" (topological sort ranked **#92**; the question never says "topological") and "paint a graph with two colours" (bipartite only #4; "colours" appears in 0 chunks, the notes use "color").
- *(Level 3)* Inverted index + NumPy: 1.60 → 0.029 ms/query (**~55× faster**, identical scores). The `rank_bm25` library differs on common words: its IDF goes negative for words in more than half the chunks and is floored at 1.38, so "all" (in 570 chunks) counts 14× more than "algorithm" (in 535). Our `ln(1 + …)` IDF is always positive and falls steadily as words get more common, which is more sensible. Best k1/b: 1.5/1.0 (recall@5 0.62 vs 0.54), but MRR is unchanged, and on 20 questions that's 1–2 questions, so it's **not a real improvement**. I kept the defaults.

## Task 3: Embeddings
| query | BM25 (rank of right article) | embeddings | hybrid |
|---|---|---|---|
| fenwick tree prefix sum | ✅ 1 | ✅ 1 | ✅ 1 |
| order tasks so each comes after the ones it depends on | ❌ 92 | ⚠️ 17 | ❌ 35 |
| paint a graph with two colours | ⚠️ 4 | ⚠️ 4 | ✅ 2 |
| kmp prefix function | ✅ 1 | ✅ 1 | ✅ 1 |
| fastest way to find if a pattern occurs inside a long text | ✅ | ✅ | ✅ |

- When does each win? BM25 wins when the question uses the notes' exact, rare terms ("fenwick", "kmp"): matching the word itself is precise. Embeddings win when the question describes the idea in everyday words, because they compare meaning, not spelling. Hybrid helps when both are partly right (bipartite: #4 → #2) but hurts when one of them is badly wrong (topological sort: 17 → 35).
- *(Level 3)* Cache: 44.2 s → 0.018 s. RRF uses ranks because the scales differ (BM25 11.4 → 6.0 vs cosine 0.39 → 0.33). Model comparison: see Task 4.

## Task 4: Benchmark and evaluation
**All questions (20: mentors' 10 + mine):**

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| bm25 | 0.20 | 0.47 | 0.54 | 0.68 | 0.47 |
| dense | 0.45 | 0.63 | 0.71 | 0.82 | 0.72 |
| hybrid | 0.41 | 0.57 | 0.71 | 0.84 | 0.69 |

**My 10 questions:**

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| bm25 | 0.03 | 0.33 | 0.42 | 0.57 | 0.30 |
| dense | 0.40 | 0.62 | 0.70 | 0.88 | 0.72 |
| hybrid | 0.33 | 0.57 | 0.78 | 0.82 | 0.66 |

**5 failures analyzed:**
1. mentors-06 (topological sort): similar but wrong topic. Embeddings return the scheduling articles; the key term never appears in the question.
2. Murari-03 (strongly connected components): "one-way streets" didn't carry "directed → *strongly* connected"; undirected connected components won.
3. Murari-04 (sparse table): my gold label was incomplete; `sequences/rmq.md` also answers it. Fixed.
4. Murari-02 (binary exponentiation, BM25): different words ("power", "mod" vs "binary exponentiation"); BM25 matched number tokens.
5. mentors-02 (DSU, hybrid): dense found it, but BM25's all-wrong list pulled it out of the top 5 through fusion.

*(Level 3)*
- **Chunking:** fixed-size + dense was best (recall@5 0.77, MRR 0.86 vs 0.71 / 0.72). Cause: MiniLM reads only 256 tokens, so 47% of the heading-based corpus text is never embedded (21% for fixed-size). Chunk size must fit the model window.
- **k1/b:** see Task 2. No convincing gain.
- **Models:** bge-small with prefix 0.73 recall@5 vs MiniLM 0.71, same Hit@5 (0.90), 0 vs 0 head-to-head, so no real difference. Without its query prefix bge drops to 0.66.
- **Hybrid:** 0.71 recall@5, the same as dense; head-to-head 0 vs 1.
- **Failure categories (dense, 9 questions with recall@5 < 1):** 6 found one gold article but missed another; 2 similar but wrong topic; 1 incomplete gold label.
- **Recommendation:** dense (MiniLM) now. It's clearly better than BM25 (4–0 head-to-head). Re-test hybrid and bge-small on the full class benchmark and after fixing chunk size.

## Task 5: RAG with citations
- Code done and tested: citation extraction, numbered sources, the prompt, and the citation checker (a dry run with real retrieval caught an invented `[S9]`).
- Summary line from `compare_baseline.py`: ⏳
- RAG clearly better (question + why): ⏳
- Plain LLM better or equal (question + why): ⏳
- RAG failed (question + why): ⏳
- *(Level 3)* refusal rate, citation faithfulness (x/10), prompt experiments: ⏳

## Reflection
- The most surprising thing this week: how much the **wording** of a question matters for keyword search. "How do I order tasks so each comes after the ones it depends on" is a plain, sensible question, yet BM25 ranked the topological sort article **#92**, because the question never uses the word "topological". Embeddings moved it to #17 by matching meaning, but even they didn't reach the top 5. A student doesn't know the textbook term, and that's exactly when they need help most.
- What still feels fuzzy: **how embeddings actually work**, i.e. how a model turns a sentence into 384 numbers so that sentences with similar meaning (but no shared words) end up close together. I can use them and measure them, but I don't yet understand what the numbers represent or how the model learned them.
- 3 questions for my mentor:
  1. How does an embedding model learn to put "shortest route when roads have costs" close to "Dijkstra's algorithm"? What is it trained on?
  2. MiniLM only reads the first 256 tokens of each chunk, so 47% of our heading-based text is never embedded. Should we shrink chunks to fit the model's window, or switch to a model with a longer one?
  3. With only ~20 questions, one question changes every metric by 0.05. How should we decide whether a difference (e.g. hybrid vs dense) is real?
