# Work Log: Week 1

What was built in each task, **why**, and the results, so you can explain it at the mentor
check-in and copy findings into `reports/week1.md`. (Setup is in `SETUP_LOG.md`.)

---

## Task 0: First LLM call (`tutor/llm.py`)

### The idea
Every LLM call in the whole project goes through **one function, `chat()`**. Because it's one
place, we can add retries, logging, caching or a different provider later without touching
anything else.

### Provider: Google Gemini 4 Hydrogen
We use **`gemini-4-hydrogen`** (released Nov 2026: Google's fast, lower-cost Gemini 4 model, aimed at
agent workflows) instead of the course default (Groq + Llama 3.3 70B).

- **What changed:** only `.env` and `.env.example`: `LLM_BASE_URL` is Gemini's OpenAI-compatible
  endpoint, and `LLM_MODEL=gemini-4-hydrogen`. **No code changed.** This is the whole point of routing every
  call through one `chat()` that speaks a common format.
- **It's a *thinking* model:** it reasons before answering, and that reasoning uses tokens from
  `max_tokens`. Two changes so it works without fuss:
  1. **Empty-reply recovery (`llm.py`).** If a reply comes back empty *because the token limit ran out*
     (`finish_reason == "length"`), `chat()` asks once more with at least 1,024 tokens
     (`MIN_THINKING_TOKENS`). It does this only once, so it can't loop forever. This matters for
     `verify_setup.py --llm`, whose "pong" check allows only 10 tokens.
  2. **Optional thinking level (`config.py`, `.env`).** `LLM_REASONING_EFFORT` (e.g. `low`, `high`) is sent
     as `reasoning_effort` only if you set it. Empty means the provider's default.
- Cost: paid pricing is $1.50 / M input tokens and $7.50 / M output tokens; free-tier availability was
  not confirmed. Week 1 should cost cents at most.

How a call works (OpenAI-compatible APIs: Gemini, Groq and Ollama all speak this format):

```python
client.chat.completions.create(
    model="gemini-4-hydrogen",
    messages=[{"role": "system", "content": "You are a DSA tutor."},   # sets behaviour
              {"role": "user",   "content": "What is a heap?"}],       # the question
    temperature=0.0,      # 0 = always pick the most likely next token (repeatable)
    max_tokens=800,       # cap on the reply length
)
reply = response.choices[0].message.content
```

- **messages** is the whole conversation. The LLM has no memory, so you resend everything each time.
- **system** message: instructions for *how* to answer. In Task 5 it forces the model to use our sources.
- **temperature**: randomness. We use **0 for experiments** so results are repeatable.

### Level 1: `chat()` ✅
Gets the client, sends `model`, `messages`, `temperature` and `max_tokens`, and returns the text
(`""` if the model returned nothing).

### Level 3: robust and measurable ✅ (code); results pending
- **Retries with exponential backoff.** On a temporary error the code waits **5s, 10s, 20s…**
  (doubling each time) and tries again, up to `retries` attempts in total. After the last one it re-raises.
  - It retries only errors that *waiting can fix*: rate limit (429), timeout, dropped connection,
    server error (5xx).
  - It fails **immediately** on a wrong key (401) or unknown model (404), because those fail the same way
    every time and retrying would just waste 35 seconds.
  - Why doubling? If the server is overloaded, hammering it at a fixed rate keeps it overloaded.
    Backing off gives it room to recover.
- **Logging.** Every successful call adds a record to `llm.LOG`: model, seconds taken
  (`time.perf_counter()`), prompt tokens, completion tokens, and attempts needed.
  `llm.summary()` prints the number of calls, average latency and total tokens. Week 4 uses this for
  "cost and speed per question".

### Checks
| Check | Result |
|---|---|
| `pytest tests/week1 -k task0` | ✅ 2 passed (these use a fake LLM, no key needed) |
| Retry check (fake client): 2 rate limits, then success | ✅ 3 calls, answer returned |
| Rate limit every time | ✅ gives up after 3 attempts and re-raises |
| Wrong key | ✅ fails after 1 call, no retry |
| `LOG` and `summary()` | ✅ token counts recorded and summed |
| Thinking model: empty reply, limit hit | ✅ retried once with 1,024 tokens, then answered |
| Still empty after that | ✅ returns `""`, no endless loop |
| `reasoning_effort` | ✅ sent only when set in `.env` |
| Key loads from `.env` | ✅ (and `.env` stays out of git) |
| Key can see `gemini-4-hydrogen` | ✅ listed among 75 models |
| `verify_setup.py --llm` (real call, should say "pong") | ⏳ Google returned **503: "This model is currently experiencing high demand… temporary"** on 2026-12-20. Retry later. |

**Lesson from the first real call:** it looked "stuck" for 3+ minutes because the `openai` library waits
**10 minutes** per attempt by default *and* retries silently on its own. Fix in `get_client()`: a 60s
timeout (`REQUEST_TIMEOUT_SECONDS`) and `max_retries=0`, so only `chat()`'s own visible retry loop runs.
An overloaded server now shows up as a clear `[llm] … retrying` message within about a minute.

### Level 2: hallucination hunt ⏳ needs the API key
Plan: 6+ questions with `python scripts/ask.py "..." --no-rag`, each checked against CP-Algorithms.
- Easy: binary search complexity; what a stack is used for
- Tricky: building a heap from n elements (O(n), *not* O(n log n)); Dijkstra with negative edges but no
  negative cycles; DSU with only path compression (O(log n) amortised, *not* O(α(n)))
- Niche: Lyndon factorization; sqrt tree

Then the system prompt test ("first-year tutor" vs "pirate") and the temperature test (3× at 0, 3× at 1.0).

---

## Task 1: Corpus and chunking (`tutor/retrieval/chunker.py`)

### The idea
Search can only find what chunking created. We cut 164 CP-Algorithms articles into **chunks**, small
pieces of about one idea each, labelled with where they came from (`doc`, `title`, `section`).
Search (Tasks 2–3) looks through chunks, and the LLM (Task 5) reads them. A chunk that mixes two topics or
cuts a code block in half gives bad results however clever the search is.

### What the data looks like (checked before coding)
- `---` front matter at the top (metadata, removed by the given `strip_front_matter`)
- `# Title`, then `##` / `###` sections; math as `$O(n \log n)$`; C++ code with `#include`
- Ends with noise: "Practice Problems" (78 articles), "Problems", "References": just link lists
- **Surprises found by looking:**
  - some headings contain HTML anchors: `## <a name="..."></a>Advanced versions of Segment Trees`
  - `data_structures/sqrt-tree.md` uses `~~~` code fences instead of ```` ``` ````

### Level 1: fixed-size chunks ✅
`chunk_fixed_size(text, size, overlap)`: a piece every `size - overlap` characters, so neighbours share
`overlap` characters (so a sentence cut at one edge appears whole in the next piece). Stops once a piece
reaches the end of the text.

### Level 2: chunk by headings ✅
`split_into_sections(markdown)` goes line by line, tracking three things:
*am I inside a code block?*, *what's the current `##` heading?*, *am I inside a noise section?*
- `##` / `###` start a section; `###` gets a path like `"Algorithm > Implementation"`
- a `#` line **inside code** is never a heading (`#include`, or `## comment` in code)
- text before the first `##` is `"Introduction"`; the `# Title` line is dropped
- noise sections, and every `###` under a noise `##`, are dropped
- **my additions:** HTML tags are stripped from headings, and both ```` ``` ```` and `~~~` count as code fences

### Level 3: sensible sizes ✅
- `merge_small_sections(min_chars=300)`: a section under 300 characters is glued onto the previous one
  (or the next one, if the *previous* is the small one, e.g. a 1-line intro). Paths join with `" + "`.
- `split_large_section(max_chars=2500)`: long sections split **between paragraphs, never inside code**.
  A single block longer than the limit (a big code listing) stays whole on purpose, because half a
  program is useless.

### Bug found by checking the real output (not caught by the tests)
After building, 2 chunks had an odd number of code fences, i.e. a code block cut in half. Both were in
`sqrt-tree.md`: the course's helper `_blocks()` only knew ```` ``` ```` fences, so it split that article's
`~~~` code. Fix: `_blocks()` now uses the same `_is_fence()` check. Result: **0 broken code blocks**.
**Lesson:** passing tests ≠ correct on real data. Always look at the output.

### Results (for the report)
| Corpus | Chunks | Min | Median | Max | Code blocks cut in half |
|---|---|---|---|---|---|
| Fixed-size (1000 chars, 100 overlap) | 1,858 | 108 | 1,000 | 1,000 | **394** (21%) |
| Headings only (`--no-size-rules`) | 1,048 | 31 | 966 | 15,775 | 0 |
| **Headings + merge/split (main)** | **1,124** | 62 | 1,191 | 7,061 | **0** |

The mentors' reference is about 1,100 chunks with a median around 1,200, so we're in line.

Size distribution for the main corpus: 17 chunks under 300, 455 between 300 and 1,000, 635 between 1,000 and 2,500, 17 over 2,500.
- **Why some are still under 300:** a few articles are tiny in total (e.g. `geometry/intersecting_segments.md#4`,
  62 chars), and merging never crosses into another article.
- **Why the max is 7,061:** `geometry/delaunay.md#6` is one single code listing, kept whole on purpose.

### Two badly cut fixed-size chunks (Level 1 report item)
1. **`graph/dijkstra.md#f7`** starts mid-word (`"arch requires $O(n)$ operations…"`) and ends in the
   *middle of the C++ loop* (`if (d[v] == INF) break; …`). The complexity explanation and the code it
   describes are split across chunks, and the code is incomplete, so it can't be shown as an answer.
2. **`graph/dijkstra.md#f10`** mixes **three topics**: the tail of the path-restoring code, the
   "References" section, *and* the Practice Problems link list. It's mostly noise, but it would still match
   searches for "dijkstra", taking a top-5 slot from a useful chunk.

### Design decision (for the report)
**Keep oversized code blocks whole instead of enforcing `max_chars`.** A 7,000-character chunk is bad for
search ranking, but half a program is worse, both for the LLM explaining it and for a student reading it.
The size limit is a target; code integrity is a rule.

### Files produced
`data/corpus.jsonl` (main), `data/corpus_fixed.jsonl`, `data/corpus_headings.jsonl`. These are kept for
the Task 4 Level 3 chunking experiment. `data/` is git-ignored and can be rebuilt with `build_corpus.py`.

---

## Task 2: BM25 keyword search, from scratch (`tutor/retrieval/bm25.py`)

### The idea
Score every chunk by how well its **words** match the question, following three common-sense rules:
1. **Rare words matter more**: "fenwick" says more than "array" (IDF).
2. **Repeating a word helps, but less and less**: saturation, controlled by `k1`.
3. **Long chunks don't win just by being long**: length normalisation, controlled by `b`.

```
score(q, d) = Σ over query words t of   idf(t) × tf·(k1+1) / (tf + k1·(1 − b + b·len(d)/avgdl))
idf(t)      = ln(1 + (N − df + 0.5) / (df + 0.5))
```

### Level 1 ✅
- `tokenize`: lowercase, keep runs of `[a-z0-9]`, drop stopwords ("the", "how", "is", …).
- `overlap_score`: number of *distinct* query words in the chunk.
- **Why overlap alone fails:** a 7,000-character chunk contains more words, so it matches more query words
  by chance and beats a focused 300-character chunk. **Rule 3** (length normalisation) fixes that.

### Level 2 ✅
`fit()` precomputes everything that doesn't depend on the question (N, lengths, avgdl, word counts per
chunk, document frequency, IDF). `score()` applies the formula; `top_k()` sorts, best first, with ties
going to the lower index.

**Worked example from Retrieval 101** (D1 dijkstra…, D2 bellman ford…, D3 segment tree…, query "negative
weights"): `idf(negative) = 0.470`, scores **[0.963, 1.039, 0.0]**, exactly the hand calculation. D2 says
"negative" twice but only scores 1.317 for it (not 2 × 1.024): that's saturation (rule 2).

### Real searches (for the report: 2 good, 2 bad)
| Query | Result | Why |
|---|---|---|
| "fenwick tree prefix sum" | ✅ top 3 all `fenwick.md` | The question uses the article's own words, and "fenwick" is rare (high IDF) |
| "shortest path negative weights" | ✅ Bellman-Ford / Dijkstra chunks | Same vocabulary as the notes |
| "how do I order tasks so each comes after the ones it depends on" | ❌ **#1 is the knapsack article**; `topological-sort.md` ranks **#92** | **Vocabulary mismatch:** the article says "topological" (25×), but the question never does. Of the question's words, only "order" appears in the article. "tasks" + "ones" happened to match knapsack. |
| "can I paint a graph with two colours" | ⚠️ #1–3 are `tree_painting.md`; `bipartite-check.md` is only #4 | "paint" matched literally (wrong topic). **"colours" (British) appears in 0 chunks**, because the notes say "color"/"coloring". The key concept, "bipartite", isn't in the question at all. |

**Lesson:** BM25 matches *words*, not *meaning*. It's excellent when the student uses the textbook's
terms and helpless when they describe the idea in their own words. That's exactly what embeddings
(Task 3) should fix. We'll compare these same queries there.

### Level 3
**1. Speed ✅** `score()` now uses an **inverted index**: for each word, a NumPy array of the chunks that
contain it and their counts. A query only touches those chunks, and the length factor is precomputed in
`fit()`. The original loop version is kept as `score_slow()` for comparison.

| Version | Time per query | |
|---|---|---|
| `score_slow` (loops over all 1,124 chunks) | 1.60 ms | |
| `score` (inverted index + NumPy) | 0.029 ms | **~55× faster**, identical scores (checked) |

**2. Comparison with the `rank_bm25` library ✅** Top-5 results agree on most queries (5/5 on 5 of 7),
but differ a lot on queries with common words ("graph algorithm": only 2/5 shared). **Why:** the
library's `BM25Okapi` uses `idf = ln((N − df + 0.5)/(df + 0.5))` *without* the `1 +`. For a word in more
than half the chunks that goes **negative**, so the library replaces it with a floor of
`0.25 × average idf` = **1.380**. The result is a jump:

| Word | Chunks containing it | My IDF | Library IDF |
|---|---|---|---|
| "algorithm" | 535 (just under half) | 0.742 | **0.096** |
| "all" | 570 (just over half) | 0.679 | **1.380** |

So in the library, "all" (a more common, less informative word) counts **14× more** than "algorithm".
**Our formula is more sensible:** the `1 +` keeps IDF always positive and always smaller for more common
words, which is exactly rule 1. (Lucene and Elasticsearch use our version.)

**3. Tuning k1 and b ⏳** This needs the benchmark questions from Task 4. I'll come back to it after Task 4
(k1 ∈ {0.9, 1.2, 1.5, 2.0}, b ∈ {0.3, 0.5, 0.75, 1.0}, compare Recall@5).

---

## Task 3: Meaning search with embeddings (`tutor/retrieval/dense.py`)

### The idea
BM25 fails when the student uses different words from the notes. An **embedding model**
(`all-MiniLM-L6-v2`, ~90 MB, runs on the laptop CPU) turns any text into **384 numbers**, so similar
*meaning* gives vectors pointing in similar directions. Search = embed every chunk once, embed the question,
and return the chunks whose vectors are closest (**cosine similarity**). We *use* the model; we don't train it.

### Level 1: cosine similarity ✅
`cosine_similarity(a, b) = a·b / (|a|·|b|)`: 1 = same direction, 0 = unrelated, −1 = opposite (0.0 for a
zero vector). `normalize_rows` scales every row to length 1, so cosine similarity becomes a plain dot product.

Real embeddings. Pairs with **no shared words** still score high when the meaning matches:
| Pair | Cosine |
|---|---|
| "shortest route when roads have costs" vs "Dijkstra's algorithm" | **0.514** |
| "shortest route when roads have costs" vs "segment tree" | 0.230 |
| "split the vertices into two groups with no edge inside a group" vs "bipartite graph" | **0.403** |
| same vs "knapsack problem" | 0.087 |
| "remember answers to subproblems so you don't recompute them" vs "dynamic programming memoization" | **0.336** |

### Level 2: dense retriever ✅
- `build()`: embed every chunk's `index_text()` **once**, normalise the rows → a 1,124 × 384 matrix.
- `search()`: embed the question (with the optional prefix), normalise it, then **one matrix multiplication**
  (`matrix @ q`) gives all 1,124 similarities at once; return the top k.

### Level 3
**1. Cache ✅** `build()` saves the matrix with `np.save` and loads it next time. The file name is a
fingerprint of the model + every chunk's text (`_cache_path`). **Why that matters:** if you rebuild the
corpus or switch models, the old embeddings no longer match the chunks. A new fingerprint means a new file,
so stale vectors are never silently reused.
| | Time |
|---|---|
| First build (embed 1,124 chunks) | 44.2 s |
| From cache | 0.018 s (**~2,400× faster**) |

**2. Stronger model (bge-small) ⏳** This needs Task 4's questions to measure. I'll do it with the BM25 tuning.

**3. Hybrid search with RRF ✅** `reciprocal_rank_fusion`: each list gives an item `1/(60 + rank)` points;
sum over lists. **Why ranks, not raw scores:** the two scales are completely different. For "paint a graph
with two colours", BM25 scores ran **11.36 → 5.98** while cosine similarities ran **0.392 → 0.333**. Adding
them raw would let BM25 drown out the embeddings. Ranks put both on the same footing, so an item that both
methods like rises to the top.

### BM25 vs embeddings vs hybrid (the Task 2 queries + 2 of my own)
Rank of the *right* article (lower is better):

| Query | BM25 | Embeddings | Hybrid | Winner |
|---|---|---|---|---|
| "fenwick tree prefix sum" | 1 | 1 | 1 | tie: textbook words, both easy |
| "kmp prefix function" | 1 | 1 | 1 | tie: rare, exact terms |
| "how do I order tasks so each comes after the ones it depends on" | **92** | **17** | 35 | embeddings, but none succeed |
| "can I paint a graph with two colours" | 4 | 4 | **2** | hybrid |
| "fastest way to find if a pattern occurs inside a long text" | suffix-array, z-function, suffix-automaton | suffix-automaton, z-function, **rabin-karp** | suffix-automaton, z-function, suffix-array | all reasonable (several right answers) |

**Honest reading:**
- **When BM25 wins or ties:** the question uses the notes' exact, rare terms ("fenwick", "kmp"). Exact word
  matching is precise, and embeddings add nothing.
- **When embeddings win:** the question *describes* the idea in everyday words. For the topological-sort
  question, BM25 found knapsack (matched "tasks", "ones"), while embeddings found **scheduling** articles,
  which really are about ordering tasks. That's a sensible *meaning* match, just not the article we wanted.
  It moved the right article from #92 to #17, a big improvement, but still not top 5.
- **Hybrid** helped the bipartite question (both methods had it at #4; combined it's #2), but it *hurt*
  the topological question (17 → 35), because BM25's bad list dragged it down. RRF helps most when both
  methods are partly right.
- A small model (MiniLM) doesn't know that "order tasks with dependencies" means "topological sort". A
  stronger model may do better, which is what Level 3 item 2 will measure.

These are 5 hand-picked queries, so they're anecdotes. Task 4 measures this properly over many questions.

---

## Task 4: Benchmark and evaluation (`tutor/eval/retrieval_metrics.py`, `benchmark/concept_set/Murari369-star.jsonl`)

### The idea
Judging search by eye doesn't scale and fools us. We write test questions with known correct articles
(**gold docs**), then score each search system with numbers. "A good benchmark is worth more than a clever model."

### Metrics ✅
- `hit_at_k`: did *any* gold article appear in the top k?
- `recall_at_k`: what *fraction* of the gold articles appear in the top k? (gold = [A, B], found A → 0.5)
- `reciprocal_rank` → **MRR**: 1 / position of the first gold article (1st → 1.0, 4th → 0.25, never → 0).
  It measures *how high* the right article is, not just whether it's there.

### The 10 questions ✅ (validated: 0 errors)
| # | Topic | Diff. | Names the algorithm? | Gold |
|---|---|---|---|---|
| 01 | searching | easy | no ("goes up then comes down… find the peak") | ternary_search |
| 02 | math | easy | partly ("a to the power b mod m") | binary-exp |
| 03 | graphs | medium | no ("one-way streets… drive from any junction to any other") | strongly-connected-components |
| 04 | data structures | medium | no ("smallest value between l and r in constant time") | sparse-table, rmq |
| 05 | strings | hard | partly ("count different substrings") | suffix-automaton, suffix-array |
| 06 | dynamic programming | hard | no ("largest rectangle of only 0s") | zero_matrix |
| 07 | graphs | medium | no ("critical roads: if closed, towns can't reach each other") | bridge-searching |
| 08 | math | easy | partly ("every prime below ten million") | sieve-of-eratosthenes, prime-sieve-linear |
| 09 | graphs | hard | no ("water… pipes with a limit… most water at the sink") | edmonds_karp, dinic, push-relabel ×2 |
| 10 | graphs | medium | no ("closest shared grandparent… many queries") | lca ×4 |

6 topics, 3 easy / 4 medium / 3 hard, 7 "no keyword" questions. Every gold article was **opened and checked**
(the right section exists). Reference answers are in my own words.
- The validator's **leak check** caught one phrase in Q10 that matched the notes word for word
  ("…is an ancestor of both u and v"), so I reworded it.
- Error analysis showed Q04's gold label was **incomplete**: `sequences/rmq.md` also answers it (it
  says a sparse table gives O(1) queries), so I added it. All numbers below use the corrected file.

### Results: all 20 questions (mentors' 10 + mine)
| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| bm25 | 0.20 | 0.47 | 0.54 | 0.68 | 0.47 |
| dense (MiniLM) | 0.45 | 0.63 | 0.71 | 0.82 | 0.72 |
| hybrid | 0.41 | 0.57 | 0.71 | 0.84 | 0.69 |

### Results: my 10 questions only
| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| bm25 | 0.03 | 0.33 | 0.42 | 0.57 | 0.30 |
| dense (MiniLM) | 0.40 | 0.62 | 0.70 | 0.88 | 0.72 |
| hybrid | 0.33 | 0.57 | 0.78 | 0.82 | 0.66 |

BM25 does much worse on my questions (MRR 0.30) than on the mentors' because 7 of mine avoid the
algorithm's name, which is exactly where keyword search is blind.

**Recall vs Hit:** the script's "miss" list counts any question with recall@5 < 1, including ones where the
right article *was* found but a second gold article wasn't (e.g. mentors-01 got Bellman-Ford at #1 but
not Dijkstra). For a tutor, one good source is enough, so I also report **Hit@5**: BM25 0.70, dense **0.90**,
hybrid 0.85.

### 5 failures analysed
1. **mentors-06 "order tasks so each comes after the ones it depends on"** (all retrievers). *Similar but
   wrong topic:* embeddings return the `schedules/` articles, which really are about ordering jobs, just not by
   dependencies. BM25 matched "tasks"/"ones" in knapsack. The key word "topological" never appears in the question.
2. **Murari-03 "one-way streets… drive from any junction to any other"** (all retrievers). *Different words +
   similar topic:* the model finds **undirected** "connected components" and bridges; "one-way" didn't carry
   the idea "directed graph → *strongly* connected".
3. **Murari-04 "smallest value between l and r in constant time"** (dense). *Gold label incomplete:* it
   returned `sequences/rmq.md`, which does answer it. My label was wrong, not the search. Fixed.
4. **Murari-02 "a to the power b mod m… 10^18"** (BM25 only). *Different words:* the article says
   "binary exponentiation"; the question says "power" and "mod". BM25 latched onto number tokens and
   returned continued fractions / factorization. Embeddings found it.
5. **mentors-02 "same friend group when new friendships keep getting added"** (hybrid only). *Fusion hurt:*
   dense found DSU, but BM25's list was all wrong (bipartite check, matched "two"/"groups"), and RRF averaged
   it down out of the top 5.

### Level 3 ✅
**MRR vs Recall@5 disagree:** hybrid ties dense on recall@5 (0.71) but has lower MRR (0.69 vs 0.72): both
find the right article, but hybrid ranks it lower. Fixed-size BM25 has *lower* recall@5 than heading BM25
(0.48 vs 0.54) but *higher* MRR (0.56 vs 0.47): it more often puts one right chunk at #1, but finds fewer of
the gold articles overall.

**Experiment B: chunking**, the most surprising result:
| setup | recall@1 | recall@5 | hit@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| heading-based + bm25 | 0.20 | 0.54 | 0.70 | 0.68 | 0.47 |
| heading-based + dense | 0.45 | 0.71 | 0.90 | 0.82 | 0.72 |
| fixed-size + bm25 | 0.29 | 0.48 | 0.70 | 0.55 | 0.56 |
| **fixed-size + dense** | **0.59** | **0.77** | **0.95** | **0.86** | **0.86** |

Fixed-size chunks did *better* with embeddings, against what Task 1 suggested. **Why:** MiniLM only reads the
first **256 tokens** of a text and silently ignores the rest.
| model (token limit) | heading-based chunks | fixed-size chunks |
|---|---|---|
| MiniLM (256) | 69% truncated, **47% of all text never seen** | 81% truncated, 21% never seen |
| bge-small (512) | 34% truncated, 18% never seen | 1% truncated, 0% never seen |

So our nicer heading chunks (median 1,191 characters) are mostly cut off before the model reads them.
**Lesson:** chunk size must fit the embedding model's window. Possible fixes for Week 3: lower `max_chars` to
~1,000, embed several pieces per section, or use a model with a longer window. Heading chunks are still better
for *reading* (no broken code), which matters in Task 5.

**Experiment C: BM25 k1 × b** (recall@5 / MRR):
| k1 \ b | 0.3 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| 0.9 | 0.49 / 0.51 | 0.47 / 0.51 | 0.50 / 0.49 | 0.54 / 0.50 |
| 1.2 | 0.46 / 0.51 | 0.47 / 0.51 | 0.49 / 0.50 | 0.61 / 0.49 |
| 1.5 | 0.46 / 0.51 | 0.46 / 0.52 | 0.54 / 0.47 | **0.62** / 0.48 |
| 2.0 | 0.45 / 0.52 | 0.46 / 0.49 | 0.59 / 0.47 | 0.57 / 0.48 |

Best recall@5 is k1=1.5, b=1.0 (0.62 vs 0.54 default), but **MRR doesn't improve** (0.48 vs 0.47), and with 20
questions 0.08 is about 1–2 questions. **Not a convincing improvement**, so I kept the default.

**Experiment D: embedding model:**
| setup | recall@1 | recall@5 | hit@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| MiniLM | 0.45 | 0.71 | 0.90 | 0.82 | 0.72 |
| bge-small (with query prefix) | 0.38 | 0.73 | 0.90 | 0.83 | 0.69 |
| bge-small (NO prefix) | 0.42 | 0.66 | 0.85 | 0.77 | 0.69 |
| hybrid bm25 + bge-small | 0.47 | **0.75** | **0.95** | 0.81 | **0.77** |

bge-small's higher MTEB leaderboard score does **not** show up on our questions: same Hit@5, same complete
misses. Leaving out its query prefix makes it worse (recall@5 0.73 → 0.66), which confirms the prefix matters.

**Experiment E: is the difference real?** (questions found in the top 5 by one retriever but not the other)
| comparison | only A | only B | verdict |
|---|---|---|---|
| dense vs bm25 | 4 | 0 | consistent, all one way: dense is better |
| hybrid vs dense | 0 | 1 | no evidence hybrid helps (with MiniLM) |
| bge-small vs MiniLM | 0 | 0 | no difference |

With 20 questions, one question = 0.05 on every metric. Only dense > BM25 is clearly supported.

**Failure categories** (all 9 questions where dense had recall@5 < 1):
| category | count | questions |
|---|---|---|
| found a gold article, missed another (multi-gold) | 6 | mentors-01, 07, 08, Murari-08, 09, 10 |
| similar but wrong topic won | 2 | mentors-06 (scheduling), Murari-03 (undirected components) |
| gold label incomplete | 1 | Murari-04 (fixed) |

Real failures are rare (2 of 20). Both are "describes the idea without the key term, and a *related* topic
wins". The fix that would help most is a **reranker** or query rewriting ("one-way" → "directed graph"), plus
chunking that fits the model's window.

### Recommendation
**Use dense retrieval (MiniLM) for the tutor now.** It's clearly better than BM25 (4–0 head-to-head, MRR 0.72
vs 0.47). Hybrid and bge-small look slightly better on some numbers, but the differences are 0–1 questions,
i.e. noise on 20 questions. Re-test them on the full class benchmark (100+ questions) and after fixing chunk
size versus the model window. Keep BM25 for exact terms (names like "KMP", "Fenwick").

---

## Task 5: RAG with citations (`tutor/rag.py`)

### The idea: the open-book answer
1. **Retrieve** the 5 best chunks (Tasks 2–3).
2. **Augment:** put them in the prompt as numbered sources `[S1]`…`[S5]`.
3. **Generate:** the LLM answers **only** from those sources and cites them after each sentence. If they
   don't contain the answer, it must reply exactly *"I couldn't find this in my notes."*
4. **Check:** code verifies the citations, so a made-up `[S9]` (with only 5 sources) is caught automatically.

Citations make answers **checkable**, and "I don't know" beats a confident wrong answer for a tutor.

### Level 1 ✅ `extract_citations`
Regex `\[\s*[sS]\s*(\d+)\s*\]` finds `[S2]`, `[ s3 ]`, `[S10]` (but not a plain `[1]`), returned in order
of first appearance without repeats: `"Use a heap [S2]. It is O(m log n) [S1][S2]."` → `[2, 1]`.

### Level 2 ✅ prompt + checker
- `format_sources`: `[S1] (graph/dijkstra.md | Dijkstra Algorithm > Implementation)` + chunk text, with
  sources separated by a blank line. Each source carries its location, so the student can check it.
- `build_messages`: system message = `SYSTEM_PROMPT` (cite every sentence, never invent a source number,
  say NOT_FOUND if unanswerable); user message = `Sources:` + numbered sources + `Question: …`.
- `check_citations`: `cited`, `invalid` (numbers < 1 or > number of sources), `has_citation`,
  `said_not_found` (case-insensitive).

**Pipeline dry run** (real BM25 retrieval, stand-in LLM reply), for "why does dijkstra fail with negative
edges?": the prompt was 6,463 characters with 5 sources (`desopo_pape`, `hungarian-algorithm`, `dijkstra` ×2,
`bellman_ford`). The stand-in answer cited `[S1][S2][S9]`, and the checker reported
`invalid: [9]`, so **fake citations are caught**. Note that BM25's #1 source here is D'Esopo-Pape rather
than Dijkstra, a reminder that answer quality depends on retrieval quality (Task 4).

### Needs the LLM (Hydrogen) ⏳ not run yet
These steps send real questions to the model. Gemini 4 Hydrogen returned 503 "high demand" on
2026-12-20, and we decided to come back to it later:
- `python scripts/ask.py "why does dijkstra fail with negative edges?"` (and `--retriever dense`, `--no-rag`)
- `python scripts/compare_baseline.py --only Murari369-star.jsonl --retriever bm25` → `outputs/baseline_vs_rag.md`,
  then **fill in "My verdict"** for each question (your judgement, compared with the reference answers)
- Level 3: refusal rate on unanswerable questions (`--extra "How do I center a div in CSS?" ...`),
  citation faithfulness (check 10 cited sentences by hand), prompt experiments, retriever choice
