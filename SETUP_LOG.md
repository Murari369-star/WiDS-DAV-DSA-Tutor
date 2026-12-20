# Setup Log: what we did on day 1 (2026-12-20)

This file records how the project was set up and **why** each step exists, so that at the
end of the project we can look back and understand the foundation everything was built on.

---

## 0. The big idea (before touching code)

We are building a **tool-using teaching agent for DSA**:

- It **looks things up** in trusted notes (RAG, Week 1) instead of answering from memory.
- It **runs code** to find real bugs and measure complexity (Week 2).
- It **thinks, then uses tools** in a loop, and **teaches with hints** instead of handing out answers (Week 3).
- We **measure it honestly** (Week 4).

DSA is a good domain because answers can be checked objectively: code either passes a test or it doesn't.

---

## 1. Getting our own copy of the repo

| Step | Command / action | Why |
|---|---|---|
| Fork | Done on GitHub, giving `Murari369-star/WiDS-DAV-DSA-Tutor` | A fork is *our* copy on GitHub, so we can push our work. |
| Clone | `git clone https://github.com/Murari369-star/WiDS-DAV-DSA-Tutor.git wids-dsa-tutor` | Puts the code on the laptop so we can edit and run it. |

**Location:** `C:\acadmics\sem 5\wids-dsa-tutor`, kept next to `chess_bot`, not inside it, so the two projects stay separate.

> Fork vs clone: a **fork** is a copy on GitHub (under your account). A **clone** is a copy on your computer.

---

## 2. Virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

- **What:** a private folder of Python packages just for this project.
- **Why:** installing PyTorch and other packages here can't break other projects (like `chess_bot`).
- **Remember:** activate it every time you open a new terminal. You'll see `(.venv)` in the prompt.
- `.venv/` is in `.gitignore`, so it is never uploaded to GitHub.

Python used: **3.13.3**. (The guide warns that very new Python versions sometimes lack PyTorch builds.
That wasn't a problem here: everything installed and the embedding model ran.)

---

## 3. Packages (`setup/requirements.txt`)

```powershell
pip install -r setup/requirements.txt
```

| Package | What it's for |
|---|---|
| `numpy` | Fast maths on arrays (vectors for embeddings) |
| `openai` | Client library that talks to *any* OpenAI-compatible LLM API (Groq, Gemini, Ollama) |
| `python-dotenv` | Reads secrets (API key) from the `.env` file |
| `sentence-transformers` | Turns text into vectors (embeddings) for meaning-based search. Pulls in PyTorch. |
| `rank-bm25` | A reference BM25 implementation to compare *our* BM25 against (Task 2 Level 3) |
| `tqdm` | Progress bars |
| `pytest` | Runs the automatic tests that check our TODOs |

Re-run this command each week; later weeks add packages.

---

## 4. The `.env` file (secrets)

```powershell
copy .env.example .env
```

- `.env` holds the **LLM API key**, which is like a password for the LLM service.
- `.env` is in `.gitignore`, so it is **never committed**. Never paste the key anywhere public.
- Provider: **Google Gemini 4 Hydrogen** (`LLM_MODEL=gemini-4-hydrogen`). We switched from the course
  default, Groq, by changing only `.env` and `.env.example`; no code changed, because `chat()` speaks the
  OpenAI-compatible format, which Gemini also accepts at
  `https://generativelanguage.googleapis.com/v1beta/openai/`.
- Get a key at https://aistudio.google.com/apikey and replace `paste-your-key-here` in `.env`.
- Also set in `.env`: `EMBED_MODEL` (`all-MiniLM-L6-v2`), which runs locally and is unrelated to the LLM.

**Status:** ⚠️ not done yet. You need to paste your own key in.

---

## 5. Verifying the setup

```powershell
python setup/verify_setup.py --embed
```

Result on day 1:

| Check | Result |
|---|---|
| Python version | ✅ 3.13.3 |
| Core packages | ✅ numpy, openai, python-dotenv, pytest |
| sentence-transformers | ✅ 6.3.0 |
| git | ✅ |
| `.env` settings | ❌ `LLM_API_KEY is not filled in` (expected; add your key) |
| Embedding model | ✅ `all-MiniLM-L6-v2` → each text becomes a **vector of 384 numbers** |

That last line is the core of semantic search: similar meanings give vectors that point in similar directions.

`python setup/verify_setup.py --llm` checks the LLM connection, but only after **Task 0** (writing `chat()`).

---

## 6. The knowledge base (corpus)

```powershell
python scripts/fetch_corpus.py
```

- Downloads **CP-Algorithms** (https://cp-algorithms.com), a trusted set of DSA articles.
- Result: **164 articles** in `data/raw/cp-algorithms/src`.
- It's pinned to one exact commit, so everyone in the course has *identical* text, which makes results comparable.
- It's downloaded, not stored in the repo, because of its license (CC BY-SA 4.0). `data/` is git-ignored.

This is the "library" the tutor will search in Week 1.

---

## 7. Starting point of the tests

```powershell
python -m pytest
```

- **40 tests** for Week 1, and **all 40 fail** with `NotImplementedError`.
- That's correct: the `TODO`s in `tutor/` haven't been written yet. Each failing test turns green as we complete a task.

| Test file | Tests | Task |
|---|---|---|
| `test_task0_llm.py` | 2 | Talk to an LLM (`chat()`, `ask()`) |
| `test_task1_chunker.py` | 13 | Split articles into chunks |
| `test_task2_bm25.py` | 11 | Keyword search (BM25) |
| `test_task3_dense.py` | 7 | Embedding search (cosine similarity) |
| `test_task4_metrics.py` | 3 | Measure retrieval quality (hit rate, recall) |
| `test_task5_rag.py` | 4 | Answers with citations |

---

## Daily routine from now on

```powershell
cd "C:\acadmics\sem 5\wids-dsa-tutor"
.\.venv\Scripts\activate
python -m pytest            # see what's passing
```

Run commands from the repo's top folder (where `README.md` is), or you'll get `No module named 'tutor'`.

## To do next

1. Paste your Groq (or Gemini) key into `.env`, then re-run `python setup/verify_setup.py`. Every line should be ✅.
2. Open `week1/README.md` and start **Task 0: first LLM call**.
