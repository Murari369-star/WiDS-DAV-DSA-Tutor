"""Project-wide settings, read from environment variables (and a local .env file).

You should not need to edit this file. Put your keys in `.env` (copy `.env.example`).
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
EMB_CACHE_DIR = DATA_DIR / "embeddings"
OUTPUT_DIR = ROOT / "outputs"
BENCHMARK_DIR = ROOT / "benchmark"

# LLM provider: any OpenAI-compatible endpoint (Groq, Gemini, Ollama, OpenAI, ...)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
# Optional, for "thinking" models such as gemini-4-hydrogen: how hard the model reasons before it
# answers (e.g. "low", "high"). Empty = don't send it, so the provider's default is used.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "")

# Embedding model (runs locally via sentence-transformers)
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Some embedding models expect a fixed prefix in front of search queries
# (e.g. BAAI/bge-small-en-v1.5 -> "Represent this sentence for searching relevant passages: ").
EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "")
