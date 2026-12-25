"""Settings, model names and file locations."""

import os
from dotenv import load_dotenv


load_dotenv()


API_KEY = os.getenv("GEMINI_API_KEY")

GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768

# RAGAS judge. A different model than the one that writes the answers, to
# reduce self-evaluation bias; override with LEARNLENS_JUDGE_MODEL.
JUDGE_MODEL = os.getenv("LEARNLENS_JUDGE_MODEL", "gemini-3-flash-preview")
JUDGE_MAX_TOKENS = 8192

# How sources are found: "hybrid" fuses embedding similarity with BM25
# keyword search; "dense" (embeddings only) and "keyword" are for comparison.
RETRIEVAL_MODE = os.getenv("LEARNLENS_RETRIEVAL", "hybrid").strip().lower() or "hybrid"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 4

# Project root (one level above this package).
APP_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Off (default): one local learner whose progress lives in
# learner_state.json. On (for a shared or hosted app): every
# visitor gets an own learner id, carried in the URL
# (?learner=...), with progress in data/learners/<id>.json.
MULTI_USER = os.getenv(
    "LEARNLENS_MULTI_USER", ""
).strip().lower() in ("1", "true", "yes", "on")

LEARNER_DATA_DIR = os.path.join(APP_DIR, "data", "learners")

# Public demo protection: maximum AI requests per browser session
# (0 = unlimited, the default for local use). Video uploads and RAGAS
# evaluations count more because they cost more quota.
MAX_CALLS_PER_SESSION = int(
    os.getenv("LEARNLENS_MAX_CALLS_PER_SESSION", "0") or 0
)
