"""Settings, model names and file locations."""

import os
from dotenv import load_dotenv


load_dotenv()


API_KEY = os.getenv("GEMINI_API_KEY")

GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSION = 768

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 4


# ---------------------------------------------------
# LEARNER MASTERY MODEL (EMA)
# ---------------------------------------------------

# Project root (one level above this package).
APP_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
