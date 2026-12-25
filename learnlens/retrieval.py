"""Embeddings, the unified knowledge base and retrieval."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
from learnlens.schemas import KnowledgeUnit

import hashlib
import logging
import math
import os
import re
from collections import Counter

import numpy as np
import streamlit as st
from google.genai import types
from learnlens import config
from learnlens.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL, RETRIEVAL_MODE
from learnlens.knowledge_tags import apply_knowledge_tags
from learnlens.llm import embed_content, embedding_values

logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 40


# ---------------------------------------------------
# EMBEDDING CACHE (disk, keyed by model + dimension + text)
# ---------------------------------------------------

def embedding_cache_dir() -> str:

    return os.path.join(config.APP_DIR, "data", "embedding_cache")


def embedding_cache_key(text: str) -> str:

    return hashlib.sha256(
        f"{EMBEDDING_MODEL}|{EMBEDDING_DIMENSION}|{text}".encode("utf-8")
    ).hexdigest()


def _embedding_cache_path(key: str) -> str:

    return os.path.join(embedding_cache_dir(), key[:2], key + ".npy")


def load_cached_embedding(key: str) -> np.ndarray | None:

    try:
        vector = np.load(_embedding_cache_path(key))
    except (OSError, ValueError):
        return None

    if vector.shape != (EMBEDDING_DIMENSION,):
        return None

    return vector.astype(np.float32)


def save_cached_embedding(key: str, vector: np.ndarray) -> None:
    """Atomic write; a failing cache never breaks an upload."""

    path = _embedding_cache_path(key)

    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temporary = path + ".tmp.npy"
        np.save(temporary, np.asarray(vector, dtype=np.float32))
        os.replace(temporary, path)

    except OSError as error:
        logger.warning("Embedding cache write failed: %s", error)


def create_embeddings(chunks: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """
    Embeds every chunk's text. Texts embedded before (same model and
    dimension) come from the disk cache, so re-uploading material in a
    new session costs no API calls.
    """

    keys = [embedding_cache_key(chunk["text"]) for chunk in chunks]
    vectors = [load_cached_embedding(key) for key in keys]
    missing = [index for index, vector in enumerate(vectors) if vector is None]

    for start in range(0, len(missing), EMBEDDING_BATCH_SIZE):
        batch = missing[start:start + EMBEDDING_BATCH_SIZE]

        contents = [
            types.Content(
                parts=[
                    types.Part.from_text(text=chunks[index]["text"])
                ]
            )
            for index in batch
        ]

        result = embed_content(
            model=EMBEDDING_MODEL,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        for index, values in zip(batch, embedding_values(result, len(batch))):
            vector = np.array(values, dtype=np.float32)
            vectors[index] = vector
            save_cached_embedding(keys[index], vector)

    if chunks:
        logger.info(
            "Embeddings: %d from cache, %d new",
            len(chunks) - len(missing),
            len(missing)
        )

    return np.array(vectors, dtype=np.float32)


def create_question_embedding(question: str) -> np.ndarray:
    result = embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION
        )
    )

    return np.array(
        embedding_values(result, 1)[0],
        dtype=np.float32
    )


def cosine_similarity(query_vector: np.ndarray, document_vectors: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(document_vectors, axis=1)

    similarities = (
        document_vectors @ query_vector
    ) / (
        document_norms * query_norm + 1e-10
    )

    return similarities


# ---------------------------------------------------
# KEYWORD SEARCH (BM25) AND HYBRID FUSION
# ---------------------------------------------------
# Embeddings find answers phrased differently from the material; exact
# terms ("Ward's method", "k-means++", "Minkowski", numbers from a worked
# example) are what keyword search is good at. Hybrid mode fuses both
# rankings with Reciprocal Rank Fusion, which needs no score calibration.

RETRIEVAL_MODES = ("hybrid", "dense", "keyword")
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

STOPWORDS = frozenset("""
a an and are as at be by can do does for from has have how i in into is it its
of on or so that the their them then there these this to was what when where
which who why will with you your should would could about than also only not
bir bu ve ile için mi mı mu mü ne nasıl neden nedir da de ki gibi olan ya
""".split())

_TOKEN_PATTERN = re.compile(r"\w+(?:[-'’]\w+)*")


def _normalize_token(token: str) -> str:
    """Light English plural folding: "clusters" -> "cluster"."""

    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """
    Lower-cased word tokens without stopwords. A hyphenated term is kept
    whole and also split, so "k-means" matches both "k-means" and "means".
    """

    tokens: list[str] = []

    for match in _TOKEN_PATTERN.findall(text.casefold()):
        word = match.replace("’", "'")
        if word.endswith("'s"):
            word = word[:-2]
        parts = re.split(r"[-']", word)
        candidates = [word] + (parts if len(parts) > 1 else [])
        tokens.extend(
            _normalize_token(token)
            for token in candidates
            if token and token not in STOPWORDS
        )

    return tokens


def bm25_scores(query: str, documents: Sequence[str]) -> np.ndarray:
    """Okapi BM25 score of every document for the query (0 = no shared term)."""

    corpus = [tokenize(document) for document in documents]
    scores = np.zeros(len(corpus), dtype=np.float32)
    query_terms = set(tokenize(query))

    if not corpus or not query_terms:
        return scores

    average_length = sum(len(tokens) for tokens in corpus) / len(corpus) or 1.0
    frequencies = [Counter(tokens) for tokens in corpus]

    for term in query_terms:
        document_frequency = sum(1 for counts in frequencies if term in counts)
        if not document_frequency:
            continue
        idf = math.log(1 + (len(corpus) - document_frequency + 0.5) / (document_frequency + 0.5))

        for index, counts in enumerate(frequencies):
            frequency = counts.get(term, 0)
            if frequency:
                length_norm = 1 - BM25_B + BM25_B * len(corpus[index]) / average_length
                scores[index] += idf * frequency * (BM25_K1 + 1) / (frequency + BM25_K1 * length_norm)

    return scores


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> dict[int, float]:
    """sum(1 / (k + rank)) over the rankings each index appears in (rank from 1)."""

    fused: dict[int, float] = {}

    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank)

    return fused


def rank_sources(
    question: str,
    question_embedding: np.ndarray | None,
    texts: Sequence[str],
    vectors: np.ndarray | None,
    mode: str = RETRIEVAL_MODE,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """
    Orders the sources for a question. Returns (indices best first, cosine
    similarities, BM25 scores). The similarities are zeros in keyword mode.
    """

    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown retrieval mode {mode!r}; use one of {RETRIEVAL_MODES}.")

    count = len(texts)

    if mode != "keyword" and question_embedding is not None and vectors is not None:
        similarities = cosine_similarity(question_embedding, vectors)
    else:
        similarities = np.zeros(count, dtype=np.float32)

    keyword_scores = bm25_scores(question, texts) if mode != "dense" else np.zeros(count, dtype=np.float32)

    # Stable sorts keep the original order for ties.
    dense_ranking: list[int] = [int(i) for i in np.argsort(-similarities, kind="stable")]
    keyword_ranking: list[int] = [
        int(i) for i in np.argsort(-keyword_scores, kind="stable") if keyword_scores[i] > 0
    ]

    if mode == "dense":
        order = dense_ranking
    elif mode == "keyword":
        order = keyword_ranking + [i for i in dense_ranking if keyword_scores[i] <= 0]
    else:
        fused = reciprocal_rank_fusion([dense_ranking, keyword_ranking])
        order = sorted(range(count), key=lambda i: (-fused.get(i, 0.0), -float(similarities[i])))

    return order, similarities, keyword_scores


def _ranked_copies(
    question: str,
    sources: Sequence[Mapping[str, Any]],
    vectors: np.ndarray,
    top_k: int,
    mode: str | None,
) -> list[dict[str, Any]]:

    mode = mode or RETRIEVAL_MODE
    question_embedding = create_question_embedding(question) if mode != "keyword" else None

    order, similarities, keyword_scores = rank_sources(
        question,
        question_embedding,
        [str(source.get("text", "")) for source in sources],
        vectors,
        mode
    )

    results = []

    for index in order[:top_k]:
        result = dict(sources[index])
        result["score"] = float(similarities[index])
        result["keyword_score"] = float(keyword_scores[index])
        results.append(result)

    return results


def retrieve_chunks(
    question: str,
    chunks: Sequence[dict[str, Any]],
    document_embeddings: np.ndarray,
    top_k: int = 4,
    mode: str | None = None,
) -> list[dict[str, Any]]:

    return _ranked_copies(question, chunks, document_embeddings, top_k, mode)


# ---------------------------------------------------
# UNIFIED MULTIMODAL KNOWLEDGE BASE
# ---------------------------------------------------

def make_knowledge_units(
    pdf: tuple[Sequence[dict[str, Any]], np.ndarray] | None = None,
    slides: tuple[Sequence[dict[str, Any]], np.ndarray] | None = None,
    video: tuple[Sequence[dict[str, Any]], np.ndarray] | None = None,
) -> tuple[list[KnowledgeUnit], np.ndarray | None]:
    """
    One knowledge base from (chunks, vectors) pairs per modality, each unit
    with its source type and fixed citation. Used by the app and the
    command-line evaluation (scripts/run_eval.py).
    """

    citation_of = {
        "pdf": lambda unit: f"[{unit['file']}, Page {unit['page']}]",
        "slide": lambda unit: f"[{unit['file']}, Slide {unit['slide']}]",
        "video": lambda unit: f"[{unit['file']}, {unit['start']} - {unit['end']}]",
    }

    items: list[KnowledgeUnit] = []
    vectors: list[np.ndarray] = []

    for source_type, pair in (("pdf", pdf), ("slide", slides), ("video", video)):

        if pair is None:
            continue

        for chunk, vector in zip(*pair):

            item = dict(chunk)
            item["source_type"] = source_type
            item["citation"] = citation_of[source_type](item)

            items.append(item)  # type: ignore[arg-type]
            vectors.append(vector)

    if not items:
        return [], None

    return items, np.array(vectors, dtype=np.float32)


def build_unified_knowledge_base():
    """The knowledge base of this session's uploads, with cached tags."""

    def pair(chunks_key, vectors_key):

        if chunks_key in st.session_state and vectors_key in st.session_state:
            return (
                st.session_state[chunks_key],
                st.session_state[vectors_key]
            )

        return None

    items, vectors = make_knowledge_units(
        pdf=pair("chunks", "embeddings"),
        slides=pair("slide_chunks", "slide_embeddings"),
        video=pair("video_chunks", "video_embeddings")
    )

    if not items:
        return [], None

    # Attach cached topic / subtopic / key concept /
    # prerequisite tags (no API call here).
    apply_knowledge_tags(items)

    return items, vectors


def retrieve_unified_sources(
    question: str,
    items: Sequence[KnowledgeUnit],
    vectors: np.ndarray,
    top_k: int = 6,
    mode: str | None = None,
) -> list[KnowledgeUnit]:
    """Top sources for a question (hybrid search unless mode says otherwise)."""

    return _ranked_copies(question, items, vectors, top_k, mode)  # type: ignore[return-value]


def filter_items_by_scope(
    items: Sequence[KnowledgeUnit],
    vectors: np.ndarray,
    scope: str,
) -> tuple[list[KnowledgeUnit], np.ndarray | None]:

    scope_types = {
        "PDF": "pdf",
        "Slides": "slide",
        "Video": "video"
    }

    filtered_items = []
    filtered_vectors = []

    for index, item in enumerate(items):

        if (
            scope == "All Materials"
            or item["source_type"] == scope_types.get(scope)
        ):

            filtered_items.append(item)
            filtered_vectors.append(vectors[index])

    if not filtered_items:
        return [], None

    return (
        filtered_items,
        np.array(filtered_vectors, dtype=np.float32)
    )
