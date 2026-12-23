"""Embeddings, the unified knowledge base and retrieval."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
from learnlens.schemas import KnowledgeUnit

import hashlib
import logging
import os

import numpy as np
import streamlit as st
from google.genai import types
from learnlens import config
from learnlens.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL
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


def retrieve_chunks(
    question: str,
    chunks: Sequence[dict[str, Any]],
    document_embeddings: np.ndarray,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    question_embedding = create_question_embedding(question)

    similarities = cosine_similarity(
        question_embedding,
        document_embeddings
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        result = chunks[index].copy()
        result["score"] = float(similarities[index])
        results.append(result)

    return results

# ---------------------------------------------------
# UNIFIED MULTIMODAL KNOWLEDGE BASE
# ---------------------------------------------------

def build_unified_knowledge_base():

    items = []
    vectors = []

    # -----------------------------
    # PDF SOURCES
    # -----------------------------

    if (
        "chunks" in st.session_state
        and "embeddings" in st.session_state
    ):

        for chunk, vector in zip(
            st.session_state.chunks,
            st.session_state.embeddings
        ):

            item = chunk.copy()

            item["source_type"] = "pdf"

            item["citation"] = (
                f"[{item['file']}, "
                f"Page {item['page']}]"
            )

            items.append(item)
            vectors.append(vector)

    # -----------------------------
    # SLIDE SOURCES
    # -----------------------------

    if (
        "slide_chunks" in st.session_state
        and "slide_embeddings" in st.session_state
    ):

        for slide, vector in zip(
            st.session_state.slide_chunks,
            st.session_state.slide_embeddings
        ):

            item = slide.copy()

            item["source_type"] = "slide"

            item["citation"] = (
                f"[{item['file']}, "
                f"Slide {item['slide']}]"
            )

            items.append(item)
            vectors.append(vector)

    # -----------------------------
    # VIDEO SOURCES
    # -----------------------------

    if (
        "video_chunks" in st.session_state
        and "video_embeddings" in st.session_state
    ):

        for video_chunk, vector in zip(
            st.session_state.video_chunks,
            st.session_state.video_embeddings
        ):

            item = video_chunk.copy()

            item["source_type"] = "video"

            item["citation"] = (
                f"[{item['file']}, "
                f"{item['start']} - "
                f"{item['end']}]"
            )

            items.append(item)
            vectors.append(vector)

    if not items:
        return [], None

    # Attach cached topic / subtopic / key concept /
    # prerequisite tags (no API call here).
    apply_knowledge_tags(items)

    vectors = np.array(
        vectors,
        dtype=np.float32
    )

    return items, vectors


def retrieve_unified_sources(
    question: str,
    items: Sequence[KnowledgeUnit],
    vectors: np.ndarray,
    top_k: int = 6,
) -> list[KnowledgeUnit]:

    question_embedding = (
        create_question_embedding(
            question
        )
    )

    similarities = cosine_similarity(
        question_embedding,
        vectors
    )

    top_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    results = []

    for index in top_indices:

        item = items[index].copy()

        item["score"] = float(
            similarities[index]
        )

        results.append(item)

    return results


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
