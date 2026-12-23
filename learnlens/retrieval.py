"""Embeddings, the unified knowledge base and retrieval."""

import numpy as np
import streamlit as st
from google.genai import types
from learnlens.config import EMBEDDING_DIMENSION, EMBEDDING_MODEL
from learnlens.knowledge_tags import apply_knowledge_tags
from learnlens.llm import client


def create_embeddings(chunks):
    vectors = []
    batch_size = 40

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        contents = [
            types.Content(
                parts=[
                    types.Part.from_text(text=chunk["text"])
                ]
            )
            for chunk in batch
        ]

        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        for embedding in result.embeddings:
            vectors.append(embedding.values)

    return np.array(vectors, dtype=np.float32)


def create_question_embedding(question):
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIMENSION
        )
    )

    return np.array(
        result.embeddings[0].values,
        dtype=np.float32
    )


def cosine_similarity(query_vector, document_vectors):
    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(document_vectors, axis=1)

    similarities = (
        document_vectors @ query_vector
    ) / (
        document_norms * query_norm + 1e-10
    )

    return similarities


def retrieve_chunks(question, chunks, document_embeddings, top_k=4):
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
    question,
    items,
    vectors,
    top_k=6
):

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


def filter_items_by_scope(items, vectors, scope):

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
