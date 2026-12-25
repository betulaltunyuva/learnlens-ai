"""Answers with clickable citations and a preview card per cited source.

A click on a citation scrolls to its card (plain page anchors, no rerun, so
the answer stays on screen): the rendered PDF page, the slide's text and
images, or the lecture video starting at the cited moment.
"""

from __future__ import annotations

from typing import Any, Mapping

import pymupdf as fitz
import streamlit as st

from learnlens.citations import SourceRef, anchor_id, link_citations
from learnlens.ui.components import eyebrow_label

PDF_PREVIEW_ZOOM = 1.6


def _uploaded_files(key: str) -> list[Any]:
    """Current files of an uploader widget (single file or list)."""

    value = st.session_state.get(key)

    if not value:
        return []

    return list(value) if isinstance(value, (list, tuple)) else [value]


def _uploaded_file(key: str, name: str) -> Any | None:

    return next(
        (file for file in _uploaded_files(key) if getattr(file, "name", None) == name),
        None,
    )


def pdf_page_png(pdf_bytes: bytes, page_number: int, zoom: float = PDF_PREVIEW_ZOOM) -> bytes | None:
    """PNG of a 1-based PDF page, or None if the page does not exist."""

    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:

        if not 1 <= page_number <= document.page_count:
            return None

        page = document.load_page(page_number - 1)
        return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")


def _cached_pdf_page(name: str, page_number: int) -> bytes | None:

    uploaded = _uploaded_file("pdf_uploader", name)

    if uploaded is None:
        return None

    cache = st.session_state.setdefault("_pdf_page_previews", {})
    key = (name, len(uploaded.getvalue()), page_number)

    if key not in cache:
        cache[key] = pdf_page_png(uploaded.getvalue(), page_number)

    return cache[key]


def _slide_unit(name: str, slide_number: int) -> dict[str, Any] | None:

    return next(
        (
            slide for slide in st.session_state.get("slide_chunks", [])
            if slide.get("file") == name and slide.get("slide") == slide_number
        ),
        None,
    )


def _render_preview(ref: SourceRef) -> None:

    if ref.kind == "pdf":

        png = _cached_pdf_page(ref.file, ref.number or 0)

        if png:
            st.image(png, caption=ref.label, width=520)
        else:
            st.caption("Page preview is available while the PDF is uploaded.")

    elif ref.kind == "slide":

        slide = _slide_unit(ref.file, ref.number or 0)

        if slide is None:
            st.caption("Slide preview is available while the deck is uploaded.")
            return

        text = str(slide.get("text", "")).strip()[:1200]
        # Keep the slide's line breaks (Markdown would join them).
        st.markdown(text.replace("\n", "  \n") if text else "_No text on this slide._")

        images = slide.get("images", [])[:2]

        if images:
            columns = st.columns(len(images))
            for column, image in zip(columns, images):
                with column:
                    st.image(image["bytes"], width=260)

    elif ref.kind == "video":

        video = _uploaded_file("video_uploader", ref.file)

        if video is None:
            st.caption("Video preview is available while the video is uploaded.")
        else:
            st.video(video, start_time=int(ref.start_seconds))
            st.caption(f"Starts at {ref.start} (segment {ref.start} – {ref.end}).")


def keyword_match_note(source: Mapping[str, Any]) -> str:
    """" · Keyword match: 2.31" when hybrid search found shared terms, else ""."""

    score = float(source.get("keyword_score") or 0.0)
    return f" · Keyword match: {score:.2f}" if score > 0 else ""


def render_source_cards(sources: list[SourceRef], anchor_prefix: str) -> None:

    eyebrow_label(f"Cited sources ({len(sources)}) · click a citation to jump here")

    for number, ref in enumerate(sources, start=1):

        with st.container(border=True):

            # Anchor target for the links in the answer (fixed text only).
            st.html(f'<span id="{anchor_id(anchor_prefix, number)}"></span>')

            st.markdown(f"**{number}. {ref.label}**")

            try:
                _render_preview(ref)
            except Exception:
                st.caption("Preview could not be rendered for this source.")


def render_cited_answer(answer: str, anchor_prefix: str) -> list[SourceRef]:
    """Shows the answer with linked citations, then the source cards."""

    linked_answer, sources = link_citations(answer, anchor_prefix)

    st.markdown(linked_answer)

    if sources:
        render_source_cards(sources, anchor_prefix)

    return sources
