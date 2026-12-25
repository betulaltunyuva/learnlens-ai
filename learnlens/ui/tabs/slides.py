"""Slide Understanding tab."""

import hashlib
import streamlit as st
from learnlens.citations import link_citations
from learnlens.ui.source_preview import keyword_match_note, render_source_cards
from learnlens.ingestion import extract_pptx_slides
from learnlens.llm import describe_api_error
from learnlens.retrieval import create_embeddings
from learnlens.tutor import answer_slide_question
from learnlens.ui.components import eyebrow_label, section_header, status_badges


# ===================================================
# TAB 6 - SLIDE UNDERSTANDING
# ===================================================

def render():

    section_header(
        "📽️ Slide Learning Materials",
        "Upload a PowerPoint deck. LearnLens indexes slide text, "
        "tables and embedded images, and cites slide numbers.",
        eyebrow="Step 2 · Learning materials"
    )

    with st.container(key="card_upload_slides"):

        uploaded_pptx = st.file_uploader(
            "Upload PowerPoint presentation",
            type=["pptx"],
            key="pptx_uploader"
        )

    if uploaded_pptx:

        pptx_bytes = uploaded_pptx.getvalue()

        pptx_signature = hashlib.sha256(
            pptx_bytes
        ).hexdigest()

        slides_failure = st.session_state.get(
            "slides_index_failure"
        )

        if (
            slides_failure
            and slides_failure.get("signature") == pptx_signature
        ):

            # Do not call the embedding API again on every
            # rerun after a failure; retry only on request.
            st.error(
                "Presentation could not be processed: "
                + slides_failure.get("message", "")
            )

            if st.button(
                "Retry presentation processing",
                key="retry_slides_index"
            ):
                st.session_state.pop("slides_index_failure", None)
                st.rerun()

        elif (
            st.session_state.get(
                "pptx_signature"
            )
            != pptx_signature
        ):

            try:

                with st.spinner(
                    "Indexing learning materials…"
                ):

                    slide_chunks = (
                        extract_pptx_slides(
                            uploaded_pptx.name,
                            pptx_bytes
                        )
                    )

                    if not slide_chunks:
                        raise ValueError(
                            "The presentation contains no slides."
                        )

                    slide_embeddings = (
                        create_embeddings(
                            slide_chunks
                        )
                    )

                    st.session_state.pptx_signature = (
                        pptx_signature
                    )

                    st.session_state.slide_chunks = (
                        slide_chunks
                    )

                    st.session_state.slide_embeddings = (
                        slide_embeddings
                    )

                    st.rerun()

            except Exception as e:

                for stale_key in (
                    "pptx_signature",
                    "slide_chunks",
                    "slide_embeddings"
                ):
                    st.session_state.pop(stale_key, None)

                st.session_state.slides_index_failure = {
                    "signature": pptx_signature,
                    "message": describe_api_error(e)
                }

                st.rerun()

        slides_index_ready = (
            st.session_state.get("pptx_signature")
            == pptx_signature
            and "slide_chunks" in st.session_state
        )

        if slides_index_ready:

            slide_chunks = (
                st.session_state.slide_chunks
            )

            slide_embeddings = (
                st.session_state.slide_embeddings
            )

            image_count = sum(
                len(slide["images"])
                for slide in slide_chunks
            )

            status_badges([
                "1 presentation indexed",
                f"{len(slide_chunks)} slides",
                f"{image_count} embedded image(s)",
                "Embeddings ready"
            ])

            with st.expander(
                "📑 View extracted slide content"
            ):

                for slide in slide_chunks:

                    st.markdown(
                        f"**Slide {slide['slide']}**"
                    )

                    st.write(
                        slide["text"]
                    )

                    if slide["images"]:

                        st.caption(
                            f"{len(slide['images'])} "
                            "embedded image(s)"
                        )

                    st.divider()

            st.divider()

            st.subheader("💬 Ask About This Presentation")

            slide_question = st.text_input(
                "Ask a question about the presentation:",
                key="slide_question"
            )

            if st.button(
                "Ask Slides",
                type="primary"
            ):

                if not slide_question.strip():

                    st.warning(
                        "Please enter a question."
                    )

                else:

                    try:

                        with st.spinner(
                            "Searching learning materials…"
                        ):

                            (
                                slide_answer,
                                retrieved_slides
                            ) = answer_slide_question(
                                slide_question,
                                slide_chunks,
                                slide_embeddings
                            )

                        linked_answer, cited_sources = link_citations(
                            slide_answer,
                            "slides"
                        )

                        with st.container(key="card_slide_answer"):

                            eyebrow_label("Answer")

                            st.markdown(linked_answer)

                        if cited_sources:
                            render_source_cards(cited_sources, "slides")

                        eyebrow_label("Retrieved sources")

                        st.caption(
                            " · ".join(
                                f"[{slide['file']}, Slide {slide['slide']}]"
                                for slide in retrieved_slides
                            )
                        )

                        with st.expander(
                            "📚 Retrieved slides"
                        ):

                            for slide in (
                                retrieved_slides
                            ):

                                st.markdown(
                                    f"**Slide "
                                    f"{slide['slide']}**"
                                )

                                st.write(
                                    slide["text"]
                                )

                                st.caption(
                                    f"Similarity score: "
                                    f"{slide['score']:.3f}"
                                    + keyword_match_note(slide)
                                )

                                st.divider()

                    except Exception as e:

                        st.error(
                            f"Slide analysis failed: {describe_api_error(e)}"
                        )

    else:

        st.info(
            "No slides uploaded yet. Upload a .pptx deck — for a "
            "quick demo use sample_materials/Clustering_Lecture.pptx."
        )

        # Uploader emptied: remove the slide part of the
        # knowledge base so stale material is not used.
        for stale_key in (
            "pptx_signature",
            "slide_chunks",
            "slide_embeddings",
            "slides_index_failure"
        ):
            st.session_state.pop(stale_key, None)
