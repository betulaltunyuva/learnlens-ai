"""PDF RAG tab."""

import streamlit as st
from learnlens.citations import link_citations
from learnlens.ui.source_preview import keyword_match_note, render_source_cards
from learnlens.ingestion import extract_pdf_chunks
from learnlens.llm import describe_api_error
from learnlens.retrieval import create_embeddings
from learnlens.text_utils import create_file_signature
from learnlens.tutor import answer_pdf_question
from learnlens.ui.components import eyebrow_label, section_header, status_badges


# ===================================================
# TAB 1 - PDF RAG
# ===================================================

def render():

    section_header(
        "📄 PDF Learning Materials",
        "Upload textbooks, notes or lecture PDFs. LearnLens indexes "
        "the text and relevant figures for cited answers.",
        eyebrow="Step 2 · Learning materials"
    )

    with st.container(key="card_upload_pdf"):

        uploaded_files = st.file_uploader(
            "Upload PDF learning materials",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader"
        )

    if uploaded_files:

        uploaded_data = [
            (uploaded_file.name, uploaded_file.getvalue())
            for uploaded_file in uploaded_files
        ]

        signature = create_file_signature(uploaded_data)

        pdf_failure = st.session_state.get("pdf_index_failure")

        if (
            pdf_failure
            and pdf_failure.get("signature") == signature
        ):

            # Do not call the embedding API again on every
            # rerun after a failure; retry only on request.
            st.error(
                "The PDF index could not be created: "
                + pdf_failure.get("message", "")
            )

            if st.button("Retry PDF processing", key="retry_pdf_index"):
                st.session_state.pop("pdf_index_failure", None)
                st.rerun()

        elif (
            "document_signature" not in st.session_state
            or st.session_state.document_signature != signature
        ):

            with st.spinner("Indexing learning materials…"):
                try:
                    chunks, full_text, file_infos = extract_pdf_chunks(uploaded_data)

                    if not chunks:
                        raise ValueError(
                            "No readable text or figures were "
                            "found in the PDFs."
                        )

                    embeddings = create_embeddings(chunks)

                    st.session_state.document_signature = signature
                    st.session_state.chunks = chunks
                    st.session_state.embeddings = embeddings
                    st.session_state.full_text = full_text
                    st.session_state.file_infos = file_infos

                except Exception as e:

                    for stale_key in (
                        "document_signature",
                        "chunks",
                        "embeddings",
                        "full_text",
                        "file_infos"
                    ):
                        st.session_state.pop(stale_key, None)

                    st.session_state.pdf_index_failure = {
                        "signature": signature,
                        "message": describe_api_error(e)
                    }

                    st.rerun()

        pdf_index_ready = (
            st.session_state.get("document_signature") == signature
            and "chunks" in st.session_state
        )

        if pdf_index_ready:

            chunks = st.session_state.chunks
            embeddings = st.session_state.embeddings
            full_text = st.session_state.full_text
            file_infos = st.session_state.file_infos

            pdf_figure_pages = {
                (chunk["file"], chunk["page"]): len(chunk.get("images", []))
                for chunk in chunks
            }

            pdf_figure_count = sum(pdf_figure_pages.values())

            status_badges([
                f"{len(file_infos)} file(s) indexed",
                f"{sum(info['pages'] for info in file_infos)} pages",
                f"{len(chunks)} knowledge chunks",
                f"{pdf_figure_count} figure(s)",
                f"Embeddings ready ({embeddings.shape[1]}-d)"
            ])

            with st.expander("📑 Indexed files and extracted text"):

                for info in file_infos:
                    st.write(
                        f"• {info['name']} — {info['pages']} page(s)"
                    )

                if pdf_figure_count:
                    st.caption(
                        f"🖼️ {pdf_figure_count} embedded figure(s) "
                        "extracted (max 2 per page); they are sent to "
                        "Gemini when their page is retrieved."
                    )

                st.text_area(
                    "PDF Content",
                    full_text,
                    height=300
                )

            st.divider()

            st.subheader("💬 Ask About Your PDFs")

            question = st.text_input(
                "Ask a question about the uploaded PDF material:",
                key="pdf_question"
            )

            if st.button("Ask PDF", type="primary"):

                if not question.strip():
                    st.warning("Please enter a question.")

                else:
                    try:
                        with st.spinner("Searching and generating a grounded answer…"):
                            answer_text, retrieved_chunks = answer_pdf_question(
                                question,
                                chunks,
                                embeddings
                            )

                        with st.container(key="card_pdf_answer"):

                            eyebrow_label("Answer")

                            linked_answer, cited_sources = link_citations(
                                answer_text,
                                "pdf"
                            )

                            st.markdown(linked_answer)

                        if cited_sources:
                            render_source_cards(cited_sources, "pdf")

                        eyebrow_label("Retrieved sources")

                        st.caption(
                            " · ".join(
                                f"[{chunk['file']}, Page {chunk['page']}]"
                                for chunk in retrieved_chunks
                            )
                        )

                        with st.expander("📚 Retrieved passages"):
                            for number, chunk in enumerate(retrieved_chunks, start=1):
                                st.markdown(
                                    f"**{number}. {chunk['file']} — "
                                    f"Page {chunk['page']}**"
                                )
                                st.caption(
                                    f"Similarity score: {chunk['score']:.3f}"
                                    + keyword_match_note(chunk)
                                )
                                st.write(chunk["text"])
                                st.divider()

                    except Exception as e:
                        st.error(f"An error occurred: {describe_api_error(e)}")

    else:

        st.info(
            "No PDF uploaded yet. Drop one or more PDFs above — "
            "they join the shared knowledge base used by the "
            "Unified Tutor and Adaptive Assessment."
        )

        # Uploader emptied: remove the PDF part of the
        # knowledge base so stale material is not used.
        for stale_key in (
            "document_signature",
            "chunks",
            "embeddings",
            "full_text",
            "file_infos",
            "pdf_index_failure"
        ):
            st.session_state.pop(stale_key, None)
