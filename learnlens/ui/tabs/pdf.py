"""PDF RAG tab."""

import streamlit as st
from learnlens.config import GENERATION_MODEL, TOP_K
from learnlens.ingestion import collect_source_image_parts, extract_pdf_chunks
from learnlens.llm import UNTRUSTED_CONTENT_RULE, client, describe_api_error, wrap_untrusted
from learnlens.retrieval import create_embeddings, retrieve_chunks
from learnlens.text_utils import create_file_signature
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
                        with st.spinner("Searching learning materials…"):
                            retrieved_chunks = retrieve_chunks(
                                question,
                                chunks,
                                embeddings,
                                TOP_K
                            )

                        context_parts = []

                        for number, chunk in enumerate(retrieved_chunks, start=1):
                            context_parts.append(
                                f"""
SOURCE {number}

File: {chunk['file']}
Page: {chunk['page']}

{chunk['text']}
"""
                            )

                        context = "\n".join(context_parts)

                        prompt = f"""
You are LearnLens AI, a personalized learning assistant.

The student asked a question about uploaded learning
materials.

You have been given only the most relevant sections
retrieved by a semantic search system.

IMPORTANT RULES:

1. Answer ONLY using the retrieved sources below.
2. Do not add outside information.
3. If the answer cannot be determined from these sources,
   clearly say that the information was not found in the
   uploaded learning material.
4. Explain the answer clearly as a tutor.
5. Answer in the same language as the student's question.
6. Cite the source at the relevant part of the answer using:

   [File name, Page X]

7. Do not invent page numbers or sources.

{UNTRUSTED_CONTENT_RULE}

RETRIEVED SOURCES:

{wrap_untrusted("material", context)}

STUDENT QUESTION:

{question}
"""

                        # Figures from the retrieved pages
                        # (max 2 per page, each page once).
                        pdf_contents = [prompt]

                        pdf_contents.extend(
                            collect_source_image_parts(
                                retrieved_chunks,
                                source_types=("pdf",),
                                max_per_source=2
                            )
                        )

                        with st.spinner("Generating grounded answer…"):
                            response = client.models.generate_content(
                                model=GENERATION_MODEL,
                                contents=pdf_contents
                            )

                        with st.container(key="card_pdf_answer"):

                            eyebrow_label("Answer")

                            st.write(response.text)

                        eyebrow_label("Sources used")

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
