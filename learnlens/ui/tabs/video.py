"""Video Understanding tab."""

import streamlit as st
from learnlens.ingestion import (
    create_video_knowledge_chunks,
    load_cached_video_segments,
    release_video_file,
    save_cached_video_segments,
    upload_video_to_gemini,
    video_signature,
)
from learnlens.llm import describe_api_error
from learnlens.retrieval import create_embeddings
from learnlens.tutor import answer_video_question
from learnlens.ui.components import eyebrow_label, section_header, status_badges


# ===================================================
# TAB 5 - VIDEO UNDERSTANDING
# ===================================================

def render():

    section_header(
        "🎞️ Video Learning Materials",
        "Upload a lecture recording. Gemini splits it into "
        "timestamped segments that the tutor can cite.",
        eyebrow="Step 2 · Learning materials"
    )

    with st.container(key="card_upload_video"):

        uploaded_video = st.file_uploader(
            "Upload an educational video",
            type=[
                "mp4",
                "mov",
                "avi",
                "mpeg",
                "mpg",
                "webm",
                "wmv"
            ],
            key="video_uploader"
        )

    if uploaded_video:

        video_col, _ = st.columns([3, 2])

        with video_col:

            st.video(
                uploaded_video.getvalue()
            )

        st.caption(
            f"File: {uploaded_video.name}"
        )

        # -------------------------------------------
        # ADD VIDEO TO KNOWLEDGE BASE
        # -------------------------------------------

        video_failure = st.session_state.get(
            "video_kb_failure"
        )

        if (
            video_failure
            and video_failure.get("name") == uploaded_video.name
        ):

            # Do not call Gemini again on every rerun after a
            # failure; retry only on request.
            st.error(
                "Video could not be added to the knowledge base: "
                + video_failure.get("message", "")
            )

            if st.button(
                "Retry video processing",
                key="retry_video_kb"
            ):
                st.session_state.pop("video_kb_failure", None)
                st.rerun()

        else:

            try:

                with st.spinner(
                    "Building semantic knowledge base from video…"
                ):

                    if (
                        "video_chunks" not in st.session_state
                        or st.session_state.get("video_kb_name")
                        != uploaded_video.name
                    ):

                        signature = video_signature(
                            uploaded_video.getvalue()
                        )

                        # Same video as before: segments from the disk
                        # cache, no upload and no Gemini call.
                        video_chunks = load_cached_video_segments(
                            signature,
                            uploaded_video.name
                        )

                        st.session_state.video_kb_cached = (
                            video_chunks is not None
                        )

                        if video_chunks is None:

                            video_chunks = (
                                create_video_knowledge_chunks(
                                    upload_video_to_gemini(
                                        uploaded_video
                                    ),
                                    uploaded_video.name
                                )
                            )

                            if not video_chunks:
                                raise ValueError(
                                    "Gemini returned no usable "
                                    "video segments."
                                )

                            save_cached_video_segments(
                                signature,
                                video_chunks
                            )

                        video_embeddings = (
                            create_embeddings(
                                video_chunks
                            )
                        )

                        st.session_state.video_chunks = (
                            video_chunks
                        )

                        st.session_state.video_embeddings = (
                            video_embeddings
                        )

                        st.session_state.video_kb_name = (
                            uploaded_video.name
                        )

                        st.rerun()

                if (
                    "video_chunks" in st.session_state
                    and st.session_state.get("video_kb_name")
                    == uploaded_video.name
                ):

                    status_badges([
                        "Segments reused from cache (no API call)"
                        if st.session_state.get("video_kb_cached")
                        else "Video processed by Gemini",
                        f"{len(st.session_state.video_chunks)} "
                        "timestamped segments",
                        "Embeddings ready",
                        "Added to shared knowledge base"
                    ])

                    with st.expander("🎬 Timestamped segments"):

                        for video_segment in st.session_state.video_chunks:

                            st.markdown(
                                f"**{video_segment.get('start', '?')} – "
                                f"{video_segment.get('end', '?')}** · "
                                f"{video_segment.get('topic', '')}"
                            )

                            st.caption(
                                str(video_segment.get("text", ""))
                            )

            except Exception as e:

                for stale_key in (
                    "video_chunks",
                    "video_embeddings",
                    "video_kb_name"
                ):
                    st.session_state.pop(stale_key, None)

                st.session_state.video_kb_failure = {
                    "name": uploaded_video.name,
                    "message": describe_api_error(e)
                }

                st.rerun()

        st.divider()

        # -------------------------------------------
        # VIDEO QUESTION
        # -------------------------------------------

        st.subheader(
            "💬 Ask About This Video"
        )

        video_question = st.text_input(
            "Ask a question about the video:",
            key="video_question"
        )

        if st.button(
            "Ask Video",
            type="primary",
            key="ask_video"
        ):

            if not video_question.strip():

                st.warning(
                    "Please enter a question."
                )

            else:

                try:

                    with st.spinner(
                        "Analyzing video…"
                    ):

                        # Uploaded once per video and session, only
                        # when a question needs the video itself.
                        video_ref = upload_video_to_gemini(
                            uploaded_video
                        )

                        answer = (
                            answer_video_question(
                                video_ref,
                                video_question
                            )
                        )

                    with st.container(key="card_video_answer"):

                        eyebrow_label("Answer")

                        st.write(answer)

                except Exception as e:

                    st.error(
                        f"Video analysis failed: {describe_api_error(e)}"
                    )

    else:

        st.info(
            "No video uploaded yet. Short lecture clips work best; "
            "processing uses Gemini and can take a minute."
        )

        # Uploader emptied: remove the video part of the
        # knowledge base so stale material is not used.
        for stale_key in (
            "video_chunks",
            "video_embeddings",
            "video_kb_name",
            "video_kb_failure",
            "video_kb_cached"
        ):
            st.session_state.pop(stale_key, None)

        # ...and delete the uploaded copy from Gemini.
        release_video_file()
