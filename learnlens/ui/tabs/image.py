"""Image Understanding tab."""

import streamlit as st
from learnlens.llm import describe_api_error
from learnlens.tutor import answer_image_question
from learnlens.ui.components import eyebrow_label, section_header


# ===================================================
# TAB 2 - IMAGE UNDERSTANDING
# ===================================================

def render():

    section_header(
        "🖼️ Image Understanding",
        "Upload a diagram, chart, handwritten note or screenshot "
        "and ask LearnLens about it.",
        eyebrow="Learning materials"
    )

    with st.container(key="card_upload_image"):

        uploaded_image = st.file_uploader(
            "Upload an image",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=False,
            key="image_uploader"
        )

    if uploaded_image:

        image_col, ask_col = st.columns([1, 1], gap="large")

        with image_col:

            st.image(
                uploaded_image,
                caption=uploaded_image.name,
                width="stretch"
            )

        with ask_col:

            st.subheader("💬 Ask About This Image")

            image_question = st.text_input(
                "Ask a question about the uploaded image:",
                key="image_question"
            )

            if st.button("Ask Image", type="primary"):

                if not image_question.strip():
                    st.warning("Please enter a question.")

                else:
                    try:
                        with st.spinner("Analyzing image…"):
                            image_answer = answer_image_question(
                                uploaded_image,
                                image_question
                            )

                        with st.container(key="card_image_answer"):

                            eyebrow_label("Answer")

                            st.write(image_answer)

                    except Exception as e:
                        st.error(f"An error occurred while analyzing the image: {describe_api_error(e)}")

    else:

        st.info(
            "No image uploaded yet. Images are answered directly "
            "(they are not added to the shared knowledge base)."
        )
