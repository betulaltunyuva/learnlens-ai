"""Unified Tutor tab."""

import numpy as np
import streamlit as st
from learnlens.citations import link_citations
from learnlens.ui.source_preview import keyword_match_note, render_source_cards
from learnlens.grounding import is_refusal_answer
from learnlens.knowledge_tags import KNOWLEDGE_TAG_BATCH_SIZE, auto_tag_knowledge_items, source_topic_tag, tag_knowledge_items
from learnlens.learner_model import record_conversation_mastery
from learnlens.learner_state import save_learner_state
from learnlens.llm import describe_api_error
from learnlens.retrieval import build_unified_knowledge_base, retrieve_unified_sources
from learnlens.tutor import answer_unified_question
from learnlens.ui.components import eyebrow_label, section_header


# ===================================================
# TAB 7 - UNIFIED MULTIMODAL TUTOR
# ===================================================

def render():

    section_header(
        "🎓 Personalized Tutor",
        "Ask questions across all of your uploaded learning materials.",
        eyebrow="Step 4 · Grounded tutoring"
    )

    unified_items, unified_vectors = (
        build_unified_knowledge_base()
    )

    # -------------------------------------------
    # AVAILABLE SOURCES
    # -------------------------------------------

    available_sources = set()

    for item in unified_items:
        available_sources.add(
            item["source_type"]
        )

    source_labels = []

    if "pdf" in available_sources:
        source_labels.append("PDF")

    if "slide" in available_sources:
        source_labels.append("Slides")

    if "video" in available_sources:
        source_labels.append("Video")

    tutor_profile = st.session_state.get(
        "learner_profile",
        {}
    )

    with st.container(horizontal=True, gap="small"):

        st.badge(
            "Level: "
            + str(tutor_profile.get("level", "Intermediate")),
            icon=":material/school:",
            color="violet"
        )

        st.badge(
            "Style: "
            + str(tutor_profile.get("explanation_style", "Balanced")),
            icon=":material/tune:",
            color="blue"
        )

        st.badge(
            (
                f"{len(unified_items)} knowledge units · "
                + ", ".join(source_labels)
            )
            if unified_items
            else "No learning materials yet",
            icon=":material/library_books:",
            color="green" if unified_items else "gray"
        )

        st.badge(
            "Grounded mode",
            icon=":material/verified_user:",
            color="gray"
        )

    if not unified_items:

        st.info(
            "No learning materials yet. Upload a PDF (📄 PDF RAG), "
            "a presentation (📽️ Slide Understanding) or a video "
            "(🎞️ Video Understanding) first — everything joins "
            "this shared knowledge base."
        )

    else:

        # ---------------------------------------
        # ASK
        # ---------------------------------------

        with st.container(key="card_tutor_ask"):

            question_col, scope_col = st.columns(
                [3, 1],
                vertical_alignment="bottom"
            )

            with question_col:

                question = st.text_input(
                    "Ask LearnLens a question:",
                    placeholder=(
                        "e.g. When should I use hierarchical "
                        "clustering instead of k-means?"
                    ),
                    key="unified_question"
                )

            with scope_col:

                search_scope = st.selectbox(
                    "Search scope",
                    [
                        "All Materials",
                        "PDF",
                        "Slides",
                        "Video"
                    ],
                    key="unified_scope"
                )

            ask_clicked = st.button(
                "Ask LearnLens",
                type="primary",
                key="ask_unified",
                icon=":material/send:"
            )

            st.caption(
                "Answers use only your uploaded learning materials and "
                "cite page / slide / timestamp. Questions outside the "
                "materials are declined instead of guessed."
            )

        if ask_clicked:

            if not question.strip():

                st.warning(
                    "Please enter a question."
                )

            else:

                filtered_items = []
                filtered_vectors = []

                for index, item in enumerate(
                    unified_items
                ):

                    include = False

                    if search_scope == "All Materials":
                        include = True

                    elif (
                        search_scope == "PDF"
                        and item["source_type"] == "pdf"
                    ):
                        include = True

                    elif (
                        search_scope == "Slides"
                        and item["source_type"] == "slide"
                    ):
                        include = True

                    elif (
                        search_scope == "Video"
                        and item["source_type"] == "video"
                    ):
                        include = True

                    if include:

                        filtered_items.append(
                            item
                        )

                        filtered_vectors.append(
                            unified_vectors[index]
                        )

                if not filtered_items:

                    st.warning(
                        "No learning materials are available "
                        "for the selected scope."
                    )

                else:

                    filtered_vectors = np.array(
                        filtered_vectors,
                        dtype=np.float32
                    )

                    try:

                        with st.spinner(
                            "Searching learning materials…"
                        ):

                            retrieved_sources = (
                                retrieve_unified_sources(
                                    question,
                                    filtered_items,
                                    filtered_vectors,
                                    min(
                                        6,
                                        len(filtered_items)
                                    )
                                )
                            )

                        with st.spinner(
                            "Generating grounded answer…"
                        ):

                            answer = (
                                answer_unified_question(
                                    question,
                                    retrieved_sources,
                                    st.session_state.get(
                                        "learner_profile",
                                        {}
                                    ),
                                    st.session_state.get(
                                        "topic_performance",
                                        {}
                                    )
                                )
                            )

                        answer_refused = is_refusal_answer(answer)

                        if answer_refused:

                            # Hallucination control is a product
                            # feature, shown calmly (not an error).
                            with st.container(key="card_tutor_refusal"):

                                st.markdown(
                                    "**🔍 Not found in your learning "
                                    "materials**"
                                )

                                st.write(answer)

                                st.caption(
                                    "LearnLens answers only from your "
                                    "uploaded learning materials, so it "
                                    "declines instead of guessing. The "
                                    "learner model is not updated."
                                )

                        else:

                            linked_answer, cited_sources = link_citations(
                                answer,
                                "tutor"
                            )

                            with st.container(key="card_tutor_answer"):

                                eyebrow_label("Answer")

                                st.markdown(linked_answer)

                            # Click a citation above to jump to its card.
                            if cited_sources:
                                render_source_cards(cited_sources, "tutor")

                        # ---------------------------
                        # KNOWLEDGE TAGS FOR THE USED
                        # SOURCES (only missing ones,
                        # cached; never blocks answers)
                        # ---------------------------

                        if not answer_refused:

                            with st.spinner(
                                "Updating knowledge structure…"
                            ):

                                (
                                    new_tag_count,
                                    failed_tag_count
                                ) = auto_tag_knowledge_items(
                                    retrieved_sources
                                )

                            if new_tag_count:

                                st.caption(
                                    f"🧩 Tagged {new_tag_count} new "
                                    "knowledge unit(s) (cached in "
                                    "knowledge_tags.json)."
                                )

                            elif failed_tag_count:

                                st.caption(
                                    "🧩 Knowledge tags could not be "
                                    "generated for these sources; the "
                                    "file name is used as topic."
                                )

                        # ---------------------------
                        # LEARNER MODEL UPDATE
                        # (conversation-based heuristic
                        # evidence, small EMA step)
                        # ---------------------------

                        try:

                            conversation_update = (
                                record_conversation_mastery(
                                    question,
                                    retrieved_sources,
                                    answer
                                )
                            )

                            if conversation_update:

                                save_learner_state()

                                st.caption(
                                    "🧩 Learner model updated "
                                    "(conversation heuristic): "
                                    f"{conversation_update['topic']} → "
                                    f"{conversation_update['mastery']:.2f}"
                                    + (
                                        " · difficulty signal detected"
                                        if conversation_update[
                                            "struggle"
                                        ]
                                        else ""
                                    )
                                )

                        except Exception:

                            # The answer is already shown;
                            # a learner-model hiccup must not
                            # break tutoring.
                            pass

                        # ---------------------------
                        # SOURCES
                        # ---------------------------

                        eyebrow_label("Retrieved sources")

                        st.caption(
                            " · ".join(
                                source["citation"]
                                for source in retrieved_sources
                            )
                        )

                        with st.expander(
                            f"📚 Retrieved passages ({len(retrieved_sources)})"
                        ):

                            for source in retrieved_sources:

                                st.markdown(
                                    f"**{source['citation']}**"
                                )

                                st.caption(
                                    f"Source type: "
                                    f"{source['source_type']}"
                                    + (
                                        f" · Topic: {source_topic_tag(source)}"
                                        if source_topic_tag(source)
                                        else ""
                                    )
                                    + f" · Similarity: {source['score']:.3f}"
                                    + keyword_match_note(source)
                                )

                                st.write(
                                    source["text"]
                                )

                                st.divider()

                    except Exception as e:

                        st.error(
                            f"Unified tutor failed: {describe_api_error(e)}"
                        )

        # ---------------------------------------
        # KNOWLEDGE STRUCTURE
        # ---------------------------------------

        st.divider()

        with st.expander("🧩 Knowledge Structure"):

            tagged_units = sum(
                1 for item in unified_items
                if item.get("tagged")
            )

            untagged_units = (
                len(unified_items) - tagged_units
            )

            structure_items = [
                item for item in unified_items
                if item.get("tagged")
                or str(item.get("topic", "")).strip()
            ]

            structure_topics = {}

            for item in structure_items:

                structure_topic = (
                    source_topic_tag(item) or "Untitled topic"
                )

                structure_topics.setdefault(
                    structure_topic,
                    []
                ).append(item)

            ks_col1, ks_col2 = st.columns(2)

            with ks_col1:

                st.metric(
                    "Tagged Units",
                    f"{tagged_units} / {len(unified_items)}"
                )

            with ks_col2:

                st.metric(
                    "Topics",
                    len(structure_topics)
                )

            st.caption(
                "Each unit gets a topic, subtopic, key concepts and "
                "prerequisites. Tags are generated in batches of "
                f"{KNOWLEDGE_TAG_BATCH_SIZE} units per Gemini call and "
                "cached in knowledge_tags.json — cached units are never "
                "re-tagged."
            )

            st.toggle(
                "Auto-tag missing units when they are used",
                value=True,
                key="auto_tagging_enabled",
                help=(
                    "When on, the tutor and the assessment tag only "
                    "the few untagged units they actually use (at "
                    "most one batched Gemini call). Turn off to save "
                    "API quota; tagging then happens only via the "
                    "button below."
                )
            )

            if untagged_units:

                if st.button(
                    f"Generate tags for all {untagged_units} "
                    "untagged unit(s)",
                    key="generate_knowledge_tags"
                ):

                    tag_progress = st.progress(
                        0.0,
                        text="Building knowledge structure…"
                    )

                    def update_tag_progress(done, total):
                        tag_progress.progress(
                            done / total if total else 1.0,
                            text=(
                                f"Tagged batch: {done} / "
                                f"{total} units"
                            )
                        )

                    (
                        tagged_count,
                        failed_count,
                        pending_count
                    ) = tag_knowledge_items(
                        unified_items,
                        update_tag_progress
                    )

                    if failed_count:

                        st.session_state.knowledge_tag_message = (
                            f"Tagged {tagged_count} unit(s); "
                            f"{failed_count} could not be tagged "
                            "(the tutor still works without tags)."
                        )

                    else:

                        st.session_state.knowledge_tag_message = (
                            f"Tagged {tagged_count} unit(s)."
                        )

                    st.rerun()

            if st.session_state.get("knowledge_tag_message"):

                st.info(
                    st.session_state.pop(
                        "knowledge_tag_message"
                    )
                )

            if not structure_topics:

                st.info(
                    "Generate knowledge structure to organize your "
                    "uploaded learning materials into topics, concepts "
                    "and prerequisites."
                )

            else:

                selected_structure_topic = st.selectbox(
                    "Browse a topic",
                    sorted(structure_topics),
                    format_func=lambda name: (
                        f"{name} ({len(structure_topics[name])} units)"
                    ),
                    key="knowledge_topic_filter"
                )

                for unit_index, unit in enumerate(
                    structure_topics.get(
                        selected_structure_topic,
                        []
                    )
                ):

                    with st.container(key=f"card_unit_{unit_index}"):

                        st.markdown(
                            f"**{unit['citation']}**"
                        )

                        if unit.get("subtopic"):

                            st.caption(
                                "Subtopic: " + str(unit["subtopic"])
                            )

                        st.write(
                            "Key concepts: "
                            + (
                                ", ".join(unit.get("key_concepts", []))
                                or "—"
                            )
                        )

                        st.write(
                            "Prerequisites: "
                            + (
                                ", ".join(unit.get("prerequisites", []))
                                or "—"
                            )
                        )
