"""LearnLens AI: Streamlit entry point.

Run with `streamlit run app.py`. All logic lives in the learnlens package;
this file only builds the page and wires the tabs together.
"""

import logging
import os

import streamlit as st

from learnlens.config import API_KEY
from learnlens.learner_state import ensure_core_state, load_learner_state, resolve_learner_id
from learnlens.ui import sidebar
from learnlens.ui.tabs import assessment as assessment_tab
from learnlens.ui.tabs import dashboard as dashboard_tab
from learnlens.ui.tabs import evaluation as evaluation_tab
from learnlens.ui.tabs import image as image_tab
from learnlens.ui.tabs import learner_profile as learner_profile_tab
from learnlens.ui.tabs import pdf as pdf_tab
from learnlens.ui.tabs import slides as slides_tab
from learnlens.ui.tabs import tutor as tutor_tab
from learnlens.ui.tabs import video as video_tab
from learnlens.ui.theme import GLOBAL_CSS

# Model calls, retries and failures are logged by learnlens.llm.
_learnlens_logger = logging.getLogger("learnlens")
if not _learnlens_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    _learnlens_logger.addHandler(_handler)
    _learnlens_logger.setLevel(os.getenv("LEARNLENS_LOG_LEVEL", "INFO").upper())

# ---------------------------------------------------
# STREAMLIT
# ---------------------------------------------------

st.set_page_config(
    page_title="LearnLens AI",
    page_icon="🎓",
    layout="wide"
)

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ---------------------------------------------------
# HERO
# ---------------------------------------------------

st.markdown(
    """
<div class="ll-hero">
  <div class="ll-powered">Powered by Gemini</div>
  <div class="ll-hero-title">🎓 LearnLens AI</div>
  <div class="ll-hero-tagline">Your AI-powered personalized learning companion</div>
  <div class="ll-hero-copy">
    Turn PDFs, lecture slides, videos and images into a source-grounded,
    adaptive learning experience.
  </div>
  <span class="ll-chip">Multimodal Learning</span>
  <span class="ll-chip ll-chip-cyan">Source-Grounded AI</span>
  <span class="ll-chip">Adaptive Personalization</span>
</div>
""",
    unsafe_allow_html=True
)

with st.expander("🚀 3-Minute Demo Flow", expanded=False):

    st.markdown(
        """
1. **🧭 Learner Profile** — set level, goal and explanation style.
2. **📄 PDF · 📽️ Slides · 🎞️ Video** — upload learning materials
   (they join one shared knowledge base).
3. **🧭 Learner Profile → Diagnostic** — 3 questions
   (Easy → Medium → Hard) estimate your starting level.
4. **🎓 Unified Tutor** — ask an in-material question (cited answer),
   then an off-material one (LearnLens declines instead of guessing).
5. **🧠 Adaptive Assessment** — answer questions; difficulty adapts.
6. **📊 Mastery Dashboard** — mastery, weak topics, likely misconceptions.
7. **🧪 Evaluation** — RAGAS metrics, Quick Benchmark, synthetic
   personalization benchmark.
"""
    )


# ---------------------------------------------------
# GEMINI
# ---------------------------------------------------

if not API_KEY:
    st.error(
        "Gemini API key could not be found. Copy `.env.example` "
        "to `.env`, set `GEMINI_API_KEY`, and restart the app."
    )
    st.stop()


if "persistent_state_loaded" not in st.session_state:

    resolve_learner_id()
    load_learner_state()

    st.session_state.persistent_state_loaded = True


ensure_core_state()


# ---------------------------------------------------
# TABS
# ---------------------------------------------------

# Tabs are displayed in demo order; each "with tabN:" block
# below keeps its original variable name.
tab8, tab1, tab6, tab5, tab2, tab7, tab3, tab4, tab9 = st.tabs([
    "🧭 Learner Profile",
    "📄 PDF RAG",
    "📽️ Slide Understanding",
    "🎞️ Video Understanding",
    "🖼️ Image Understanding",
    "🎓 Unified Tutor",
    "🧠 Adaptive Assessment",
    "📊 Mastery Dashboard",
    "🧪 Evaluation"
])

with tab1:
    pdf_tab.render()

with tab2:
    image_tab.render()

with tab3:
    assessment_tab.render()

with tab4:
    dashboard_tab.render()

with tab5:
    video_tab.render()

with tab6:
    slides_tab.render()

with tab7:
    tutor_tab.render()

with tab8:
    learner_profile_tab.render()

with tab9:
    evaluation_tab.render()

with st.sidebar:
    sidebar.render()
