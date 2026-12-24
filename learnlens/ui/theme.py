"""Global CSS for the Streamlit UI (presentation only)."""


# ---------------------------------------------------
# UI DESIGN SYSTEM (presentation only)
# All styling lives here. HTML is used only for static,
# hard-coded text; user or model content is always rendered
# with native Streamlit elements (never injected into HTML).
# ---------------------------------------------------

GLOBAL_CSS = """
<style>
:root {
    --ll-navy: #0B1B3F;
    --ll-indigo: #4F46E5;
    --ll-violet: #7C3AED;
    --ll-cyan: #06B6D4;
    --ll-muted: #64748B;
    --ll-line: rgba(79, 70, 229, 0.14);
    --ll-tint: rgba(79, 70, 229, 0.045);
}

/* Layout */
[data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 1.6rem;
    padding-bottom: 4rem;
}

/* Typography */
h1, h2, h3, h4 { letter-spacing: -0.01em; }
[data-testid="stHeading"] h3 {
    font-size: 1.2rem;
    font-weight: 700;
    padding-top: 0.6rem;
}
[data-testid="stCaptionContainer"] { color: var(--ll-muted); }

/* Hero */
.ll-hero {
    position: relative;
    overflow: hidden;
    border-radius: 18px;
    padding: 28px 32px 22px 32px;
    margin-bottom: 0.9rem;
    background: linear-gradient(135deg, #0B1B3F 0%, #1E1B4B 58%, #312E81 100%);
    color: #F8FAFC;
}
.ll-hero-title {
    font-size: clamp(1.7rem, 3vw, 2.35rem);
    font-weight: 800;
    line-height: 1.15;
    color: #FFFFFF;
}
.ll-hero-tagline {
    margin-top: 0.35rem;
    font-size: 1.05rem;
    font-weight: 600;
    color: #C7D2FE;
}
.ll-hero-copy {
    margin: 0.55rem 0 0.9rem 0;
    max-width: 720px;
    color: #CBD5E1;
    font-size: 0.97rem;
}
.ll-chip {
    display: inline-block;
    margin: 0 6px 6px 0;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #E0E7FF;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
}
.ll-chip-cyan {
    color: #CFFAFE;
    border-color: rgba(103, 232, 249, 0.45);
}
.ll-powered {
    position: absolute;
    top: 16px;
    right: 22px;
    font-size: 0.75rem;
    color: #A5B4FC;
}
@media (max-width: 700px) {
    .ll-hero { padding: 22px 20px 16px 20px; }
    .ll-powered { position: static; display: block; margin-bottom: 8px; }
}

/* Section headers */
.ll-section { margin: 0.2rem 0 0.8rem 0; }
.ll-section-title { font-size: 1.45rem; font-weight: 750; line-height: 1.25; }
.ll-section-sub { margin-top: 3px; font-size: 0.95rem; color: var(--ll-muted); }
.ll-eyebrow {
    margin: 0.2rem 0 0.25rem 0;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ll-indigo);
}

/* Tabs as compact navigation */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 4px;
    padding: 4px;
    border-radius: 12px;
    background: var(--ll-tint);
    border: 1px solid var(--ll-line);
    overflow-x: auto;
    flex-wrap: nowrap;
    scrollbar-width: thin;
}
[data-testid="stTabs"] button[role="tab"] {
    height: auto;
    padding: 6px 12px;
    border-radius: 9px;
    white-space: nowrap;
}
[data-testid="stTabs"] button[role="tab"] p {
    font-size: 0.88rem;
    font-weight: 600;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: #FFFFFF;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.14);
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
    color: var(--ll-indigo);
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1.1rem; }

/* Metric cards */
[data-testid="stMetric"] {
    padding: 12px 14px;
    border-radius: 12px;
    background: var(--ll-tint);
    border: 1px solid var(--ll-line);
}
[data-testid="stMetricLabel"] p {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--ll-muted);
    white-space: normal;
}
[data-testid="stMetricValue"] {
    font-size: 1.35rem;
    font-weight: 750;
}
[data-testid="stMetricValue"] > div {
    white-space: normal;
    overflow-wrap: anywhere;
    line-height: 1.25;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: box-shadow 0.15s ease;
}
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    border: none;
    color: #FFFFFF;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
}
.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.32);
}

/* Expanders, uploaders, alerts */
[data-testid="stExpander"] details {
    border-radius: 12px;
    border: 1px solid var(--ll-line);
}
[data-testid="stExpander"] summary p { font-weight: 600; }
[data-testid="stFileUploaderDropzone"] {
    border-radius: 12px;
    border: 1.5px dashed rgba(79, 70, 229, 0.38);
    background: var(--ll-tint);
}
[data-testid="stAlertContainer"] { border-radius: 12px; }

/* Cards: any container whose key starts with "card_" */
[class*="st-key-card_"] {
    padding: 1rem 1.1rem;
    border-radius: 16px;
    background: var(--ll-tint);
    border: 1px solid var(--ll-line);
}
.st-key-card_tutor_answer {
    border-left: 4px solid var(--ll-indigo);
}
.st-key-card_tutor_refusal {
    border-left: 4px solid var(--ll-cyan);
    background: rgba(6, 182, 212, 0.07);
    border-color: rgba(6, 182, 212, 0.30);
}
[class*="st-key-card_question"] [role="radiogroup"] { gap: 6px; }
[class*="st-key-card_question"] [role="radiogroup"] label {
    width: 100%;
    padding: 8px 10px;
    border-radius: 10px;
    border: 1px solid var(--ll-line);
}
[class*="st-key-card_misconception"] {
    border-left: 4px solid #F59E0B;
}
.st-key-card_synthetic {
    border: 1px dashed rgba(124, 58, 237, 0.45);
    background: rgba(124, 58, 237, 0.05);
}

/* Sidebar */
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(15, 23, 42, 0.06);
}
[data-testid="stSidebar"] [data-testid="stMetric"] { padding: 8px 10px; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size: 1.1rem; }

/* Clickable citations: chips that jump to the source cards */
[class*="st-key-card_"] a[href^="#ll-"] {
    text-decoration: none;
    padding: 1px 6px;
    border-radius: 6px;
    background: rgba(79, 70, 229, 0.09);
    color: #4338CA;
    white-space: nowrap;
}
[class*="st-key-card_"] a[href^="#ll-"]:hover {
    background: rgba(79, 70, 229, 0.18);
}
/* Keep a jumped-to card clear of the fixed top bar */
span[id^="ll-"][id*="-source-"] {
    display: block;
    scroll-margin-top: 80px;
}
</style>
"""
