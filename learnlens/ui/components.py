"""Small presentational helpers for the Streamlit UI."""

import html
import streamlit as st


def html_text(text):
    """Escapes text for the few static HTML snippets."""

    return html.escape(str(text), quote=True)


def section_header(title, subtitle=None, eyebrow=None):
    """Consistent page/section heading (static text only)."""

    parts = ['<div class="ll-section">']

    if eyebrow:
        parts.append(
            f'<div class="ll-eyebrow">{html_text(eyebrow)}</div>'
        )

    parts.append(
        f'<div class="ll-section-title">{html_text(title)}</div>'
    )

    if subtitle:
        parts.append(
            f'<div class="ll-section-sub">{html_text(subtitle)}</div>'
        )

    parts.append("</div>")

    st.markdown("".join(parts), unsafe_allow_html=True)


def eyebrow_label(text):
    """Small uppercase label such as ANSWER / SOURCES USED."""

    st.markdown(
        f'<div class="ll-eyebrow">{html_text(text)}</div>',
        unsafe_allow_html=True
    )


DIFFICULTY_BADGES = {
    "Easy": ("blue", ":material/signal_cellular_alt_1_bar:"),
    "Medium": ("violet", ":material/signal_cellular_alt_2_bar:"),
    "Hard": ("orange", ":material/signal_cellular_alt:")
}


def difficulty_badge(difficulty):

    color, icon = DIFFICULTY_BADGES.get(
        difficulty,
        ("gray", None)
    )

    st.badge(str(difficulty), icon=icon, color=color)


def status_badges(labels):
    """Row of green ✓ badges (e.g. indexing status)."""

    with st.container(horizontal=True, gap="small"):

        for label in labels:
            st.badge(
                str(label),
                icon=":material/check_circle:",
                color="green"
            )
