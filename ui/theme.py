"""Custom CSS on top of Streamlit's dark theme (colours themselves live in .streamlit/config.toml)."""
import streamlit as st

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.dg-hero {background: linear-gradient(135deg, #141c3a 0%, #0f2e3d 100%); border: 1px solid #243055;
          border-radius: 16px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;}
.dg-hero h1 {margin: 0; font-size: 2rem; letter-spacing: .5px;
             background: linear-gradient(90deg, #2dd4bf, #60a5fa); -webkit-background-clip: text;
             -webkit-text-fill-color: transparent;}
.dg-hero p {margin: .3rem 0 0 0; color: #9fb0d0;}
.dg-card {background: #131a2e; border: 1px solid #243055; border-radius: 12px; padding: 1rem 1.2rem; height: 100%;}
.dg-card h4 {margin: 0 0 .4rem 0; color: #e6e9f2;}
.dg-card p, .dg-card li {color: #9fb0d0; font-size: .92rem;}
.dg-badge {display: inline-block; padding: .15rem .7rem; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.dg-real {background: #0f3d2e; color: #5eead4; border: 1px solid #14b8a6;}
.dg-fake {background: #4a1626; color: #fda4af; border: 1px solid #f43f5e;}
.dg-unsure {background: #44360f; color: #fde68a; border: 1px solid #f59e0b;}
.dg-note {border-left: 3px solid #60a5fa; padding: .4rem .9rem; color: #9fb0d0; background: #101830;
          border-radius: 0 8px 8px 0; font-size: .88rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="dg-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(title: str, body_html: str) -> None:
    st.markdown(f'<div class="dg-card"><h4>{title}</h4>{body_html}</div>', unsafe_allow_html=True)


def badge(verdict: str) -> str:
    cls = {"Real-looking": "dg-real", "AI-manipulated": "dg-fake"}.get(verdict, "dg-unsure")
    return f'<span class="dg-badge {cls}">{verdict}</span>'
