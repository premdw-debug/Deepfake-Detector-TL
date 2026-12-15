"""DEEPGUARD AI - Streamlit entry point.  Run:  streamlit run app.py"""
import config.settings  # noqa: F401  (must be imported before torch anywhere)
import streamlit as st

from ui import views
from ui.theme import inject_css

st.set_page_config(page_title="DEEPGUARD AI", page_icon=":material/shield:", layout="wide")
inject_css()

pages: dict = {}
spec = [
    ("home", "Home Dashboard", ":material/home:", views.render_home, True),
    ("image", "Image Analysis", ":material/image:", views.render_image, False),
    ("video", "Video Analysis", ":material/movie:", views.render_video, False),
    ("performance", "Model Performance", ":material/monitoring:", views.render_performance, False),
    ("about", "About Project", ":material/info:", views.render_about, False),
]
for key, title, icon, fn, default in spec:
    def _page(fn=fn):
        fn(pages)
    _page.__name__ = f"page_{key}"
    pages[key] = st.Page(_page, title=title, icon=icon, url_path=key, default=default)

st.sidebar.markdown("### DEEPGUARD AI")
st.sidebar.caption("AI-Powered Image & Video Authenticity Analyzer")
st.navigation(list(pages.values())).run()
