"""
CHIPMUNK - Project 3 (Streamlit version of app.R)
Run from the project folder:  streamlit run streamlit_app/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so views/ can import common and core
from common import inject_css  # noqa: E402

st.set_page_config(page_title="Chipmunk", page_icon="🐿️", layout="wide")
inject_css()

VIEWS = Path(__file__).resolve().parent / "views"
pages = [
    st.Page(VIEWS / "pca.py", title="PCA", url_path="pca", default=True),
    st.Page(VIEWS / "data1.py", title="Data 1", url_path="d1"),
    st.Page(VIEWS / "data2.py", title="Data 2", url_path="d2"),
    st.Page(VIEWS / "ai.py", title="AI", url_path="ai"),
]
nav = st.navigation(pages, position="top")
nav.run()
