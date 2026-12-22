"""Streamlit entrypoint: sidebar data management + dispatch to workflow views.

Run with:  streamlit run app.py
Each workflow phase lives in its own module under ``views/``.
"""
import logging
import os
import shutil
import sys

import streamlit as st

from views import part1_qa, part2_eda, part3_ml, part4_nlp, part5_timeseries
from views.context import build_context

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("eda_ml")

DATA_DIR = "data"
CACHE_DIR = os.path.join(DATA_DIR, "cache")
SUPPORTED_EXT = (".csv", ".xlsx", ".parquet")

WORKFLOWS = {
    "PART I: Data QA & Profiling": part1_qa.render,
    "PART II: Exploratory Data Analysis (EDA)": part2_eda.render,
    "PART III: Machine Learning Suite": part3_ml.render,
    "PART IV: Natural Language Processing (NLP)": part4_nlp.render,
    "PART V: Time Series & Forecasting": part5_timeseries.render,
}

# -----------------------------------------------------------------------------
# App Configuration
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Enterprise Data Profiling & EDA Suite", layout="wide")
st.title("⚡ Enterprise Data Profiling & Exploratory Analysis Suite")

if sys.version_info[:2] != (3, 11):
    st.sidebar.warning(
        f"Python {sys.version_info.major}.{sys.version_info.minor} detected. "
        "requirements.txt is pinned for Python 3.11 — see README (environment.yml)."
    )

files = (
    sorted(f for f in os.listdir(DATA_DIR) if f.endswith(SUPPORTED_EXT))
    if os.path.exists(DATA_DIR) else []
)

# -----------------------------------------------------------------------------
# Sidebar: Data Management & Cache Control
# -----------------------------------------------------------------------------
st.sidebar.header("📁 Data Management")
selected_file = (
    st.sidebar.selectbox("Select Dataset from /data", files, key="select_dataset_sidebar")
    if files else None
)
uploaded_file = st.sidebar.file_uploader(
    "Or Upload New Dataset", type=["csv", "xlsx", "parquet"], key="uploader_sidebar"
)

st.sidebar.divider()

if st.sidebar.button("🧹 Clear Parquet Cache", key="btn_clear_cache"):
    if os.path.exists(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)
    st.cache_data.clear()
    st.sidebar.success("✅ Cache slettet!")
    st.rerun()

active_file_path = None
if uploaded_file:
    os.makedirs(DATA_DIR, exist_ok=True)
    active_file_path = os.path.join(DATA_DIR, os.path.basename(uploaded_file.name))
    # Only (re)write when the upload differs, so reruns don't bust the cache
    if not os.path.exists(active_file_path) or os.path.getsize(active_file_path) != uploaded_file.size:
        with open(active_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
elif selected_file:
    active_file_path = os.path.join(DATA_DIR, selected_file)

# -----------------------------------------------------------------------------
# Main Application Execution
# -----------------------------------------------------------------------------
if not active_file_path:
    st.info("Please select or upload a dataset in the sidebar to begin analysis.")
    st.stop()

try:
    ctx = build_context(active_file_path, selected_file=selected_file, uploaded_file=uploaded_file)
except Exception as e:  # surface load errors instead of a stack trace
    logger.exception("Failed to load %s", active_file_path)
    st.error(f"Kunne ikke laste datasettet '{active_file_path}': {e}")
    st.stop()

st.sidebar.success(f"Loaded {len(ctx.df_clean)} clean rows ({ctx.dup_count} duplicates removed)")

main_section = st.radio(
    "📌 Select Workflow Phase",
    list(WORKFLOWS),
    horizontal=True,
    key="main_workflow_phase",
)
st.divider()

WORKFLOWS[main_section](ctx)
