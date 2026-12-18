"""Main entrypoint for the Product Recommendation System Streamlit demo app."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

st.set_page_config(
    page_title="Product Recommendation System | NeuMF",
    page_icon=":material/shopping_bag:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Define the exact 5 sidebar pages in the requested order
home_page = st.Page(
    "app_pages/home.py",
    title="Home / Dashboard",
    icon=":material/dashboard:",
    default=True,
)
recommend_page = st.Page(
    "app_pages/product_recommendation.py",
    title="Product Recommendation",
    icon=":material/search:",
)
results_page = st.Page(
    "app_pages/recommendation_results.py",
    title="Recommendation Results",
    icon=":material/recommend:",
)
dataset_page = st.Page(
    "app_pages/dataset_overview.py",
    title="Dataset Overview",
    icon=":material/analytics:",
)
evaluation_page = st.Page(
    "app_pages/model_evaluation.py",
    title="Model Evaluation",
    icon=":material/bar_chart:",
)

st.session_state["pages"] = {
    "home": home_page,
    "recommend": recommend_page,
    "results": results_page,
    "dataset": dataset_page,
    "evaluation": evaluation_page,
}

with st.sidebar:
    st.markdown("### :material/shopping_bag: Product Recommender")
    st.caption("NeuMF (Experiment 5) · 10-Core Electronics")

nav = st.navigation(
    [home_page, recommend_page, results_page, dataset_page, evaluation_page],
    position="sidebar",
)
nav.run()
