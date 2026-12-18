"""Cached data and asset loaders for the Streamlit demo application."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@st.cache_resource
def load_artifacts() -> dict[str, Any]:
    """Load precomputed 10-core artifacts (IDs, history, popularity, stats)."""
    with open(ARTIFACTS_DIR / "artifacts.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_mappings() -> dict[str, Any]:
    """Load original Amazon user ID and ASIN mappings."""
    with open(ARTIFACTS_DIR / "mappings.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_product_metadata() -> dict[str, dict[str, Any]]:
    """Load 10-core product metadata (title, brand, price, imUrl) keyed by ASIN."""
    meta_path = ARTIFACTS_DIR / "product_metadata.pkl"
    if not meta_path.exists():
        return {}
    with open(meta_path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_results_table() -> pd.DataFrame:
    """Load actual test evaluation metrics from outputs/results.csv."""
    return pd.read_csv(OUTPUTS_DIR / "results.csv", index_col=0)


def get_asset_path(filename: str) -> Path:
    """Return path to a visualization asset in outputs/."""
    return OUTPUTS_DIR / filename
