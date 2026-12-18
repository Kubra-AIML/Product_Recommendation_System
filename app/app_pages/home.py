"""Page 1: Home / Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data_loader import load_results_table

results_df = load_results_table()

st.title("Product Recommendation System")
st.caption("Personalized Product Recommendations Using Neural Collaborative Filtering")

left_col, right_col = st.columns([1.0, 1.2])

with left_col:
    with st.container(border=True):
        st.subheader("Recommendation system summary")
        summary_df = pd.DataFrame(
            [
                {"Component": "Recommendation technique", "Details": "Neural Collaborative Filtering (NeuMF)"},
                {"Component": "Final experiment", "Details": "Experiment 5 (NeuMF + BPR Loss)"},
                {"Component": "Recommendation type", "Details": "Personalized Top-K Recommendation"},
                {"Component": "Dataset", "Details": "Amazon Electronics Reviews"},
            ]
        )
        st.table(summary_df)

with right_col:
    with st.container(border=True):
        st.subheader("Performance highlights (Test set)")
        neumf_col = "NeuMF (Experiment 5)"
        p10 = float(results_df.loc["precision@10", neumf_col])
        r10 = float(results_df.loc["recall@10", neumf_col])
        n10 = float(results_df.loc["ndcg@10", neumf_col])

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Precision@10", f"{p10:.4f}")
        with m2:
            st.metric("Recall@10", f"{r10:.4f}")
        with m3:
            st.metric("NDCG@10", f"{n10:.4f}")

        st.caption(
            "Evaluated across all 20,247 test users on the full 11,589-product catalogue "
            "(excluding previously rated items)."
        )

st.divider()

with st.container(border=True):
    st.subheader("Test performance at K=10 across models")
    chart_df = pd.DataFrame(
        {
            "Method": ["Popularity", "Average Rating", "NeuMF (Experiment 5)"],
            "Precision@10": [
                round(float(results_df.loc["precision@10", m]), 4)
                for m in ("Popularity", "Average Rating", "NeuMF (Experiment 5)")
            ],
            "Recall@10": [
                round(float(results_df.loc["recall@10", m]), 4)
                for m in ("Popularity", "Average Rating", "NeuMF (Experiment 5)")
            ],
            "NDCG@10": [
                round(float(results_df.loc["ndcg@10", m]), 4)
                for m in ("Popularity", "Average Rating", "NeuMF (Experiment 5)")
            ],
        }
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "dataset": {"source": chart_df.to_dict(orient="records")},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "Score"},
            "series": [
                {"type": "bar", "name": "Precision@10"},
                {"type": "bar", "name": "Recall@10"},
                {"type": "bar", "name": "NDCG@10"},
            ],
        },
        alt="Bar chart comparing Test Precision@10, Recall@10, and NDCG@10 across Popularity, Average Rating, and NeuMF Experiment 5",
    )
