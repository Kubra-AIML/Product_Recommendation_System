"""Streamlit web application for the NeuMF (Experiment 5) product recommendation system."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommend import ProductRecommender

st.set_page_config(
    page_title="Product recommendation system (NeuMF)",
    page_icon=":material/shopping_bag:",
    layout="wide",
)


@st.cache_resource
def get_recommender() -> ProductRecommender:
    """Load and cache the Experiment 5 NeuMF recommender and artifacts."""
    return ProductRecommender(
        model_path=PROJECT_ROOT / "artifacts" / "neumf.pt",
        artifacts_path=PROJECT_ROOT / "artifacts" / "artifacts.pkl",
    )


@st.cache_data
def load_results_csv() -> pd.DataFrame:
    """Load precomputed evaluation results."""
    return pd.read_csv(PROJECT_ROOT / "outputs" / "results.csv")


recommender = get_recommender()
meta = recommender.metadata

st.title("Product recommendation system")
st.caption(
    f"Model: {meta['experiment_name']} | "
    f"Best epoch: {meta.get('best_epoch', 'N/A')} | "
    f"Validation NDCG@10: {meta['val_ndcg10']:.4f} | "
    f"Catalogue: {recommender.n_users:,} users, {recommender.n_items:,} products"
)

view = st.segmented_control(
    "Navigation",
    options=["Recommendations", "Model evaluation", "Dataset & training"],
    default="Recommendations",
    label_visibility="collapsed",
)

if view == "Recommendations":
    with st.sidebar:
        st.header("Recommendation settings")
        lookup_mode = st.segmented_control(
            "Lookup mode",
            options=["User index", "Original user ID"],
            default="User index",
        )
        if lookup_mode == "User index":
            user_input: int | str = int(
                st.number_input(
                    "User index",
                    min_value=0,
                    max_value=recommender.n_users - 1,
                    value=0,
                    step=1,
                )
            )
        else:
            user_input = st.text_input(
                "Original user ID",
                value=str(recommender.user_ids[0]),
            ).strip()

        top_k = st.slider("Number of recommendations (Top-K)", min_value=5, max_value=30, value=10)
        exclude_seen = st.toggle("Exclude previously rated products", value=True)

    try:
        user_idx = recommender.resolve_user_index(user_input)
        orig_user_id = str(recommender.user_ids[user_idx])
        recs = recommender.recommend(user_idx, top_k=top_k, exclude_seen=exclude_seen)
        history = recommender.get_user_history(user_idx, limit=20)
    except ValueError as exc:
        st.error(str(exc), title="Invalid user identifier")
        st.stop()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("User index", f"{user_idx}", help=f"Original ID: {orig_user_id}")
    with col2:
        st.metric("Original user ID", orig_user_id)
    with col3:
        st.metric("Training interactions", f"{len(recommender.user_seen_items.get(user_idx, []))}")

    left_col, right_col = st.columns([1.3, 1.0])
    with left_col:
        with st.container(border=True):
            st.subheader(f"Top-{top_k} recommended products")
            rec_df = pd.DataFrame(recs)[
                ["rank", "product_id", "score", "avg_rating", "rating_count", "popularity"]
            ].rename(
                columns={
                    "rank": "Rank",
                    "product_id": "Product ID",
                    "score": "NeuMF Score",
                    "avg_rating": "Avg Rating",
                    "rating_count": "Ratings",
                    "popularity": "Positive Count",
                }
            )
            st.dataframe(
                rec_df,
                alt="Top-K personalized product recommendations ranked by Experiment 5 NeuMF BPR score",
                width="stretch",
                hide_index=True,
                column_config={
                    "NeuMF Score": st.column_config.NumberColumn(format="%.4f"),
                    "Avg Rating": st.column_config.NumberColumn(format="%.2f"),
                },
            )

    with right_col:
        with st.container(border=True):
            st.subheader("Recent user history (training set)")
            if history:
                hist_df = pd.DataFrame(history)[["product_id", "rating", "item_idx"]].rename(
                    columns={
                        "product_id": "Product ID",
                        "rating": "Rating",
                        "item_idx": "Item Index",
                    }
                )
                st.dataframe(
                    hist_df,
                    alt="Recent products rated by the selected user in the training split",
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No training interactions recorded for this user.")

elif view == "Model evaluation":
    with st.container(border=True):
        st.subheader("Validation & test metrics")
        results_path = PROJECT_ROOT / "outputs" / "results.csv"
        if results_path.exists():
            results_df = load_results_csv()
            st.dataframe(
                results_df,
                alt="Precision, Recall, and NDCG at K=5 and K=10 for baselines and Experiment 5 NeuMF BPR",
                width="stretch",
                hide_index=True,
            )
        else:
            st.warning("Evaluation results file outputs/results.csv not found.")

    comp_path = PROJECT_ROOT / "outputs" / "comparison.png"
    if comp_path.exists():
        with st.container(border=True):
            st.subheader("Experiment comparison (Validation NDCG@10)")
            st.image(
                str(comp_path),
                alt="Horizontal bar chart comparing Validation NDCG@10 across baselines and NeuMF experiments, with Experiment 5 BPR 2:1 achieving the highest score",
                width="stretch",
            )

elif view == "Dataset & training":
    col_a, col_b = st.columns(2)
    eda_path = PROJECT_ROOT / "outputs" / "eda.png"
    loss_path = PROJECT_ROOT / "outputs" / "loss.png"

    with col_a:
        with st.container(border=True):
            st.subheader("10-Core dataset EDA")
            if eda_path.exists():
                st.image(
                    str(eda_path),
                    alt="Four-panel exploratory analysis of the 10-core dataset showing rating counts, user and item interaction histograms, and train/validation/test split sizes",
                    width="stretch",
                )
    with col_b:
        with st.container(border=True):
            st.subheader("Experiment 5 training & validation curves")
            if loss_path.exists():
                st.image(
                    str(loss_path),
                    alt="Experiment 5 training and validation BPR loss curves alongside validation NDCG@10 peaking at epoch 13",
                    width="stretch",
                )
