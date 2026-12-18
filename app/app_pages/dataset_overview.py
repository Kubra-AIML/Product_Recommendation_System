"""Page 4: Dataset Overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data_loader import get_asset_path, load_artifacts

artifacts = load_artifacts()
stats = artifacts["dataset_stats"]

st.title("Dataset Overview")
st.caption("Amazon Electronics Reviews — Preprocessing, 10-core filtering, and exploratory data analysis.")

st.subheader("Dataset statistics")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Before filtering (interactions)", f"{stats['total_before_filtering']:,}")
    st.metric("Users (before filtering)", f"{stats['users_before_filtering']:,}")
with c2:
    st.metric("After 10-core filtering", f"{stats['total_after_filtering']:,}")
    st.metric("Users (10-core)", f"{stats['n_users_10core']:,}")
with c3:
    st.metric("Products (before filtering)", f"{stats['products_before_filtering']:,}")
    st.metric("Products (10-core)", f"{stats['n_items_10core']:,}")
with c4:
    st.metric("Training interactions", f"{stats['train_interactions']:,}")
    st.metric("Val / Test interactions", f"{stats['val_interactions']:,} / {stats['test_interactions']:,}")

st.divider()

col_left, col_right = st.columns([1.3, 1.0])

with col_left:
    with st.container(border=True):
        st.subheader("Rating distribution (1-star to 5-star)")
        rc_before = stats["rating_counts_before"]
        rc_10core = stats["rating_counts_10core"]
        rating_df = pd.DataFrame(
            [
                {
                    "Rating": f"{star} Star",
                    "Full Dataset": rc_before[star],
                    "10-Core Dataset": rc_10core[star],
                }
                for star in (1, 2, 3, 4, 5)
            ]
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "dataset": {"source": rating_df.to_dict(orient="records")},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "Ratings"},
                "series": [
                    {"type": "bar", "name": "Full Dataset", "label": {"show": True, "position": "top"}},
                    {"type": "bar", "name": "10-Core Dataset"},
                ],
            },
            alt="Bar chart showing distribution of 1-star through 5-star ratings in the full and 10-core datasets",
        )

with col_right:
    with st.container(border=True):
        st.subheader("Dataset characteristics")
        st.metric("Dataset sparsity", f"{stats['sparsity_pct']:.4f}%")
        st.metric("Top 20% popularity share", f"{stats['popularity_share_pct']:.2f}%")
        st.write(
            f"The top 20% most-reviewed products (**{stats['top_20_products_count']:,}** out of "
            f"**{stats['products_before_filtering']:,}** items) account for "
            f"**{stats['top_20_interactions']:,}** of **{stats['total_before_filtering']:,}** interactions."
        )
        st.caption(
            "All statistics above are computed directly from the preprocessed dataset and 10-core splits in the notebook."
        )

st.divider()

eda_path = get_asset_path("eda.png")
if eda_path.exists():
    with st.container(border=True):
        st.subheader("Exploratory data analysis visualizations")
        st.image(
            str(eda_path),
            alt="Six-panel exploratory data analysis showing rating distribution, top 10 most-reviewed products, interactions per user, interactions per product, interactions per year, and interactions by month",
            width="stretch",
        )
else:
    st.warning("EDA visualization outputs/eda.png not found.")
