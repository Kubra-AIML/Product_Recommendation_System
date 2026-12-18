"""Page 5: Model Evaluation."""

from __future__ import annotations

import streamlit as st

from data_loader import get_asset_path, load_results_table

results_df = load_results_table()

st.title("Model Evaluation")
st.caption("Final test-set comparison of Experiment 5 NeuMF (BPR) against Popularity and Average Rating baselines.")

with st.container(border=True):
    st.subheader("Final test metrics (20,247 test users)")
    display_df = results_df.copy()
    display_df.index.name = "Metric"
    st.dataframe(
        display_df.style.format("{:.4f}"),
        alt="Test evaluation metrics table comparing Popularity, Average Rating, and NeuMF Experiment 5 at K=5 and K=10",
        width="stretch",
    )

st.divider()

comp_path = get_asset_path("comparison.png")
if comp_path.exists():
    with st.container(border=True):
        st.subheader("Model comparison at K=5 and K=10")
        st.image(
            str(comp_path),
            alt="Grouped bar charts comparing Popularity, Average Rating, and NeuMF Experiment 5 on Precision, Recall, and NDCG at K=5 and K=10",
            width="stretch",
        )
else:
    st.warning("Comparison chart outputs/comparison.png not found.")

st.divider()

left_col, right_col = st.columns(2)

with left_col:
    with st.container(border=True):
        st.subheader("Performance interpretation")
        st.markdown(
            """
- **NeuMF (Experiment 5) vs Average Rating:** NeuMF substantially outperforms the Average Rating baseline across all six evaluation metrics (for example, NDCG@10 of `0.0193` vs `0.0007` and Recall@10 of `0.0279` vs `0.0009`).
- **NeuMF (Experiment 5) vs Popularity:** NeuMF improves upon the Popularity baseline on five of six metrics:
  - **Precision@5:** `0.0091` vs `0.0087`
  - **Recall@5:** `0.0174` vs `0.0165`
  - **Precision@10:** `0.0073` vs `0.0064` (+13.7%)
  - **Recall@10:** `0.0279` vs `0.0241` (+15.5%)
  - **NDCG@10:** `0.0193` vs `0.0183` (+5.3%)
- **Metric where a baseline is slightly higher:** On **NDCG@5**, the Popularity baseline (`0.0153`) is slightly higher than NeuMF (`0.0152`).
            """
        )

with right_col:
    with st.container(border=True):
        st.subheader("Evaluation methodology")
        st.markdown(
            """
- **Relevance threshold:** Ratings of **4 or 5** are treated as relevant (`label = 1`); ratings of 1, 2, or 3 are non-relevant (`label = 0`).
- **Test dataset protocol:** Evaluated on the chronological test split (`68,777` interactions across `20,247` users), ranking the full `11,589`-product catalogue while masking all products previously seen in `train + validation` (`278,616` interactions).
- **Precision@K:** Fraction of the Top-K recommended products that are relevant in the test set.
- **Recall@K:** Fraction of a user's relevant test products captured in the Top-K list.
- **NDCG@K:** Normalized Discounted Cumulative Gain, weighting relevant hits higher when they appear near the top of the Top-K ranking.
            """
        )
