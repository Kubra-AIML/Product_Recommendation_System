"""Page 3: Recommendation Results."""

from __future__ import annotations

import pandas as pd
import streamlit as st

result = st.session_state.get("recommendation_result")

st.title("Recommendation Results")

if not result or not result.get("recommendations"):
    st.info(
        "No recommendations have been generated yet. "
        "Go to **Product Recommendation** in the sidebar, enter a customer ID, and click **Generate Recommendations**.",
        icon=":material/info:",
    )
    if "pages" in st.session_state and "recommend" in st.session_state["pages"]:
        st.page_link(
            st.session_state["pages"]["recommend"],
            label="Go to Product Recommendation",
            icon=":material/search:",
        )
    st.stop()

# Summary header metrics
m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Selected customer ID", result["customer_id"])
with m2:
    st.metric("Recommendation method", result["method"])
with m3:
    st.metric("Recommendations generated", str(result["top_k"]))

if result["is_existing_customer"]:
    st.caption(
        f"Personalized NeuMF scores from Experiment 5. "
        f"{result['seen_count']} previously rated products were excluded from the candidate catalogue."
    )
else:
    st.caption(
        "Customer ID was not found in the 10-core dataset; displaying top products ranked by training popularity."
    )

st.divider()

# Responsive 2-column product card grid
recs = result["recommendations"]
score_label = "Recommendation score (NeuMF logit)" if result["is_existing_customer"] else "Recommendation score (Popularity count)"

for row_start in range(0, len(recs), 2):
    cols = st.columns(2)
    for offset, col in enumerate(cols):
        idx = row_start + offset
        if idx >= len(recs):
            continue
        item = recs[idx]
        with col:
            with st.container(border=True):
                badge_col, body_col = st.columns([0.9, 2.3])
                with badge_col:
                    st.markdown(f"### #{item['rank']}")
                    if item.get("imUrl"):
                        st.image(
                            item["imUrl"],
                            alt=f"Product image for {item['title']}",
                            width=120,
                        )
                    else:
                        st.caption("No image available")

                with body_col:
                    st.markdown(f"**{item['title']}**")
                    st.write(f"**Brand:** {item['brand']}")
                    st.write(f"**ASIN:** `{item['asin']}`")
                    price = item.get("price")
                    price_str = f"${price:,.2f}" if price is not None else "Price unavailable"
                    st.write(f"**Price:** {price_str}")
                    st.write(f"**{score_label}:** `{item['score']:.4f}`")

if result.get("history"):
    st.divider()
    with st.expander("Previously rated products by this customer (excluded from recommendations)", expanded=False):
        hist_df = pd.DataFrame(result["history"]).rename(
            columns={
                "asin": "ASIN",
                "title": "Product Title",
                "brand": "Brand",
                "rating": "Rating",
            }
        )
        st.dataframe(
            hist_df,
            alt="Sample of products previously rated by the selected customer",
            width="stretch",
            hide_index=True,
        )
