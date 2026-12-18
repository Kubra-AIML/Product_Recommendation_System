"""Page 2: Product Recommendation."""

from __future__ import annotations

import streamlit as st

from recommender import get_recommender

recommender = get_recommender()
sample_ids = recommender.get_sample_customer_ids(12)

st.title("Product Recommendation")
st.caption(
    "Enter an Amazon customer ID from the 10-core dataset for personalized NeuMF recommendations, "
    "or enter any new/unknown ID to test the popularity-based fallback."
)

with st.container(border=True):
    st.subheader("Customer selection & controls")

    col_sample, col_input = st.columns([1.0, 1.2])
    with col_sample:
        selected_sample = st.selectbox(
            "Sample 10-core customer IDs",
            options=["Custom input..."] + sample_ids,
            index=1 if sample_ids else 0,
            help="Select a known 10-core Amazon customer ID or choose 'Custom input...' to type your own.",
        )

    with col_input:
        default_id = (
            st.session_state.get("selected_customer_id", sample_ids[0] if sample_ids else "")
            if selected_sample == "Custom input..."
            else selected_sample
        )
        customer_id = st.text_input(
            "Amazon customer ID",
            value=default_id,
            placeholder="e.g., AJ6TMOHHFJJAJ",
        ).strip()

    top_k_label = st.segmented_control(
        "Number of recommendations",
        options=["Top 5", "Top 10"],
        default="Top 10",
    )
    top_k = 5 if top_k_label == "Top 5" else 10

    # Live ID validation status
    if customer_id:
        resolved_idx = recommender.resolve_customer_id(customer_id)
        if resolved_idx is not None:
            seen_count = len(recommender.history.get(resolved_idx, []))
            st.success(
                f"Existing 10-core customer verified (`{customer_id}`). "
                f"Personalized Experiment 5 NeuMF model will be used ({seen_count} previously rated products excluded).",
                icon=":material/check_circle:",
            )
        else:
            st.warning(
                f"Customer ID `{customer_id}` was not found in the 10-core dataset. "
                "Generating recommendations will use the **Popularity Fallback** method.",
                icon=":material/info:",
            )
    else:
        st.info("Enter an Amazon customer ID above to generate recommendations.")

    generate_clicked = st.button(
        "Generate Recommendations",
        type="primary",
        icon=":material/auto_awesome:",
        disabled=not bool(customer_id),
    )

if generate_clicked and customer_id:
    with st.spinner("Generating recommendations..."):
        result = recommender.recommend(customer_id, top_k=top_k)
        st.session_state["selected_customer_id"] = result["customer_id"]
        st.session_state["recommendation_result"] = result

    st.success(
        f"Generated {result['top_k']} recommendations for `{result['customer_id']}` "
        f"using **{result['method']}**. Open **Recommendation Results** in the sidebar to view the product cards.",
        icon=":material/task_alt:",
    )

    if "pages" in st.session_state and "results" in st.session_state["pages"]:
        st.page_link(
            st.session_state["pages"]["results"],
            label="View Recommendation Results",
            icon=":material/arrow_forward:",
        )
elif "recommendation_result" in st.session_state:
    prev = st.session_state["recommendation_result"]
    st.info(
        f"Current active results: `{prev['customer_id']}` "
        f"({prev['top_k']} items via {prev['method']})."
    )
