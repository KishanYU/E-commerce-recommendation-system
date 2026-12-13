from pathlib import Path

import pandas as pd
import streamlit as st

from recommender import ProductRecommender, load_products


st.set_page_config(page_title="ShopMind Recommender", page_icon="🛍️", layout="wide")
st.title("🛍️ ShopMind Product Recommendation System")

DATA_PATH = Path(__file__).resolve().parent / "data" / "products.csv"

with st.sidebar:
    st.header("Catalog")
    uploaded = st.file_uploader("Upload products CSV", type=["csv"])
    top_n = st.slider("Number of recommendations", 1, 12, 6)


@st.cache_data
def read_demo_catalog() -> pd.DataFrame:
    return load_products(DATA_PATH)


try:
    catalog = read_demo_catalog() if uploaded is None else pd.read_csv(uploaded)
    recommender = ProductRecommender().fit(catalog)
except Exception as exc:
    st.error(f"Could not load the catalog: {exc}")
    st.stop()

categories = ["All"] + sorted(catalog["category"].dropna().unique().tolist())
category_choice = st.sidebar.selectbox("Category", categories)
category = None if category_choice == "All" else category_choice

tab_search, tab_similar = st.tabs(["Search preferences", "Find similar products"])

with tab_search:
    query = st.text_input(
        "What are you looking for?",
        placeholder="For example: wireless headphones for travel",
    )
    if st.button("Recommend", type="primary"):
        recommendations = recommender.recommend_for_query(
            query,
            top_n=top_n,
            category=category,
        )
        if recommendations.empty:
            st.warning("No products match this category.")
        else:
            st.dataframe(
                recommendations[
                    ["name", "brand", "category", "price", "rating", "description"]
                ],
                use_container_width=True,
                hide_index=True,
            )

with tab_similar:
    selected_name = st.selectbox(
        "Choose a product",
        recommender.products["name"].tolist(),
        key="selected_product",
    )
    if st.button("Find similar"):
        selected_id = recommender.products.loc[
            recommender.products["name"].eq(selected_name),
            "product_id",
        ].iloc[0]
        recommendations = recommender.recommend_similar(
            str(selected_id),
            top_n=top_n,
            category=category,
        )
        st.dataframe(
            recommendations[
                ["name", "brand", "category", "price", "rating", "description"]
            ],
            use_container_width=True,
            hide_index=True,
        )

with st.expander("View catalog"):
    st.dataframe(catalog, use_container_width=True, hide_index=True)
