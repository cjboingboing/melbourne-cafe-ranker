import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from fetch import load_all_cafes
from scoring import score_all, METHODS, DIMENSIONS

st.set_page_config(page_title="Melbourne Cafe Ranker", layout="wide")
st.title("Melbourne Cafe Sentiment Ranker")
st.caption("NLP-powered analysis of Google Reviews — compare 4 different methods side by side")

DIM_LABELS = {
    "price": "Price (value)",
    "atmosphere": "Atmosphere",
    "wait_time": "Wait Time",
    "food_quality": "Food Quality",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Search")
    query = st.text_input("Query", "cafes in Melbourne CBD")
    max_results = st.slider("Max cafes to fetch", 5, 40, 15)

    st.header("NLP Methods")
    st.caption("Word2Vec (~66 MB) and Sentence Embeddings (~80 MB) download their models on first use.")
    selected_methods = [m for m in METHODS if st.checkbox(m, value=(m == "VADER"))]

    fetch_btn = st.button("Fetch & Analyse", type="primary", use_container_width=True)

    st.divider()
    if st.button("Clear cache", use_container_width=True):
        import shutil
        shutil.rmtree("data", ignore_errors=True)
        st.success("Cache cleared.")

# ── Session state ─────────────────────────────────────────────────────────────

if "cafe_data" not in st.session_state:
    st.session_state.cafe_data = None

if fetch_btn:
    if not selected_methods:
        st.sidebar.error("Select at least one NLP method.")
    else:
        with st.spinner("Fetching cafes from Google Places API..."):
            try:
                cafes = load_all_cafes(query, max_results)
            except ValueError as e:
                st.error(str(e))
                st.stop()

        with st.spinner(f"Running NLP analysis with: {', '.join(selected_methods)}..."):
            st.session_state.cafe_data = score_all(cafes, selected_methods)

        st.sidebar.success(f"Analysed {len(st.session_state.cafe_data)} cafes.")

# ── Main content ──────────────────────────────────────────────────────────────

if not st.session_state.cafe_data:
    st.info("Configure your search in the sidebar and click **Fetch & Analyse** to begin.")
    st.markdown("""
### How it works

Reviews are fetched from the Google Places API (up to 5 per cafe).
Four NLP methods score each cafe on four dimensions, which are then benchmarked
against Google's own star rating and visualised in embedding space.

| Dimension | What's being measured |
|-----------|----------------------|
| Price (value) | Is the cafe good value for money? |
| Atmosphere | Vibe / ambience |
| Wait Time | Speed of service |
| Food Quality | How good is the food? |

| Method | Approach |
|--------|----------|
| **TF-IDF** | Keyword frequency weighting — simple baseline |
| **Word2Vec (GloVe)** | Word vector similarity — captures synonyms |
| **Sentence Embeddings** | Full-sentence transformer — best accuracy |
| **VADER** | Rule-based lexicon — fast, no ML needed |
""")
    st.stop()

data = st.session_state.cafe_data
available_methods = [m for m in selected_methods if any(m in c["scores"] for c in data)]

tab1, tab2, tab3 = st.tabs(["Rankings & Deep Dive", "Method Benchmarking", "Embedding Space"])

# ── Tab 1: Rankings & Deep Dive ───────────────────────────────────────────────

with tab1:
    st.subheader("Rankings")
    rank_method = st.selectbox("Score by method", available_methods, key="rank_method")

    rows = []
    for cafe in data:
        method_scores = cafe["scores"].get(rank_method, {})
        row = {
            "Cafe": cafe["name"],
            "Google Rating": cafe["google_rating"],
            "Reviews": cafe["review_count"],
        }
        dim_scores = [method_scores.get(d, 5.0) for d in DIMENSIONS]
        for d, s in zip(DIMENSIONS, dim_scores):
            row[DIM_LABELS[d]] = round(s, 1)
        row["Composite"] = round(sum(dim_scores) / len(dim_scores), 1)
        rows.append(row)

    df = (
        pd.DataFrame(rows)
        .sort_values("Composite", ascending=False)
        .reset_index(drop=True)
    )
    df.index += 1

    st.dataframe(
        df.style.background_gradient(subset=list(DIM_LABELS.values()) + ["Composite"], cmap="RdYlGn"),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Cafe Deep Dive")
    cafe_name = st.selectbox("Select a cafe", [c["name"] for c in data], key="deep_dive_cafe")
    cafe = next(c for c in data if c["name"] == cafe_name)

    col1, col2 = st.columns([3, 2])

    with col1:
        fig = go.Figure()
        categories = [DIM_LABELS[d] for d in DIMENSIONS]
        theta = categories + [categories[0]]

        for method in available_methods:
            if method not in cafe["scores"]:
                continue
            values = [cafe["scores"][method].get(d, 5.0) for d in DIMENSIONS]
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=theta,
                fill="toself",
                name=method,
                opacity=0.55,
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
            title=cafe_name,
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=-0.25),
            margin=dict(t=50, b=80),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown(f"**Address:** {cafe['address']}")
        st.markdown(f"**Google Rating:** {cafe['google_rating']} / 5  ({cafe['review_count']} reviews)")
        if cafe.get("price_level") is not None:
            st.markdown(f"**Price Level:** {'$' * max(1, cafe['price_level'])}")

        if len(available_methods) > 1:
            st.markdown("**Scores by method:**")
            comparison_rows = []
            for method in available_methods:
                if method in cafe["scores"]:
                    row = {"Method": method}
                    for d in DIMENSIONS:
                        row[DIM_LABELS[d]] = round(cafe["scores"][method].get(d, 5.0), 1)
                    comparison_rows.append(row)
            st.dataframe(pd.DataFrame(comparison_rows).set_index("Method"), use_container_width=True)

    with st.expander("Raw reviews"):
        for i, review in enumerate(cafe.get("review_texts", []), 1):
            st.markdown(f"**{i}.** {review}")
            st.divider()

# ── Tab 2: Method Benchmarking ────────────────────────────────────────────────

with tab2:
    st.subheader("Method Benchmarking")
    st.markdown(
        "Each NLP method's composite score (average of 4 dimensions) is compared "
        "against Google's star rating as a weak ground truth. "
        "A higher correlation means the method's scores are more consistent with "
        "how real users rated the cafe overall."
    )

    from analysis import benchmark_methods
    benchmark = benchmark_methods(data)

    if not benchmark:
        st.warning("Need at least 3 cafes with scores to benchmark. Fetch more cafes or run more methods.")
    else:
        # Correlation bar chart
        bench_df = pd.DataFrame([
            {
                "Method": m,
                "Pearson r": v["pearson_r"],
                "Spearman r": v["spearman_r"],
                "Pearson p": v["pearson_p"],
                "Spearman p": v["spearman_p"],
            }
            for m, v in benchmark.items()
        ]).sort_values("Pearson r", ascending=False)

        fig_bar = px.bar(
            bench_df,
            x="Pearson r",
            y="Method",
            orientation="h",
            color="Pearson r",
            color_continuous_scale="RdYlGn",
            range_color=[-1, 1],
            title="Pearson Correlation: NLP Composite Score vs Google Rating",
            text="Pearson r",
        )
        fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_bar.update_layout(height=300, showlegend=False, xaxis_range=[-1, 1])
        fig_bar.add_vline(x=0, line_dash="dash", line_color="grey")
        st.plotly_chart(fig_bar, use_container_width=True)

        # Correlation stats table
        st.dataframe(bench_df.set_index("Method"), use_container_width=True)

        st.caption(
            "p-value < 0.05 suggests the correlation is statistically significant, "
            "though with ~15 cafes this threshold is hard to reach — that's a real limitation worth noting."
        )

        st.divider()

        # Scatter plot for selected method
        scatter_method = st.selectbox("Scatter plot for method", list(benchmark.keys()), key="bench_scatter")
        bm = benchmark[scatter_method]

        fig_scatter = px.scatter(
            x=bm["nlp_scores"],
            y=bm["google_ratings"],
            text=bm["cafe_names"],
            labels={"x": f"{scatter_method} Composite Score (0–10)", "y": "Google Star Rating (1–5)"},
            title=f"{scatter_method}: NLP Score vs Google Rating  (r = {bm['pearson_r']})",
            trendline="ols",
        )
        fig_scatter.update_traces(textposition="top center", marker_size=10)
        fig_scatter.update_layout(height=450)
        st.plotly_chart(fig_scatter, use_container_width=True)

# ── Tab 3: Embedding Space ────────────────────────────────────────────────────

with tab3:
    st.subheader("Review Embedding Space")
    st.markdown(
        "Every individual review is encoded as a 384-dimensional sentence embedding, "
        "then projected into 2D using **UMAP** (falls back to t-SNE if umap-learn isn't installed). "
        "Points that end up close together have semantically similar content. "
        "Look for: do reviews from the same cafe cluster? Do high-rated reviews "
        "separate from low-rated ones?"
    )

    reducer_choice = st.radio("Dimensionality reduction", ["umap", "tsne"], horizontal=True, key="reducer")
    colour_by = st.radio("Colour points by", ["Cafe", "Google Rating", "Review Rating"], horizontal=True, key="colour_by")

    if st.button("Compute embeddings", type="primary"):
        with st.spinner("Encoding reviews and reducing dimensions... (first run downloads ~80 MB model)"):
            from analysis import get_review_embeddings_2d
            st.session_state.embed_df = get_review_embeddings_2d(data, reducer=reducer_choice)
            st.session_state.embed_reducer = reducer_choice

    if "embed_df" in st.session_state and not st.session_state.embed_df.empty:
        embed_df = st.session_state.embed_df

        colour_col = {
            "Cafe": "cafe",
            "Google Rating": "google_rating",
            "Review Rating": "review_rating",
        }[colour_by]

        fig_embed = px.scatter(
            embed_df,
            x="x",
            y="y",
            color=colour_col,
            hover_data={"cafe": True, "snippet": True, "x": False, "y": False},
            color_continuous_scale="RdYlGn" if colour_col != "cafe" else None,
            title=f"Review Embedding Space ({st.session_state.get('embed_reducer', reducer_choice).upper()}) — coloured by {colour_by}",
            height=600,
        )
        fig_embed.update_traces(marker_size=8, marker_opacity=0.75)
        fig_embed.update_layout(legend_title_text=colour_by)
        st.plotly_chart(fig_embed, use_container_width=True)

        st.caption(f"{len(embed_df)} reviews from {embed_df['cafe'].nunique()} cafes.")
    else:
        st.info("Click **Compute embeddings** above to generate the visualisation.")
