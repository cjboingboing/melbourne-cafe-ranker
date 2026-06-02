import streamlit as st
import pandas as pd
import plotly.graph_objects as go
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

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Search")
    query = st.text_input("Query", "cafes in Melbourne CBD")
    max_results = st.slider("Max cafes to fetch", 5, 40, 15)

    st.header("NLP Methods")
    st.caption("Note: Word2Vec (~66 MB) and Sentence Embeddings (~80 MB) download their models on first use.")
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

if st.session_state.cafe_data:
    data = st.session_state.cafe_data
    available_methods = [m for m in selected_methods if any(m in c["scores"] for c in data)]

    st.subheader("Rankings")
    rank_method = st.selectbox("Score by method", available_methods)

    # Build rankings table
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

    # ── Cafe deep-dive ────────────────────────────────────────────────────────

    st.subheader("Cafe Deep Dive")
    cafe_name = st.selectbox("Select a cafe", [c["name"] for c in data])
    cafe = next(c for c in data if c["name"] == cafe_name)

    col1, col2 = st.columns([3, 2])

    with col1:
        # Radar chart — one trace per selected method
        fig = go.Figure()
        categories = [DIM_LABELS[d] for d in DIMENSIONS]
        theta = categories + [categories[0]]  # close the polygon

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
            title=f"{cafe_name}",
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

        st.markdown("**Scores by method:**")
        if len(available_methods) > 1:
            comparison_rows = []
            for method in available_methods:
                if method in cafe["scores"]:
                    row = {"Method": method}
                    for d in DIMENSIONS:
                        row[DIM_LABELS[d]] = round(cafe["scores"][method].get(d, 5.0), 1)
                    comparison_rows.append(row)
            st.dataframe(
                pd.DataFrame(comparison_rows).set_index("Method"),
                use_container_width=True,
            )

    with st.expander("Raw reviews"):
        for i, review in enumerate(cafe.get("review_texts", []), 1):
            st.markdown(f"**{i}.** {review}")
            st.divider()

else:
    st.info("Configure your search in the sidebar and click **Fetch & Analyse** to begin.")

    st.markdown("""
### How it works

Reviews are fetched from the Google Places API (up to 5 per cafe — a free-tier limit).
Four different NLP methods then score each cafe on four dimensions:

| Dimension | What's being measured |
|-----------|----------------------|
| Price (value) | Is the cafe good value for money? |
| Atmosphere | What's the vibe / ambience like? |
| Wait Time | How fast is the service? |
| Food Quality | How good is the food? |

### The NLP methods

| Method | Approach | Key learning |
|--------|----------|-------------|
| **TF-IDF** | Keyword frequency weighting | Simple baseline; shows how vocabulary limits NLP |
| **Word2Vec (GloVe)** | Word vector cosine similarity | Captures synonyms without explicit keyword lists |
| **Sentence Embeddings** | Full-sentence meaning via transformer | Context-aware; best accuracy |
| **VADER** | Rule-based lexicon | No ML needed; handles punctuation & slang |

Scores are 0–10 where **higher is always better** (price = value for money, not raw cost).
""")
