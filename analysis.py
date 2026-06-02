"""
analysis.py — benchmarking and embedding visualisation

Two data science additions beyond the basic scoring:

1. benchmark_methods: measures how well each NLP method correlates with
   Google's own star rating (used as weak ground truth). Produces Pearson
   and Spearman correlation coefficients so the methods can be compared
   quantitatively, not just qualitatively.

2. get_review_embeddings_2d: encodes every individual review as a sentence
   embedding, then uses UMAP (or t-SNE fallback) to project into 2D for
   visualisation. Reveals semantic clustering — do reviews from the same cafe
   group together? Do reviews about food cluster separately from atmosphere?
"""
import numpy as np
import pandas as pd
from scipy import stats
from sentence_transformers import SentenceTransformer

_DIMENSIONS = ["price", "atmosphere", "wait_time", "food_quality"]
_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _composite(dim_scores: dict) -> float:
    return sum(dim_scores.get(d, 5.0) for d in _DIMENSIONS) / len(_DIMENSIONS)


def benchmark_methods(cafe_data: list[dict]) -> dict[str, dict]:
    """
    For each NLP method, correlate composite scores against Google star ratings.
    Returns a dict keyed by method name with correlation stats + raw data for plotting.
    Requires at least 3 cafes with ratings to produce meaningful results.
    """
    cafes = [c for c in cafe_data if c.get("google_rating") and c.get("scores")]
    if len(cafes) < 3:
        return {}

    all_methods = {m for c in cafes for m in c["scores"]}
    results = {}

    for method in all_methods:
        paired = [
            (_composite(c["scores"][method]), c["google_rating"], c["name"])
            for c in cafes
            if method in c["scores"]
        ]
        if len(paired) < 3:
            continue

        nlp_scores, google_ratings, cafe_names = zip(*paired)
        nlp_scores = list(nlp_scores)
        google_ratings = list(google_ratings)

        pearson_r, pearson_p = stats.pearsonr(nlp_scores, google_ratings)
        spearman_r, spearman_p = stats.spearmanr(nlp_scores, google_ratings)

        results[method] = {
            "pearson_r": round(pearson_r, 3),
            "pearson_p": round(pearson_p, 3),
            "spearman_r": round(spearman_r, 3),
            "spearman_p": round(spearman_p, 3),
            "nlp_scores": nlp_scores,
            "google_ratings": google_ratings,
            "cafe_names": list(cafe_names),
        }

    return results


def get_review_embeddings_2d(cafe_data: list[dict], reducer: str = "umap") -> pd.DataFrame:
    """
    Embed every individual review with sentence-transformers, reduce to 2D.
    Each row in the returned DataFrame is one review.

    reducer: "umap" (preferred, needs umap-learn) or "tsne" (sklearn fallback)
    """
    rows = []
    for cafe in cafe_data:
        texts = cafe.get("review_texts", [])
        ratings = cafe.get("review_ratings", [None] * len(texts))
        for text, rating in zip(texts, ratings):
            if text:
                rows.append({
                    "cafe": cafe["name"],
                    "text": text,
                    "review_rating": rating,
                    "google_rating": cafe.get("google_rating", 0),
                })

    if len(rows) < 4:
        return pd.DataFrame()

    model = _get_model()
    embeddings = model.encode([r["text"] for r in rows], show_progress_bar=False)

    if reducer == "umap":
        try:
            import umap as umap_lib
            n_neighbors = min(15, len(rows) - 1)
            coords = umap_lib.UMAP(n_components=2, random_state=42, n_neighbors=n_neighbors).fit_transform(embeddings)
        except ImportError:
            coords = _tsne(embeddings, len(rows))
    else:
        coords = _tsne(embeddings, len(rows))

    df = pd.DataFrame(rows)
    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]
    df["snippet"] = df["text"].str[:120] + "…"
    return df


def _tsne(embeddings: np.ndarray, n: int) -> np.ndarray:
    from sklearn.manifold import TSNE
    perplexity = min(30, n - 1)
    return TSNE(n_components=2, random_state=42, perplexity=perplexity).fit_transform(embeddings)
