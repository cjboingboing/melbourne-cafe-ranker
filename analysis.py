"""
analysis.py — benchmarking and dimension-space visualisation

1. benchmark_methods: Pearson/Spearman correlation of each NLP method's
   composite score vs Google's star rating (weak ground truth).

2. cafe_score_projection: PCA on the 4 dimension scores (price, atmosphere,
   wait_time, food_quality) to project cafes into 2D. Each point is a cafe;
   nearby cafes have similar profiles across all dimensions. Axis labels are
   derived from PCA loadings so the plot is self-explaining.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

_DIMENSIONS = ["price", "atmosphere", "wait_time", "food_quality"]
_DIM_LABELS = {
    "price": "Price (value)",
    "atmosphere": "Atmosphere",
    "wait_time": "Wait Time",
    "food_quality": "Food Quality",
}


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


def cafe_score_projection(cafe_data: list[dict], method: str) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """
    Project cafes into 2D using PCA on their 4 dimension scores.

    Each cafe becomes a point. Nearby points have similar profiles across
    price/atmosphere/wait_time/food_quality. Axis labels are built from PCA
    loadings so you can read off what each direction represents.

    Returns:
        df          — one row per cafe with pc1, pc2, scores, metadata
        loadings_df — PCA component loadings (which dimensions drive each axis)
        var1        — % variance explained by PC1
        var2        — % variance explained by PC2
    """
    rows = []
    for cafe in cafe_data:
        scores = cafe.get("scores", {}).get(method)
        if not scores:
            continue
        rows.append({
            "cafe": cafe["name"],
            "google_rating": cafe.get("google_rating", 0.0),
            "price_level": cafe.get("price_level"),
            "review_count": cafe.get("review_count", 0),
            **{d: scores.get(d, 5.0) for d in _DIMENSIONS},
        })

    if len(rows) < 3:
        return pd.DataFrame(), pd.DataFrame(), 0.0, 0.0

    df = pd.DataFrame(rows)
    X = df[_DIMENSIONS].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)

    df["pc1"] = coords[:, 0]
    df["pc2"] = coords[:, 1]

    # Add readable score labels for hover
    for d in _DIMENSIONS:
        df[_DIM_LABELS[d]] = df[d].round(1)

    loadings_df = pd.DataFrame(
        pca.components_,
        columns=[_DIM_LABELS[d] for d in _DIMENSIONS],
        index=["PC1", "PC2"],
    ).round(3)

    var1 = round(pca.explained_variance_ratio_[0] * 100, 1)
    var2 = round(pca.explained_variance_ratio_[1] * 100, 1)

    return df, loadings_df, var1, var2


def _axis_label(loadings: pd.Series, variance_pct: float) -> str:
    """Build a human-readable axis label from the dominant PCA loading."""
    dominant = loadings.abs().idxmax()
    direction = "↑ high" if loadings[dominant] > 0 else "↓ low"
    return f"{dominant} {direction}  ({variance_pct}% var)"
