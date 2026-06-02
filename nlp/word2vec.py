"""
Method 2: Word Embeddings (GloVe via gensim)
---------------------------------------------
Concept:
  Word embeddings map each word to a dense vector (e.g. 50 numbers) such that
  words with similar meanings end up geometrically close. "pricey" and "costly"
  will have similar vectors because they appear in similar contexts in training data.

How we use it:
  - Average the word vectors across all review words → one vector per cafe
  - Build anchor vectors for each dimension's positive/negative descriptor phrases
  - Score = cosine_similarity(cafe_vec, pos_anchor) - cosine_similarity(cafe_vec, neg_anchor)

Model: glove-wiki-gigaword-50 (~66 MB, downloaded once by gensim, then cached)

Strengths:  Captures synonyms and related words automatically. "pricey" ≈ "costly" ≈ "steep"
Weaknesses: Averages word vectors loses word order and sentence structure.
            Out-of-vocabulary words (e.g. slang) are silently dropped.
            No negation handling — "not cheap" looks similar to "cheap".

Good experiment: compare scores here vs TF-IDF — they'll diverge when reviewers
use synonyms that aren't in the keyword lists.
"""
import numpy as np
import gensim.downloader as gensim_downloader
from .base import DIMENSIONS, normalize_score

_model = None


def _get_model():
    global _model
    if _model is None:
        # Downloaded once to gensim's cache (~66 MB)
        _model = gensim_downloader.load("glove-wiki-gigaword-50")
    return _model


def _text_to_vec(text: str, model) -> np.ndarray | None:
    words = text.lower().split()
    vecs = [model[w] for w in words if w in model]
    return np.mean(vecs, axis=0) if vecs else None


def _cosine_sim(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0


def score_reviews(reviews: list[str]) -> dict[str, float]:
    if not reviews:
        return {dim: 5.0 for dim in DIMENSIONS}

    model = _get_model()
    review_vecs = [_text_to_vec(r, model) for r in reviews]
    review_vecs = [v for v in review_vecs if v is not None]

    if not review_vecs:
        return {dim: 5.0 for dim in DIMENSIONS}

    cafe_vec = np.mean(review_vecs, axis=0)

    scores = {}
    for dim, kw in DIMENSIONS.items():
        pos_vec = _text_to_vec(kw["anchor_pos"], model)
        neg_vec = _text_to_vec(kw["anchor_neg"], model)
        raw = _cosine_sim(cafe_vec, pos_vec) - _cosine_sim(cafe_vec, neg_vec)
        scores[dim] = normalize_score(raw, min_val=-0.4, max_val=0.4)

    return scores
