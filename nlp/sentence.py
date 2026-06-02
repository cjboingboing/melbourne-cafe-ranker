"""
Method 3: Sentence Embeddings (sentence-transformers)
------------------------------------------------------
Concept:
  Instead of averaging individual word vectors, a sentence transformer encodes
  an entire sentence into a single vector that captures its full meaning — including
  word order, context, and relationships between words.

  "The coffee was not cheap" and "The coffee was cheap" will get very different
  vectors here, unlike word2vec where they'd be nearly identical.

How we use it:
  - Encode every review as a sentence embedding → average them into one cafe vector
  - Encode positive and negative descriptor phrases for each dimension
  - Score = cosine_similarity(cafe_vec, pos_descriptor) - cosine_similarity(cafe_vec, neg_descriptor)

Model: all-MiniLM-L6-v2 (~80 MB, fast inference, strong performance)
       Downloaded once by sentence-transformers, then cached.

Strengths:  Best semantic understanding of the four methods. Context-aware,
            handles paraphrases and negation much better. State-of-the-art for
            short text similarity tasks.
Weaknesses: Slower than TF-IDF/VADER. Less interpretable — hard to explain
            why a score came out the way it did. Still limited by the 5-review
            ceiling from Google's API.

Good experiment: write your own anchor phrases in base.py and see how sensitive
the scores are — sentence embeddings reward precise descriptor wording.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from .base import DIMENSIONS, normalize_score

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def score_reviews(reviews: list[str]) -> dict[str, float]:
    if not reviews:
        return {dim: 5.0 for dim in DIMENSIONS}

    model = _get_model()
    review_embeddings = model.encode(reviews, show_progress_bar=False)
    cafe_vec = review_embeddings.mean(axis=0, keepdims=True)

    scores = {}
    for dim, kw in DIMENSIONS.items():
        pos_emb = model.encode([kw["anchor_pos"]])
        neg_emb = model.encode([kw["anchor_neg"]])
        pos_sim = float(cosine_similarity(cafe_vec, pos_emb)[0][0])
        neg_sim = float(cosine_similarity(cafe_vec, neg_emb)[0][0])
        scores[dim] = normalize_score(pos_sim - neg_sim, min_val=-0.3, max_val=0.3)

    return scores
