"""
Method 1: TF-IDF Keyword Scoring
---------------------------------
Concept:
  TF-IDF (Term Frequency–Inverse Document Frequency) weights words by how
  often they appear in a document vs. the whole corpus. Common words like
  "the" get low weight; distinctive words get high weight.

How we use it:
  - Build a TF-IDF matrix across all reviews for a cafe
  - For each dimension, sum the TF-IDF weights of its positive keywords,
    subtract the sum for negative keywords
  - Normalize to 0–10

Strengths:  Simple, fast, very interpretable — you can see exactly which
            words drove the score.
Weaknesses: Vocabulary-locked — "pricey" and "costly" are treated as
            completely different words even though they mean the same thing.
            No semantic understanding at all.

Good experiment: try changing the keyword lists in base.py and watch scores shift.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from .base import DIMENSIONS, normalize_score


def score_reviews(reviews: list[str]) -> dict[str, float]:
    if not reviews:
        return {dim: 5.0 for dim in DIMENSIONS}

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(reviews)
    vocab = vectorizer.get_feature_names_out()

    # Average TF-IDF weight per term across all reviews for this cafe
    avg_weights = tfidf_matrix.mean(axis=0).A1
    word_scores = dict(zip(vocab, avg_weights))

    scores = {}
    for dim, kw in DIMENSIONS.items():
        pos = sum(word_scores.get(w, 0.0) for w in kw["positive"])
        neg = sum(word_scores.get(w, 0.0) for w in kw["negative"])
        scores[dim] = normalize_score(pos - neg, min_val=-0.1, max_val=0.1)

    return scores
