"""
Method 4: VADER Sentiment Analysis
------------------------------------
Concept:
  VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based
  sentiment tool built specifically for short social-media and review text.
  It handles punctuation emphasis ("GREAT!!!"), degree modifiers ("very slow"),
  negations ("not good"), and slang without any ML training.

How we use it:
  - Split each review into sentences
  - Keep only sentences that mention dimension-relevant keywords
  - Run VADER on each relevant sentence → compound score in [-1, +1]
  - Average those scores per dimension

Strengths:  No model download, instant, highly interpretable (compound score
            has a clear meaning). Handles capitalisation, punctuation, and slang.
Weaknesses: Rule-based so it can't learn new patterns. The dimension filtering
            step is naive — a sentence must contain a keyword to be counted,
            so paraphrases that don't use the listed words are missed entirely.

Good experiment: compare VADER vs Sentence Embeddings on cafes with very short
or very dramatic reviews — VADER reacts strongly to punctuation/caps.
"""
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from .base import DIMENSIONS, normalize_score

_analyzer = None


def _get_analyzer():
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]", text) if s.strip()]


def score_reviews(reviews: list[str]) -> dict[str, float]:
    if not reviews:
        return {dim: 5.0 for dim in DIMENSIONS}

    analyzer = _get_analyzer()
    all_sentences = [s for r in reviews for s in _split_sentences(r.lower())]

    scores = {}
    for dim, kw in DIMENSIONS.items():
        all_keywords = kw["positive"] + kw["negative"]
        relevant = [s for s in all_sentences if any(k in s for k in all_keywords)]

        if not relevant:
            scores[dim] = 5.0
            continue

        compounds = [analyzer.polarity_scores(s)["compound"] for s in relevant]
        avg = sum(compounds) / len(compounds)
        scores[dim] = normalize_score(avg, min_val=-1.0, max_val=1.0)

    return scores
