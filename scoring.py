METHODS = ["TF-IDF", "Word2Vec (GloVe)", "Sentence Embeddings", "VADER"]

_METHOD_MODULES = {
    "TF-IDF": "nlp.tfidf",
    "Word2Vec (GloVe)": "nlp.word2vec",
    "Sentence Embeddings": "nlp.sentence",
    "VADER": "nlp.vader",
}


def _get_scorer(method_name: str):
    import importlib
    mod = importlib.import_module(_METHOD_MODULES[method_name])
    return mod.score_reviews

DIMENSIONS = ["price", "atmosphere", "wait_time", "food_quality"]


def score_cafe(cafe: dict, methods: list[str] | None = None) -> dict:
    raw_reviews = [r for r in cafe.get("reviews", []) if r.get("text")]
    reviews = [r["text"] for r in raw_reviews]
    review_ratings = [r.get("rating") for r in raw_reviews]  # individual reviewer star ratings (1–5)

    result = {
        "name": cafe.get("name", "Unknown"),
        "address": cafe.get("formatted_address", ""),
        "google_rating": cafe.get("rating", 0.0),
        "price_level": cafe.get("price_level"),
        "review_count": cafe.get("user_ratings_total", 0),
        "review_texts": reviews,
        "review_ratings": review_ratings,
        "scores": {},
    }

    for method_name in METHODS:
        if methods and method_name not in methods:
            continue
        result["scores"][method_name] = _get_scorer(method_name)(reviews)

    return result


def score_all(cafes: list[dict], methods: list[str] | None = None) -> list[dict]:
    return [score_cafe(c, methods) for c in cafes]
