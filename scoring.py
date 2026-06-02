from nlp import tfidf, word2vec, sentence, vader

METHODS = {
    "TF-IDF": tfidf.score_reviews,
    "Word2Vec (GloVe)": word2vec.score_reviews,
    "Sentence Embeddings": sentence.score_reviews,
    "VADER": vader.score_reviews,
}

DIMENSIONS = ["price", "atmosphere", "wait_time", "food_quality"]


def score_cafe(cafe: dict, methods: list[str] | None = None) -> dict:
    reviews = [r["text"] for r in cafe.get("reviews", []) if r.get("text")]

    result = {
        "name": cafe.get("name", "Unknown"),
        "address": cafe.get("formatted_address", ""),
        "google_rating": cafe.get("rating", 0.0),
        "price_level": cafe.get("price_level"),
        "review_count": cafe.get("user_ratings_total", 0),
        "review_texts": reviews,
        "scores": {},
    }

    for method_name, fn in METHODS.items():
        if methods and method_name not in methods:
            continue
        result["scores"][method_name] = fn(reviews)

    return result


def score_all(cafes: list[dict], methods: list[str] | None = None) -> list[dict]:
    return [score_cafe(c, methods) for c in cafes]
