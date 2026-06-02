# Anchor keywords and descriptor sentences for each dimension.
# Positive = good signal, Negative = bad signal.
# anchor_pos / anchor_neg are full phrases used by embedding methods.

DIMENSIONS = {
    "price": {
        "positive": ["cheap", "affordable", "reasonable", "value", "inexpensive", "budget", "worth", "good value", "great value"],
        "negative": ["expensive", "overpriced", "pricey", "costly", "steep", "not worth"],
        "anchor_pos": "affordable cheap reasonable value for money great deal",
        "anchor_neg": "expensive overpriced not worth the money too costly",
    },
    "atmosphere": {
        "positive": ["cozy", "vibe", "atmosphere", "ambience", "lovely", "charming", "relaxed", "comfortable", "aesthetic", "beautiful", "welcoming", "warm", "nice spot"],
        "negative": ["noisy", "loud", "cramped", "uncomfortable", "cold", "sterile", "unwelcoming", "boring"],
        "anchor_pos": "cozy warm welcoming atmosphere great vibe lovely ambience",
        "anchor_neg": "noisy cramped uncomfortable cold unfriendly atmosphere",
    },
    "wait_time": {
        "positive": ["quick", "fast", "prompt", "efficient", "speedy", "no wait", "immediate", "timely"],
        "negative": ["slow", "wait", "long wait", "ages", "forever", "took long", "delayed", "understaffed"],
        "anchor_pos": "quick fast service no waiting prompt efficient",
        "anchor_neg": "slow long wait ages to get served delayed service",
    },
    "food_quality": {
        "positive": ["delicious", "amazing", "great", "excellent", "tasty", "fresh", "flavourful", "fantastic", "best", "incredible", "quality", "loved"],
        "negative": ["bland", "average", "disappointing", "mediocre", "bad", "terrible", "overcooked", "stale", "poor"],
        "anchor_pos": "delicious fresh high quality food amazing flavour fantastic",
        "anchor_neg": "bland disappointing poor quality bad food mediocre stale",
    },
}


def normalize_score(score: float, min_val: float = -1.0, max_val: float = 1.0) -> float:
    """Clamp and scale a raw score into the 0–10 range."""
    if max_val == min_val:
        return 5.0
    scaled = (score - min_val) / (max_val - min_val) * 10
    return round(max(0.0, min(10.0, scaled)), 2)
