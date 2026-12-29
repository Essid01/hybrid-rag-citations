"""Weighted Reciprocal Rank Fusion.

score(d) = sum over retrievers r of  weight_r / (k + rank_r(d))

Only ranks are used, so cosine similarities and BM25 scores, which live on unrelated
scales, never have to be normalised. `k` (60 in the original paper) flattens the gap
between the first ranks, so that agreement between retrievers beats a single first place.
"""

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]], weights: dict[str, float], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Merge ranked lists of ids, best first. Ties are broken by id."""
    scores: dict[str, float] = {}
    for name, ranking in rankings.items():
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weights[name] / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
