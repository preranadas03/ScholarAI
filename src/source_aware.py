import numpy as np

from src.mmr import sigmoid


def is_comparison_query(query):

    query = query.casefold()

    indicators = (
        "compare",
        "comparison",
        "differ",
        "difference",
        "versus",
        " vs ",
        "contrast"
    )

    return any(
        indicator in query
        for indicator in indicators
    )


def source_aware_select(
    query,
    candidates,
    embeddings_by_id,
    top_k=5,
    alpha=0.5,
    lambda_value=0.7,
    beta=0.2,
    adaptive=True
):

    for name, value in [
        ("alpha", alpha),
        ("lambda", lambda_value),
        ("beta", beta)
    ]:

        if not 0 <= value <= 1:

            raise ValueError(
                f"{name} must be between 0 and 1."
            )

    if not isinstance(top_k, int) or top_k < 1:

        raise ValueError(
            "top_k must be a positive integer."
        )

    if not candidates:

        return []

    comparison = is_comparison_query(query)

    if adaptive and not comparison:

        alpha = 1.0

        lambda_value = 1.0

        beta = 0.0

    candidate_ids = [
        item["chunk_id"]
        for item in candidates
    ]

    if len(candidate_ids) != len(set(candidate_ids)):

        raise ValueError("Duplicate candidate IDs.")

    n = len(candidates)

    raw_scores = np.asarray([
        item["reranker_score"]
        for item in candidates
    ], dtype=np.float64)

    if not np.isfinite(raw_scores).all():

        raise ValueError("Invalid reranker scores.")

    ce_relevance = sigmoid(raw_scores)

    hybrid_ranks = np.asarray([
        item["hybrid_rank"]
        for item in candidates
    ], dtype=np.float64)

    if sorted(hybrid_ranks.tolist()) != list(
        range(1, n + 1)
    ):

        raise ValueError("Invalid hybrid ranks.")

    hybrid_relevance = (
        n - hybrid_ranks + 1
    ) / n

    relevance = (
        alpha * ce_relevance
        + (1 - alpha) * hybrid_relevance
    )

    vectors = np.asarray([
        embeddings_by_id[chunk_id]
        for chunk_id in candidate_ids
    ], dtype=np.float32)

    if not np.isfinite(vectors).all():

        raise ValueError("Invalid embeddings.")

    if not np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-4
    ):

        raise ValueError(
            "Embeddings must be normalized."
        )

    similarity = np.clip(
        vectors @ vectors.T,
        0.0,
        1.0
    )

    selected = []

    selected_sources = set()

    remaining = list(range(n))

    results = []

    while remaining and len(selected) < top_k:

        def score_candidate(index):

            source = candidates[index]["source"]

            redundancy = (
                float(
                    similarity[index, selected].max()
                )
                if selected else 0.0
            )

            novelty = float(
                source not in selected_sources
            )

            if not selected:

                score = float(relevance[index])

            else:

                score = (
                    lambda_value * relevance[index]
                    - (1 - lambda_value) * redundancy
                    + beta * novelty
                )

            return (
                float(score),
                redundancy,
                novelty
            )

        best_index = max(
            remaining,
            key=lambda i: (
                score_candidate(i)[0],
                raw_scores[i],
                -hybrid_ranks[i]
            )
        )

        score, redundancy, novelty = (
            score_candidate(best_index)
        )

        result = candidates[best_index].copy()

        result["original_reranked_rank"] = (
            result.get(
                "reranked_rank",
                result.get("rank")
            )
        )

        result["rank"] = len(selected) + 1

        result["ce_relevance"] = float(
            ce_relevance[best_index]
        )

        result["hybrid_relevance"] = float(
            hybrid_relevance[best_index]
        )

        result["blended_relevance"] = float(
            relevance[best_index]
        )

        result["redundancy"] = redundancy

        result["source_novelty"] = novelty

        result["selection_score"] = score

        result["comparison_query"] = comparison

        result["effective_alpha"] = alpha

        result["effective_lambda"] = lambda_value

        result["effective_beta"] = beta

        results.append(result)

        selected.append(best_index)

        selected_sources.add(result["source"])

        remaining.remove(best_index)

    return results
