import numpy as np


DEFAULT_LAMBDA = 0.7


def sigmoid(scores):

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    return 1.0 / (
        1.0 + np.exp(-np.clip(scores, -60, 60))
    )


def mmr_select(
    candidates,
    embeddings_by_id,
    top_k=5,
    lambda_value=DEFAULT_LAMBDA
):

    if not 0 <= lambda_value <= 1:

        raise ValueError(
            "Lambda must be between 0 and 1."
        )

    if not isinstance(top_k, int) or top_k < 1:

        raise ValueError(
            "top_k must be a positive integer."
        )

    if not candidates:

        return []

    candidate_ids = [
        item["chunk_id"]
        for item in candidates
    ]

    if len(candidate_ids) != len(set(candidate_ids)):

        raise ValueError("Duplicate candidate IDs.")

    relevance = sigmoid([
        item["reranker_score"]
        for item in candidates
    ])

    vectors = np.asarray([
        embeddings_by_id[chunk_id]
        for chunk_id in candidate_ids
    ], dtype=np.float32)

    if not np.isfinite(vectors).all():

        raise ValueError("Invalid candidate embeddings.")

    if not np.isfinite(relevance).all():

        raise ValueError("Invalid relevance scores.")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):

        raise ValueError("Embeddings must be normalized.")

    similarity = np.clip(
        vectors @ vectors.T,
        0.0,
        1.0
    )

    selected = []

    remaining = list(range(len(candidates)))

    results = []

    while remaining and len(selected) < top_k:

        if not selected:

            best_index = max(
                remaining,
                key=lambda i: relevance[i]
            )

            redundancy = 0.0

            best_score = float(relevance[best_index])

        else:

            def calculate_score(index):

                redundancy = float(
                    similarity[index, selected].max()
                )

                return (
                    lambda_value * relevance[index]
                    - (1 - lambda_value) * redundancy
                )

            best_index = max(
                remaining,
                key=calculate_score
            )

            redundancy = float(
                similarity[best_index, selected].max()
            )

            best_score = float(
                calculate_score(best_index)
            )

        result = candidates[best_index].copy()

        result["original_reranked_rank"] = (
            candidates[best_index].get(
                "reranked_rank",
                candidates[best_index].get("rank")
            )
        )

        result["rank"] = len(selected) + 1

        result["normalized_relevance"] = float(
            relevance[best_index]
        )

        result["redundancy"] = redundancy

        result["mmr_score"] = best_score

        results.append(result)

        selected.append(best_index)

        remaining.remove(best_index)

    return results
