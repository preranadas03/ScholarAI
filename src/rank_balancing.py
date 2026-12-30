import math


DEFAULT_BALANCING_THRESHOLD = 0.0

DEFAULT_HYBRID_DEPTH = 7


def balance_rankings(
    candidates,
    ce_count=5,
    hybrid_count=DEFAULT_HYBRID_DEPTH
):

    if ce_count <= 0 or hybrid_count <= 0:

        raise ValueError(
            "Selection depths must be positive."
        )

    ce_ranked = sorted(
        candidates,
        key=lambda item: item["rank"]
    )

    hybrid_ranked = sorted(
        candidates,
        key=lambda item: item["hybrid_rank"]
    )

    selected = []

    seen = set()

    def add(candidate, method):

        chunk_id = candidate["chunk_id"]

        if chunk_id in seen:

            return

        item = dict(candidate)

        item["original_ce_rank"] = (
            candidate["rank"]
        )

        item["selection_method"] = method

        item["retrieval_strategy"] = (
            "rank_balanced"
        )

        item["rank"] = len(selected) + 1

        selected.append(item)

        seen.add(chunk_id)

    for candidate in ce_ranked[:ce_count]:

        add(candidate, "cross_encoder")

    for candidate in hybrid_ranked[:hybrid_count]:

        add(candidate, "hybrid")

    return selected


def apply_rank_balancing(
    retrieval,
    threshold=DEFAULT_BALANCING_THRESHOLD,
    hybrid_count=DEFAULT_HYBRID_DEPTH
):

    threshold = float(threshold)

    if not math.isfinite(threshold):

        raise ValueError(
            "Threshold must be finite."
        )

    output = dict(retrieval)

    score = retrieval["top_relevance_logit"]

    original_results = retrieval["results"]

    diagnostics = {
        "applied": False,

        "threshold": threshold,

        "top_score": score,

        "original_count": len(original_results),

        "final_count": len(original_results),

        "additional_chunks": 0,

        "reason": None
    }

    output["rank_balancing"] = diagnostics

    if not original_results:

        diagnostics["reason"] = "empty_results"

        return output

    if retrieval["comparison_query"]:

        diagnostics["reason"] = (
            "preserve_source_aware_selection"
        )

        return output

    if score is None:

        diagnostics["reason"] = "missing_score"

        return output

    if not math.isfinite(float(score)):

        raise ValueError(
            "Relevance score must be finite."
        )

    if score >= threshold:

        diagnostics["reason"] = (
            "standard_selection_sufficient"
        )

        return output

    balanced = balance_rankings(
        retrieval["all_candidates"],

        ce_count=len(original_results),

        hybrid_count=hybrid_count
    )

    original_ids = {
        item["chunk_id"]
        for item in original_results
    }

    balanced_ids = {
        item["chunk_id"]
        for item in balanced
    }

    if not original_ids.issubset(balanced_ids):

        raise RuntimeError(
            "Original evidence was lost."
        )

    if len(balanced_ids) != len(balanced):

        raise RuntimeError(
            "Duplicate evidence detected."
        )

    output["results"] = balanced

    output["strategy"] = "rank_balanced"

    output["unique_sources"] = sorted({
        item["source"]
        for item in balanced
    })

    output["number_of_sources"] = len(
        output["unique_sources"]
    )

    diagnostics["applied"] = True

    diagnostics["reason"] = (
        "weak_retrieval_relevance"
    )

    diagnostics["final_count"] = len(balanced)

    diagnostics["additional_chunks"] = (
        len(balanced) - len(original_results)
    )

    return output
