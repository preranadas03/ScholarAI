
import json
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations

import numpy as np

from audit_benchmark import (
    EVAL_DIR,
    load_datasets,
)

from embedding_model import (
    MODEL_NAME,
    load_embedding_model,
)


REPORT_PATH = (
    EVAL_DIR / "benchmark_semantic_overlap_report.json"
)

HIGH_THRESHOLD = 0.90
MEDIUM_THRESHOLD = 0.80
LOW_THRESHOLD = 0.70

TOP_MATCHES = 3

HISTORICAL_DATASETS = [
    "development_original",
    "abstention",
    "historical_holdout",
]


def get_priority(score):

    if score >= HIGH_THRESHOLD:
        return "high"

    if score >= MEDIUM_THRESHOLD:
        return "medium"

    if score >= LOW_THRESHOLD:
        return "low"

    return "below_threshold"


def encode_questions(model, records):

    questions = [
        record["question"]
        for record in records
    ]

    embeddings = model.encode(
        questions,
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain invalid numeric values."
        )

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(
            "Embeddings are not correctly normalized."
        )

    return embeddings


def create_match(
    record_a,
    record_b,
    score,
    comparison_type,
):

    score = float(np.clip(score, -1.0, 1.0))

    exact_match = (
        record_a["normalized_question"]
        == record_b["normalized_question"]
    )

    return {
        "comparison_type": comparison_type,
        "dataset_a": record_a["dataset"],
        "id_a": record_a["id"],
        "question_a": record_a["question"],
        "category_a": record_a["category"],
        "dataset_b": record_b["dataset"],
        "id_b": record_b["id"],
        "question_b": record_b["question"],
        "category_b": record_b["category"],
        "cosine_similarity": round(score, 6),
        "priority": get_priority(score),
        "exact_match": exact_match,
    }


def print_match(match):

    print("-" * 75)

    print(
        f"{match['id_a']} vs {match['id_b']} | "
        f"Similarity: {match['cosine_similarity']:.4f} | "
        f"Priority: {match['priority']}"
    )

    print(
        f"[{match['dataset_a']}] "
        f"{match['question_a']}"
    )

    print(
        f"[{match['dataset_b']}] "
        f"{match['question_b']}"
    )

    print("Exact match:", match["exact_match"])


def main():

    print("=" * 80)
    print("SCHOLARAI 2.0 - SEMANTIC OVERLAP AUDIT")
    print("=" * 80)

    datasets, metadata = load_datasets()

    reviewed = [
        {**record, "dataset": "reviewed"}
        for record in datasets["reviewed"]
    ]

    historical = []

    for name in HISTORICAL_DATASETS:

        historical.extend([
            {**record, "dataset": name}
            for record in datasets[name]
        ])

    if not reviewed or not historical:
        raise ValueError(
            "Reviewed and historical datasets must not be empty."
        )

    print("\nReviewed questions:", len(reviewed))
    print("Historical questions:", len(historical))

    model = load_embedding_model()

    print("\nENCODING REVIEWED QUESTIONS")

    reviewed_embeddings = encode_questions(
        model,
        reviewed,
    )

    print("\nENCODING HISTORICAL QUESTIONS")

    historical_embeddings = encode_questions(
        model,
        historical,
    )

    # For normalized embeddings, dot product equals
    # cosine similarity.

    cross_similarity = (
        reviewed_embeddings
        @ historical_embeddings.T
    )

    internal_similarity = (
        reviewed_embeddings
        @ reviewed_embeddings.T
    )

    cross_matches = []
    internal_matches = []
    top_matches_by_question = {}

    # Reviewed vs historical comparisons.

    for i, record_a in enumerate(reviewed):

        scores = cross_similarity[i]

        ranked_indices = sorted(
            range(len(historical)),
            key=lambda j: (-float(scores[j]), j),
        )

        top_matches = []

        for j in ranked_indices[:TOP_MATCHES]:

            top_matches.append(
                create_match(
                    record_a,
                    historical[j],
                    scores[j],
                    "cross_dataset",
                )
            )

        top_matches_by_question[
            record_a["id"]
        ] = top_matches

        for j, record_b in enumerate(historical):

            if scores[j] >= LOW_THRESHOLD:

                cross_matches.append(
                    create_match(
                        record_a,
                        record_b,
                        scores[j],
                        "cross_dataset",
                    )
                )

    # Unique pairs within the reviewed benchmark.

    for i, j in combinations(
        range(len(reviewed)), 2
    ):

        score = internal_similarity[i, j]

        if score >= LOW_THRESHOLD:

            internal_matches.append(
                create_match(
                    reviewed[i],
                    reviewed[j],
                    score,
                    "within_reviewed",
                )
            )

    cross_matches.sort(
        key=lambda match: match["cosine_similarity"],
        reverse=True,
    )

    internal_matches.sort(
        key=lambda match: match["cosine_similarity"],
        reverse=True,
    )

    cross_counts = Counter(
        match["priority"]
        for match in cross_matches
    )

    internal_counts = Counter(
        match["priority"]
        for match in internal_matches
    )

    print("\n" + "=" * 80)
    print("CROSS-DATASET SIMILARITY SUMMARY")
    print("=" * 80)

    print(
        "Total comparisons:",
        cross_similarity.size,
    )

    print(
        "Flagged pairs:",
        len(cross_matches),
    )

    for priority in ("high", "medium", "low"):

        print(
            f"{priority.capitalize()} priority:",
            cross_counts[priority],
        )

    print("\nTOP 20 CROSS-DATASET MATCHES")

    for match in cross_matches[:20]:
        print_match(match)

    print("\n" + "=" * 80)
    print("INTERNAL SIMILARITY SUMMARY")
    print("=" * 80)

    internal_comparisons = (
        len(reviewed) * (len(reviewed) - 1) // 2
    )

    print(
        "Total unique comparisons:",
        internal_comparisons,
    )

    print(
        "Flagged pairs:",
        len(internal_matches),
    )

    for priority in ("high", "medium", "low"):

        print(
            f"{priority.capitalize()} priority:",
            internal_counts[priority],
        )

    print("\nTOP 15 INTERNAL MATCHES")

    for match in internal_matches[:15]:
        print_match(match)

    flagged_ids = [
        record["id"]
        for record in reviewed
        if record["development_overlap"]
    ]

    print("\n" + "=" * 80)
    print("PREVIOUSLY FLAGGED OVERLAP QUESTIONS")
    print("=" * 80)

    for question_id in flagged_ids:

        print(f"\nTop matches for {question_id}")

        for match in top_matches_by_question[
            question_id
        ]:
            print_match(match)

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "audit_type": "semantic_question_overlap",
        "embedding_model": MODEL_NAME,
        "embedding_dimensions": int(
            reviewed_embeddings.shape[1]
        ),
        "device": str(model.device),
        "similarity_metric": "cosine_similarity",
        "normalized_embeddings": True,
        "thresholds": {
            "high": HIGH_THRESHOLD,
            "medium": MEDIUM_THRESHOLD,
            "low": LOW_THRESHOLD,
        },
        "top_matches_per_question": TOP_MATCHES,
        "datasets": metadata,
        "historical_datasets": HISTORICAL_DATASETS,
        "summary": {
            "reviewed_questions": len(reviewed),
            "historical_questions": len(historical),
            "cross_dataset_comparisons": int(
                cross_similarity.size
            ),
            "internal_comparisons": (
                internal_comparisons
            ),
            "cross_dataset_flagged_pairs": len(
                cross_matches
            ),
            "internal_flagged_pairs": len(
                internal_matches
            ),
            "cross_dataset_priority_counts": dict(
                cross_counts
            ),
            "internal_priority_counts": dict(
                internal_counts
            ),
            "previously_flagged_ids": flagged_ids,
        },
        "cross_dataset_matches": cross_matches,
        "internal_matches": internal_matches,
        "top_matches_by_question": (
            top_matches_by_question
        ),
        "limitations": [
            "Similarity thresholds are provisional.",
            "Semantic similarity does not prove equivalence.",
            "Related questions can have different answers.",
            "Low similarity does not guarantee independence.",
            "All candidate overlaps require manual assessment.",
            "Historical exposure is evaluated separately.",
        ],
    }

    temp_path = REPORT_PATH.with_suffix(".tmp")

    with temp_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temp_path.replace(REPORT_PATH)

    print("\n" + "=" * 80)
    print("SEMANTIC OVERLAP AUDIT COMPLETE")
    print("=" * 80)

    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
