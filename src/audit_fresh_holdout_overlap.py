
"""Screen fresh holdout candidates for semantic benchmark overlap."""

import json
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations

from audit_benchmark import (
    EVAL_DIR,
    load_datasets,
    normalize_question,
    file_hash,
)

from audit_semantic_overlap import (
    HIGH_THRESHOLD,
    MEDIUM_THRESHOLD,
    LOW_THRESHOLD,
    TOP_MATCHES,
    encode_questions,
    create_match,
    print_match,
)

from embedding_model import (
    MODEL_NAME,
    load_embedding_model,
)


CANDIDATE_PATH = (
    EVAL_DIR / "fresh_holdout_candidates.json"
)

REPORT_PATH = (
    EVAL_DIR / "fresh_holdout_overlap_report.json"
)


def load_candidates():

    with CANDIDATE_PATH.open(
        "r", encoding="utf-8-sig"
    ) as file:
        items = json.load(file)

    if not isinstance(items, list):
        raise ValueError("Expected a list of candidates.")

    records = []
    seen_ids = set()

    for item in items:

        question_id = item["id"]
        question = item["question"]

        if question_id in seen_ids:
            raise ValueError(
                f"Duplicate candidate ID: {question_id}"
            )

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Invalid question: {question_id}"
            )

        seen_ids.add(question_id)

        records.append({
            "id": question_id,
            "question": question,
            "normalized_question": normalize_question(
                question
            ),
            "category": item.get("category"),
            "dataset": "fresh_holdout_candidates",
            "candidate_selection": item.get(
                "candidate_selection"
            ),
        })

    return records


def load_historical_records():

    datasets, metadata = load_datasets()

    unique_records = {}

    for dataset_name, records in datasets.items():

        for record in records:

            key = (
                record["id"],
                record["normalized_question"],
            )

            if key not in unique_records:

                unique_records[key] = {
                    **record,
                    "dataset": dataset_name,
                    "dataset_memberships": [
                        dataset_name
                    ],
                }

            else:

                unique_records[key][
                    "dataset_memberships"
                ].append(dataset_name)

    return list(unique_records.values()), metadata


def summarize_matches(matches):

    counts = Counter(
        match["priority"]
        for match in matches
    )

    return {
        "high": counts["high"],
        "medium": counts["medium"],
        "low": counts["low"],
        "exact_matches": sum(
            match["exact_match"]
            for match in matches
        ),
    }


def main():

    print("=" * 80)
    print("SCHOLARAI 2.0 - FRESH HOLDOUT OVERLAP AUDIT")
    print("=" * 80)

    candidates = load_candidates()

    historical, metadata = load_historical_records()

    if not candidates or not historical:
        raise ValueError(
            "Candidate and historical datasets must not be empty."
        )

    print("\nFresh candidates:", len(candidates))
    print("Unique historical records:", len(historical))

    print("\nLOADING EMBEDDING MODEL")

    model = load_embedding_model()

    print("\nENCODING FRESH CANDIDATES")

    candidate_embeddings = encode_questions(
        model,
        candidates,
    )

    print("\nENCODING HISTORICAL QUESTIONS")

    historical_embeddings = encode_questions(
        model,
        historical,
    )

    # Normalized embeddings:
    # dot product equals cosine similarity.

    cross_similarity = (
        candidate_embeddings
        @ historical_embeddings.T
    )

    internal_similarity = (
        candidate_embeddings
        @ candidate_embeddings.T
    )

    cross_matches = []
    internal_matches = []
    top_matches_by_candidate = {}

    # Fresh candidates vs historical benchmarks.

    for i, candidate in enumerate(candidates):

        scores = cross_similarity[i]

        ranked_indices = sorted(
            range(len(historical)),
            key=lambda j: (-float(scores[j]), j),
        )

        top_matches = []

        for j in ranked_indices[:TOP_MATCHES]:

            match = create_match(
                candidate,
                historical[j],
                scores[j],
                "fresh_vs_historical",
            )

            match["historical_dataset_memberships"] = (
                historical[j]["dataset_memberships"]
            )

            top_matches.append(match)

        top_matches_by_candidate[
            candidate["id"]
        ] = top_matches

        for j, historical_record in enumerate(
            historical
        ):

            exact_match = (
                candidate["normalized_question"]
                == historical_record[
                    "normalized_question"
                ]
            )

            if scores[j] >= LOW_THRESHOLD or exact_match:

                match = create_match(
                    candidate,
                    historical_record,
                    scores[j],
                    "fresh_vs_historical",
                )

                match["historical_dataset_memberships"] = (
                    historical_record[
                        "dataset_memberships"
                    ]
                )

                cross_matches.append(match)

    # Unique pairs within the fresh candidate pool.

    for i, j in combinations(
        range(len(candidates)), 2
    ):

        score = internal_similarity[i, j]

        exact_match = (
            candidates[i]["normalized_question"]
            == candidates[j]["normalized_question"]
        )

        if score >= LOW_THRESHOLD or exact_match:

            internal_matches.append(
                create_match(
                    candidates[i],
                    candidates[j],
                    score,
                    "within_fresh_candidates",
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

    cross_summary = summarize_matches(
        cross_matches
    )

    internal_summary = summarize_matches(
        internal_matches
    )

    # Prioritize manual review of high/medium matches.

    priority_review_ids = set()

    for match in cross_matches:

        if (
            match["priority"] in ("high", "medium")
            or match["exact_match"]
        ):
            priority_review_ids.add(
                match["id_a"]
            )

    for match in internal_matches:

        if (
            match["priority"] in ("high", "medium")
            or match["exact_match"]
        ):
            priority_review_ids.update([
                match["id_a"],
                match["id_b"],
            ])

    print("\n" + "=" * 80)
    print("CROSS-DATASET SIMILARITY SUMMARY")
    print("=" * 80)

    print(
        "Total comparisons:",
        cross_similarity.size,
    )

    print("Flagged pairs:", len(cross_matches))

    for key, value in cross_summary.items():
        print(f"{key}: {value}")

    print("\nTOP 20 HISTORICAL MATCHES")

    for match in cross_matches[:20]:
        print_match(match)

    print("\n" + "=" * 80)
    print("INTERNAL SIMILARITY SUMMARY")
    print("=" * 80)

    internal_comparisons = (
        len(candidates)
        * (len(candidates) - 1)
        // 2
    )

    print(
        "Total unique comparisons:",
        internal_comparisons,
    )

    print(
        "Flagged pairs:",
        len(internal_matches),
    )

    for key, value in internal_summary.items():
        print(f"{key}: {value}")

    print("\nTOP 15 INTERNAL MATCHES")

    for match in internal_matches[:15]:
        print_match(match)

    print("\nPRIORITY REVIEW CANDIDATES")

    print(
        sorted(priority_review_ids)
    )

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "audit_type": "fresh_holdout_semantic_overlap",

        "status": "pending_manual_review",

        "embedding_model": MODEL_NAME,

        "embedding_dimensions": int(
            candidate_embeddings.shape[1]
        ),

        "device": str(model.device),

        "similarity_metric": "cosine_similarity",

        "normalized_embeddings": True,

        "thresholds": {
            "high": HIGH_THRESHOLD,
            "medium": MEDIUM_THRESHOLD,
            "low": LOW_THRESHOLD,
        },

        "candidate_file": CANDIDATE_PATH.name,

        "candidate_sha256": file_hash(
            CANDIDATE_PATH
        ),

        "historical_datasets": metadata,

        "summary": {
            "fresh_candidates": len(candidates),

            "unique_historical_records": len(
                historical
            ),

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

            "cross_dataset_priority_counts": (
                cross_summary
            ),

            "internal_priority_counts": (
                internal_summary
            ),

            "priority_review_candidate_ids": sorted(
                priority_review_ids
            ),
        },

        "cross_dataset_matches": cross_matches,

        "internal_matches": internal_matches,

        "top_matches_by_candidate": (
            top_matches_by_candidate
        ),

        "limitations": [
            "Similarity is a screening signal, not proof of duplication.",
            "Thresholds are provisional and require manual interpretation.",
            "Related questions can test different facts.",
            "Low similarity does not guarantee independence.",
            "All flagged pairs require assessment.",
            "This audit does not validate reference answers.",
            "No candidate is automatically rejected or accepted.",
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
    print("FRESH HOLDOUT SEMANTIC AUDIT COMPLETE")
    print("=" * 80)

    print("Report saved to:", REPORT_PATH)
    print("Status: Pending manual review")


if __name__ == "__main__":
    main()
