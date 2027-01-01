
import json
import hashlib
import random

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


ROOT_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT_DIR / "data" / "evaluation"

SEMANTIC_REPORT = (
    EVAL_DIR / "benchmark_semantic_overlap_report.json"
)

EXACT_REPORT = (
    EVAL_DIR / "benchmark_overlap_report.json"
)

OUTPUT_PATH = (
    EVAL_DIR / "contamination_reviews.json"
)

SEED = 42


# Classification abbreviations:
# E = exact_duplicate
# S = semantic_duplicate
# P = partial_overlap
# D = related_distinct

LABELS = {
    "E": "exact_duplicate",
    "S": "semantic_duplicate",
    "P": "partial_overlap",
    "D": "related_distinct",
}


# All high and medium-priority cross-dataset pairs.

CROSS_REVIEW = {
    ("I056", "A14"): "E",
    ("I005", "A08"): "S",
    ("I013", "Q02"): "D",
    ("I028", "F005"): "D",

    ("I031", "Q02"): "P",
    ("I034", "F010"): "D",
    ("I007", "Q14"): "D",
    ("I054", "A25"): "D",
    ("I004", "A05"): "D",
    ("I052", "A24"): "D",
    ("I036", "F016"): "D",
    ("I034", "Q17"): "D",
    ("I016", "Q04"): "P",
    ("I039", "F014"): "P",
    ("I026", "F014"): "D",
    ("I022", "F007"): "D",
    ("I040", "Q10"): "P",
    ("I007", "Q18"): "P",
    ("I007", "Q13"): "P",
    ("I040", "Q12"): "D",

    ("I007", "A23"): "D",
    ("I040", "A07"): "D",
    ("I003", "Q06"): "D",
    ("I040", "F005"): "D",
    ("I034", "Q04"): "P",
    ("I001", "A02"): "D",
    ("I023", "F014"): "P",
    ("I032", "F011"): "P",
    ("I005", "Q12"): "D",
    ("I042", "Q18"): "D",
    ("I051", "A22"): "D",
}


# All medium-priority internal pairs.

INTERNAL_REVIEW = {
    ("I016", "I034"): "P",
    ("I014", "I015"): "P",
    ("I030", "I043"): "P",
    ("I013", "I031"): "D",
    ("I013", "I032"): "P",
    ("I010", "I011"): "D",
    ("I025", "I026"): "P",
    ("I012", "I032"): "P",
    ("I030", "I045"): "P",
    ("I043", "I045"): "P",
    ("I043", "I044"): "D",
    ("I001", "I031"): "D",
    ("I012", "I013"): "D",
    ("I028", "I040"): "P",
    ("I023", "I038"): "P",
}


# Reproducibly sampled low-priority cross-dataset pairs.

LOW_CROSS_REVIEW = {
    ("I045", "A16"): "D",
    ("I010", "Q07"): "D",
    ("I003", "F002"): "D",
    ("I025", "F009"): "D",
    ("I023", "A05"): "D",

    ("I018", "F016"): "D",
    ("I010", "F011"): "P",
    ("I007", "Q15"): "D",
    ("I052", "F006"): "D",
    ("I041", "F008"): "D",
}


# Reproducibly sampled low-priority internal pairs.

LOW_INTERNAL_REVIEW = {
    ("I003", "I020"): "D",
    ("I037", "I044"): "D",
    ("I028", "I043"): "D",
    ("I001", "I033"): "D",
    ("I001", "I032"): "D",

    ("I003", "I035"): "D",
    ("I014", "I030"): "D",
    ("I014", "I036"): "P",
    ("I040", "I042"): "D",
    ("I052", "I054"): "D",
}


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def pair_key(match):

    return (
        match["id_a"],
        match["id_b"],
    )


def build_index(matches):

    index = {}

    for match in matches:

        key = pair_key(match)

        if key in index:
            raise ValueError(
                f"Duplicate pair in audit report: {key}"
            )

        index[key] = match

    return index


def verify_dataset_hashes(report):

    for name, metadata in report["datasets"].items():

        path = EVAL_DIR / metadata["filename"]

        actual_hash = file_hash(path)

        if actual_hash != metadata["sha256"]:

            raise ValueError(
                f"Dataset changed since audit: {name}"
            )


def verify_priority_coverage(
    index,
    decisions,
    priorities,
    group_name,
):

    expected = {
        key
        for key, match in index.items()
        if match["priority"] in priorities
    }

    actual = set(decisions)

    if expected != actual:

        raise ValueError(
            f"{group_name} coverage mismatch.\n"
            f"Missing: {sorted(expected - actual)}\n"
            f"Unexpected: {sorted(actual - expected)}"
        )


def reproduce_low_priority_sample(
    cross_matches,
    internal_matches,
):

    rng = random.Random(SEED)

    samples = {}

    groups = [
        ("cross_dataset", cross_matches),
        ("within_reviewed", internal_matches),
    ]

    ranges = [
        (0.70, 0.75),
        (0.75, 0.80),
    ]

    for group_name, matches in groups:

        sampled_keys = set()

        for lower, upper in ranges:

            candidates = [
                match for match in matches
                if match["priority"] == "low"
                and lower <= match[
                    "cosine_similarity"
                ] < upper
            ]

            candidates.sort(
                key=lambda match: (
                    match["dataset_a"],
                    match["id_a"],
                    match["dataset_b"],
                    match["id_b"],
                )
            )

            sample = rng.sample(
                candidates,
                min(5, len(candidates))
            )

            sampled_keys.update(
                pair_key(match)
                for match in sample
            )

        samples[group_name] = sampled_keys

    return samples


def create_review_records(
    index,
    decisions,
    review_group,
):

    records = []

    for key, label in decisions.items():

        if key not in index:

            raise ValueError(
                f"Reviewed pair missing from report: {key}"
            )

        if label not in LABELS:

            raise ValueError(
                f"Invalid classification: {label}"
            )

        match = index[key]

        classification = LABELS[label]

        if (
            classification == "exact_duplicate"
            and not match["exact_match"]
        ):

            raise ValueError(
                f"Exact duplicate mismatch: {key}"
            )

        if (
            match["exact_match"]
            and classification != "exact_duplicate"
        ):

            raise ValueError(
                f"Exact match incorrectly classified: {key}"
            )

        records.append({
            **match,
            "classification": classification,
            "review_group": review_group,
            "review_method": (
                "ai_assisted_question_intent_assessment"
            ),
        })

    return records


def main():

    print("=" * 80)
    print("SCHOLARAI 2.0 - CONTAMINATION AUDIT FINALIZATION")
    print("=" * 80)

    semantic_report = load_json(SEMANTIC_REPORT)
    exact_report = load_json(EXACT_REPORT)

    # Ensure the underlying datasets have not changed.

    verify_dataset_hashes(semantic_report)
    verify_dataset_hashes(exact_report)

    print("\nDataset fingerprint verification: PASSED")

    cross_matches = semantic_report[
        "cross_dataset_matches"
    ]

    internal_matches = semantic_report[
        "internal_matches"
    ]

    cross_index = build_index(cross_matches)
    internal_index = build_index(internal_matches)

    # Verify complete high and medium-priority coverage.

    verify_priority_coverage(
        cross_index,
        CROSS_REVIEW,
        {"high", "medium"},
        "Cross-dataset",
    )

    verify_priority_coverage(
        internal_index,
        INTERNAL_REVIEW,
        {"high", "medium"},
        "Internal",
    )

    print("High/medium-priority coverage: PASSED")

    # Reproduce the original stratified sample.

    samples = reproduce_low_priority_sample(
        cross_matches,
        internal_matches,
    )

    if samples["cross_dataset"] != set(
        LOW_CROSS_REVIEW
    ):

        raise ValueError(
            "Cross-dataset sample mismatch."
        )

    if samples["within_reviewed"] != set(
        LOW_INTERNAL_REVIEW
    ):

        raise ValueError(
            "Internal sample mismatch."
        )

    print("Low-priority sample reproducibility: PASSED")

    records = []

    records.extend(
        create_review_records(
            cross_index,
            CROSS_REVIEW,
            "cross_high_medium",
        )
    )

    records.extend(
        create_review_records(
            internal_index,
            INTERNAL_REVIEW,
            "internal_high_medium",
        )
    )

    records.extend(
        create_review_records(
            cross_index,
            LOW_CROSS_REVIEW,
            "cross_low_sample",
        )
    )

    records.extend(
        create_review_records(
            internal_index,
            LOW_INTERNAL_REVIEW,
            "internal_low_sample",
        )
    )

    unique_pairs = {
        (
            record["dataset_a"],
            record["id_a"],
            record["dataset_b"],
            record["id_b"],
        )
        for record in records
    }

    if len(unique_pairs) != len(records):

        raise ValueError(
            "Duplicate review records detected."
        )

    counts = Counter(
        record["classification"]
        for record in records
    )

    expected_counts = {
        "exact_duplicate": 1,
        "semantic_duplicate": 1,
        "partial_overlap": 21,
        "related_distinct": 43,
    }

    if dict(counts) != expected_counts:

        raise ValueError(
            f"Classification count mismatch: {counts}"
        )

    duplicates = [
        record for record in records
        if record["classification"] in {
            "exact_duplicate",
            "semantic_duplicate",
        }
    ]

    duplicate_reviewed_ids = sorted({
        record["id_a"]
        for record in duplicates
    })

    if duplicate_reviewed_ids != [
        "I005",
        "I056",
    ]:

        raise ValueError(
            "Unexpected duplicate question IDs."
        )

    exact_duplicate_ids = sorted({
        record["id_a"]
        for record in records
        if record["classification"]
        == "exact_duplicate"
    })

    expected_exact_ids = sorted(
        exact_report[
            "reviewed_benchmark_summary"
        ]["exact_overlap_ids"]
    )

    if exact_duplicate_ids != expected_exact_ids:

        raise ValueError(
            "Exact and semantic review reports disagree."
        )

    total_flagged = (
        len(cross_matches)
        + len(internal_matches)
    )

    priority_counts = Counter(
        record["priority"]
        for record in records
    )

    group_counts = Counter(
        record["review_group"]
        for record in records
    )

    print("Pair-level review validation: PASSED")

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "audit_type": (
            "targeted_benchmark_contamination_review"
        ),

        "review_method": (
            "AI-assisted assessment of question intent"
        ),

        "independent_human_validation": False,

        "source_reports": {
            "exact": {
                "filename": EXACT_REPORT.name,
                "sha256": file_hash(EXACT_REPORT),
            },
            "semantic": {
                "filename": SEMANTIC_REPORT.name,
                "sha256": file_hash(SEMANTIC_REPORT),
            },
        },

        "datasets": semantic_report["datasets"],

        "sampling": {
            "seed": SEED,
            "similarity_ranges": [
                [0.70, 0.75],
                [0.75, 0.80],
            ],
            "pairs_per_stratum": 5,
            "strata": 4,
            "sampled_pairs": 20,
            "sample_reproduced": True,
        },

        "summary": {
            "total_flagged_pairs": total_flagged,
            "reviewed_pairs": len(records),
            "unreviewed_flagged_pairs": (
                total_flagged - len(records)
            ),
            "review_coverage_percent": round(
                100 * len(records) / total_flagged,
                4
            ),
            "classification_counts": dict(counts),
            "priority_counts": dict(priority_counts),
            "review_group_counts": dict(group_counts),
            "confirmed_duplicate_reviewed_ids": (
                duplicate_reviewed_ids
            ),
        },

        "holdout_screening_policy": {
            "exact_duplicate": "exclude",
            "semantic_duplicate": "exclude",
            "partial_overlap": (
                "manual_review_rewrite_or_exclude"
            ),
            "related_distinct": (
                "eligible_subject_to_other_checks"
            ),
            "historical_evaluation_exposure": "exclude",
            "high_priority_threshold": 0.90,
            "mandatory_review_threshold": 0.80,
            "secondary_screening_threshold": 0.70,
        },

        "reviews": records,

        "limitations": [
            "Classifications are AI-assisted judgments.",
            "Independent human validation was not performed.",
            "Question intent was assessed rather than "
            "exhaustive reference-answer equivalence.",
            "Similarity thresholds are provisional.",
            "Low-priority review was sampled.",
            "Unreviewed pairs may contain additional overlaps.",
            "Low similarity does not guarantee independence.",
            "Historical exposure is assessed separately.",
        ],

        "validation_passed": True,
    }

    temp_path = OUTPUT_PATH.with_suffix(".tmp")

    with temp_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temp_path.replace(OUTPUT_PATH)

    print("\n" + "=" * 80)
    print("FINAL CONTAMINATION REVIEW SUMMARY")
    print("=" * 80)

    print("Total flagged pairs:", total_flagged)
    print("Reviewed pairs:", len(records))

    print(
        "Unreviewed flagged pairs:",
        total_flagged - len(records)
    )

    print(
        "Review coverage:",
        f"{100 * len(records) / total_flagged:.2f}%"
    )

    print("\nCLASSIFICATION COUNTS")

    for label in LABELS.values():
        print(f"{label}: {counts[label]}")

    print("\nPRIORITY COUNTS")

    for priority in ("high", "medium", "low"):
        print(
            f"{priority}: "
            f"{priority_counts[priority]}"
        )

    print(
        "\nConfirmed duplicate reviewed IDs:",
        duplicate_reviewed_ids
    )

    print("Validation passed: True")

    print("\nReport saved to:", OUTPUT_PATH)

    print(
        "Contamination audit finalized successfully."
    )


if __name__ == "__main__":
    main()
