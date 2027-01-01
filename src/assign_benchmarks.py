
import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


ROOT_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT_DIR / "data" / "evaluation"

EXPOSURE_REPORT = (
    EVAL_DIR / "benchmark_exposure_report.json"
)

CONTAMINATION_REPORT = (
    EVAL_DIR / "contamination_reviews.json"
)

OUTPUT_PATH = (
    EVAL_DIR / "benchmark_assignment.json"
)


FRESH_HOLDOUT_TARGET = {
    "single_document": 16,
    "multi_document": 12,
    "hard_negative": 8,
    "out_of_domain": 4,
}


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def fingerprint(path):

    return {
        "filename": path.name,
        "sha256": file_hash(path),
    }


def describe_dataset(path):

    questions = load_json(path)

    if not isinstance(questions, list):

        raise ValueError(
            f"Expected question list: {path}"
        )

    ids = [
        question["id"]
        for question in questions
    ]

    if len(ids) != len(set(ids)):

        raise ValueError(
            f"Duplicate question IDs: {path}"
        )

    categories = Counter(
        question["category"]
        for question in questions
    )

    answerable = sum(
        question["answerable"]
        for question in questions
    )

    return {
        **fingerprint(path),
        "question_count": len(questions),
        "question_ids": sorted(ids),
        "category_counts": dict(categories),
        "answerable_count": answerable,
        "unanswerable_count": (
            len(questions) - answerable
        ),
    }


def verify_report_datasets(report):

    if not report.get("validation_passed"):

        raise ValueError(
            "Source report did not pass validation."
        )

    for name, metadata in report["datasets"].items():

        path = EVAL_DIR / metadata["filename"]

        if file_hash(path) != metadata["sha256"]:

            raise ValueError(
                f"Dataset fingerprint mismatch: {name}"
            )


def verify_contamination_sources(report):

    for name, metadata in report[
        "source_reports"
    ].items():

        path = EVAL_DIR / metadata["filename"]

        if file_hash(path) != metadata["sha256"]:

            raise ValueError(
                f"Audit source report changed: {name}"
            )


def main():

    print("=" * 80)
    print("SCHOLARAI 2.0 - BENCHMARK ASSIGNMENT")
    print("=" * 80)

    exposure = load_json(EXPOSURE_REPORT)

    contamination = load_json(
        CONTAMINATION_REPORT
    )

    verify_report_datasets(exposure)

    verify_report_datasets(contamination)

    verify_contamination_sources(
        contamination
    )

    print(
        "\nSource report and dataset fingerprints: PASSED"
    )

    development = describe_dataset(
        EVAL_DIR / "reviewed_questions.json"
    )

    regression = describe_dataset(
        EVAL_DIR / "final_holdout.json"
    )

    development_ids = set(
        development["question_ids"]
    )

    regression_ids = set(
        regression["question_ids"]
    )

    if development_ids & regression_ids:

        raise ValueError(
            "Development and regression IDs overlap."
        )

    ineligible_ids = set(
        exposure["reviewed_benchmark"][
            "ineligible_for_fresh_holdout_ids"
        ]
    )

    exposed_regression_ids = set(
        exposure["historical_holdout"][
            "historically_detected_ids"
        ]
    )

    duplicate_ids = set(
        contamination["summary"][
            "confirmed_duplicate_reviewed_ids"
        ]
    )

    if ineligible_ids != development_ids:

        raise ValueError(
            "Development exposure coverage mismatch."
        )

    if exposed_regression_ids != regression_ids:

        raise ValueError(
            "Regression exposure coverage mismatch."
        )

    if not duplicate_ids <= development_ids:

        raise ValueError(
            "Unexpected duplicate question IDs."
        )

    if exposure["reviewed_benchmark"][
        "potential_fresh_holdout_ids"
    ]:

        raise ValueError(
            "Unexpected existing holdout candidates."
        )

    print("Dataset assignment consistency: PASSED")

    development.update({
        "role": "development",
        "status": "assigned",
        "historically_detected_count": (
            exposure["reviewed_benchmark"][
                "historically_detected_count"
            ]
        ),
        "confirmed_duplicate_ids": sorted(
            duplicate_ids
        ),
        "fresh_holdout_eligible": False,
        "allowed_uses": [
            "retrieval_experimentation",
            "embedding_model_selection",
            "reranker_selection",
            "threshold_calibration",
            "ablation_studies",
            "failure_analysis",
            "development_performance_reporting",
        ],
    })

    regression.update({
        "role": "regression",
        "status": "assigned",
        "historically_detected_count": len(
            exposed_regression_ids
        ),
        "fresh_holdout_eligible": False,
        "allowed_uses": [
            "historical_baseline_comparison",
            "regression_detection",
            "version_comparison",
        ],
        "restrictions": [
            "Do not use as an unbiased final test.",
            "Do not routinely tune parameters on this dataset.",
            "Compare only equivalent question subsets "
            "and evaluation configurations.",
        ],
    })

    fresh_count = sum(
        FRESH_HOLDOUT_TARGET.values()
    )

    fresh_answerable = (
        FRESH_HOLDOUT_TARGET["single_document"]
        + FRESH_HOLDOUT_TARGET["multi_document"]
    )

    fresh_holdout = {
        "role": "fresh_holdout",
        "filename": "fresh_holdout.json",
        "status": "planned_not_created",
        "sha256": None,
        "target_question_count": fresh_count,
        "target_category_counts": (
            FRESH_HOLDOUT_TARGET
        ),
        "target_answerable_count": fresh_answerable,
        "target_unanswerable_count": (
            fresh_count - fresh_answerable
        ),
        "requirements": [
            "Use newly constructed questions.",
            "Screen against all historical question sets.",
            "Reject exact and semantic duplicates.",
            "Review substantive partial overlaps.",
            "Verify reference answers against corpus evidence.",
            "Validate negative questions against the corpus.",
            "Freeze dataset before system optimization.",
            "Do not run the system on the fresh holdout "
            "during development.",
            "Evaluate only after configuration freeze.",
        ],
        "allowed_uses_after_freeze": [
            "final_frozen_system_evaluation",
        ],
    }

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "manifest_version": 1,

        "source_reports": {
            "exposure": fingerprint(
                EXPOSURE_REPORT
            ),
            "contamination": fingerprint(
                CONTAMINATION_REPORT
            ),
        },

        "datasets": {
            "development": development,
            "regression": regression,
            "fresh_holdout": fresh_holdout,
        },

        "summary": {
            "development_questions": (
                development["question_count"]
            ),
            "regression_questions": (
                regression["question_count"]
            ),
            "existing_benchmark_entries": (
                len(development_ids)
                + len(regression_ids)
            ),
            "existing_fresh_holdout_candidates": 0,
            "fresh_holdout_target": fresh_count,
            "planned_total_entries": (
                len(development_ids)
                + len(regression_ids)
                + fresh_count
            ),
        },

        "limitations": [
            "Dataset assignment is based on conservative "
            "historical exposure policy.",
            "Historical exposure does not prove that "
            "every question influenced tuning.",
            "The fresh holdout has not yet been created.",
            "Developer-authored holdout questions are "
            "not equivalent to an independently "
            "administered blind test.",
            "The proposed holdout size is a practical "
            "engineering choice, not a statistically "
            "optimized sample size.",
            "Questions sharing papers or concepts may "
            "not be statistically independent.",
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
    print("BENCHMARK ASSIGNMENT SUMMARY")
    print("=" * 80)

    for dataset in (
        development,
        regression,
        fresh_holdout,
    ):

        print("\nRole:", dataset["role"])
        print("File:", dataset["filename"])
        print("Status:", dataset["status"])

        if dataset["status"] == "assigned":

            print(
                "Questions:",
                dataset["question_count"]
            )

            print(
                "Answerable:",
                dataset["answerable_count"]
            )

            print(
                "Unanswerable:",
                dataset["unanswerable_count"]
            )

            categories = dataset[
                "category_counts"
            ]

        else:

            print(
                "Target questions:",
                dataset["target_question_count"]
            )

            print(
                "Target answerable:",
                dataset["target_answerable_count"]
            )

            print(
                "Target unanswerable:",
                dataset["target_unanswerable_count"]
            )

            categories = dataset[
                "target_category_counts"
            ]

        print("Category distribution:")

        for category, count in sorted(
            categories.items()
        ):

            print(f"  {category}: {count}")

    print(
        "\nExisting benchmark entries:",
        report["summary"][
            "existing_benchmark_entries"
        ]
    )

    print("Existing fresh holdout candidates: 0")

    print(
        "Planned total benchmark entries:",
        report["summary"]["planned_total_entries"]
    )

    print("\nValidation passed: True")

    print("Manifest saved to:", OUTPUT_PATH)

    print(
        "Benchmark assignment completed successfully."
    )


if __name__ == "__main__":
    main()
