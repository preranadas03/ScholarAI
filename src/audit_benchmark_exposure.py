
import json
import hashlib

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


ROOT_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT_DIR / "data" / "evaluation"

OUTPUT_PATH = (
    EVAL_DIR / "benchmark_exposure_report.json"
)

EXPERIMENT_FILES = [
    "candidate_depth_experiment.json",
    "candidate_analysis.json",
    "document_scoped_experiment.json",
    "expanded_retrieval_benchmark.json",
    "reranking_depth_experiment.json",
    "final_holdout_baseline_results.json",
    "final_holdout_enhanced_results.json",
]


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def normalize_text(text):

    return " ".join(
        text.casefold().split()
    )


def extract_question_ids(
    obj,
    known_ids,
    question_lookup,
    text_conflicts,
):

    found = set()

    if isinstance(obj, dict):

        for field in ("id", "question_id", "qid"):

            value = obj.get(field)

            if (
                isinstance(value, str)
                and value in known_ids
            ):

                found.add(value)

                question = obj.get("question")

                if isinstance(question, str):

                    expected = question_lookup[value]

                    if (
                        normalize_text(question)
                        != normalize_text(expected)
                    ):

                        text_conflicts.add(value)

        for key, value in obj.items():

            if (
                key in known_ids
                and isinstance(value, (dict, list))
            ):

                found.add(key)

            found.update(
                extract_question_ids(
                    value,
                    known_ids,
                    question_lookup,
                    text_conflicts,
                )
            )

    elif isinstance(obj, list):

        for item in obj:

            found.update(
                extract_question_ids(
                    item,
                    known_ids,
                    question_lookup,
                    text_conflicts,
                )
            )

    return found


def main():

    print("=" * 80)
    print("SCHOLARAI 2.0 - HISTORICAL BENCHMARK EXPOSURE AUDIT")
    print("=" * 80)

    reviewed_path = EVAL_DIR / "reviewed_questions.json"
    holdout_path = EVAL_DIR / "final_holdout.json"

    reviewed = load_json(reviewed_path)
    holdout = load_json(holdout_path)

    reviewed_ids = {
        question["id"]
        for question in reviewed
    }

    holdout_ids = {
        question["id"]
        for question in holdout
    }

    if len(reviewed_ids) != len(reviewed):

        raise ValueError(
            "Duplicate reviewed benchmark IDs."
        )

    if len(holdout_ids) != len(holdout):

        raise ValueError(
            "Duplicate historical holdout IDs."
        )

    if reviewed_ids & holdout_ids:

        raise ValueError(
            "Benchmark question IDs overlap."
        )

    known_ids = reviewed_ids | holdout_ids

    question_lookup = {
        question["id"]: question["question"]
        for question in reviewed + holdout
    }

    all_reviewed_exposed = set()
    all_holdout_exposed = set()
    all_text_conflicts = set()

    experiment_reports = []

    for filename in EXPERIMENT_FILES:

        path = EVAL_DIR / filename

        if not path.exists():

            raise FileNotFoundError(
                f"Missing historical experiment: {path}"
            )

        data = load_json(path)

        text_conflicts = set()

        detected_ids = extract_question_ids(
            data,
            known_ids,
            question_lookup,
            text_conflicts,
        )

        reviewed_matches = (
            detected_ids & reviewed_ids
        )

        holdout_matches = (
            detected_ids & holdout_ids
        )

        all_reviewed_exposed.update(
            reviewed_matches
        )

        all_holdout_exposed.update(
            holdout_matches
        )

        all_text_conflicts.update(
            text_conflicts
        )

        record = {
            "filename": filename,
            "sha256": file_hash(path),
            "detected_question_count": len(
                detected_ids
            ),
            "reviewed_question_count": len(
                reviewed_matches
            ),
            "historical_holdout_count": len(
                holdout_matches
            ),
            "reviewed_question_ids": sorted(
                reviewed_matches
            ),
            "historical_holdout_ids": sorted(
                holdout_matches
            ),
            "question_text_conflicts": sorted(
                text_conflicts
            ),
        }

        if filename == "expanded_retrieval_benchmark.json":

            record["experiment_metadata"] = {
                "evaluation_questions": data.get(
                    "evaluation_questions"
                ),
                "excluded_questions": data.get(
                    "excluded_questions"
                ),
                "complete": data.get("complete"),
                "label_status": data.get(
                    "label_status"
                ),
                "k_values": data.get("k_values"),
                "engines": list(
                    data.get("engines", {})
                ),
            }

        experiment_reports.append(record)

        print("\n" + filename)
        print("-" * 70)

        print(
            "Reviewed IDs detected:",
            len(reviewed_matches)
        )

        print(
            "Historical holdout IDs detected:",
            len(holdout_matches)
        )

        print(
            "Question text conflicts:",
            sorted(text_conflicts)
        )

    flagged_ids = {
        question["id"]
        for question in reviewed
        if question.get(
            "development_overlap", False
        )
    }

    ineligible_reviewed_ids = (
        all_reviewed_exposed | flagged_ids
    )

    remaining_candidates = (
        reviewed_ids - ineligible_reviewed_ids
    )

    reviewed_categories = Counter(
        question["category"]
        for question in reviewed
    )

    holdout_categories = Counter(
        question["category"]
        for question in holdout
    )

    if all_text_conflicts:

        raise ValueError(
            "Historical question text conflicts detected: "
            f"{sorted(all_text_conflicts)}"
        )

    # Validate the findings from our earlier audit.

    if len(all_reviewed_exposed) != 58:

        raise ValueError(
            "Unexpected reviewed exposure count."
        )

    if reviewed_ids - all_reviewed_exposed != {
        "I005", "I056"
    }:

        raise ValueError(
            "Unexpected undetected reviewed IDs."
        )

    if all_holdout_exposed != holdout_ids:

        raise ValueError(
            "Historical holdout exposure mismatch."
        )

    if flagged_ids != {"I005", "I056"}:

        raise ValueError(
            "Unexpected development overlap flags."
        )

    if remaining_candidates:

        raise ValueError(
            "Unexpected fresh holdout candidates."
        )

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "audit_type": (
            "historical_benchmark_evaluation_exposure"
        ),

        "datasets": {
            "reviewed": {
                "filename": reviewed_path.name,
                "sha256": file_hash(reviewed_path),
                "question_count": len(reviewed),
                "category_counts": dict(
                    reviewed_categories
                ),
            },
            "historical_holdout": {
                "filename": holdout_path.name,
                "sha256": file_hash(holdout_path),
                "question_count": len(holdout),
                "category_counts": dict(
                    holdout_categories
                ),
            },
        },

        "experiments": experiment_reports,

        "reviewed_benchmark": {
            "total_questions": len(reviewed_ids),
            "historically_detected_count": len(
                all_reviewed_exposed
            ),
            "historically_detected_ids": sorted(
                all_reviewed_exposed
            ),
            "historical_exposure_percent": round(
                100 * len(all_reviewed_exposed)
                / len(reviewed_ids),
                4,
            ),
            "previously_flagged_overlap_ids": sorted(
                flagged_ids
            ),
            "ineligible_for_fresh_holdout_ids": sorted(
                ineligible_reviewed_ids
            ),
            "potential_fresh_holdout_ids": sorted(
                remaining_candidates
            ),
            "recommended_role": "development",
        },

        "historical_holdout": {
            "total_questions": len(holdout_ids),
            "historically_detected_count": len(
                all_holdout_exposed
            ),
            "historically_detected_ids": sorted(
                all_holdout_exposed
            ),
            "historical_exposure_percent": round(
                100 * len(all_holdout_exposed)
                / len(holdout_ids),
                4,
            ),
            "recommended_role": "regression",
        },

        "question_text_conflicts": sorted(
            all_text_conflicts
        ),

        "exposure_policy": (
            "Conservatively treat detected historical "
            "question IDs and previously flagged overlaps "
            "as ineligible for fresh holdout evaluation."
        ),

        "limitations": [
            "Historical exposure is inferred from "
            "question IDs in selected experiment artifacts.",
            "ID detection does not establish that every "
            "question influenced a tuning decision.",
            "Question text is checked only where present "
            "alongside a detected ID.",
            "Zero detected IDs does not prove absence "
            "of historical exposure.",
            "Experiments without matching IDs may use "
            "other benchmark datasets.",
            "This is not an exhaustive audit of all "
            "historical development activity.",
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
    print("HISTORICAL EXPOSURE SUMMARY")
    print("=" * 80)

    print(
        "Reviewed benchmark size:",
        len(reviewed_ids)
    )

    print(
        "Historically detected reviewed questions:",
        len(all_reviewed_exposed)
    )

    print(
        "Previously flagged overlap IDs:",
        sorted(flagged_ids)
    )

    print(
        "Reviewed questions ineligible for fresh holdout:",
        len(ineligible_reviewed_ids)
    )

    print(
        "Potential fresh holdout candidates:",
        sorted(remaining_candidates)
    )

    print(
        "\nHistorical holdout size:",
        len(holdout_ids)
    )

    print(
        "Historically detected holdout questions:",
        len(all_holdout_exposed)
    )

    print(
        "Question text conflicts:",
        sorted(all_text_conflicts)
    )

    print("\nRecommended dataset roles:")
    print("reviewed_questions.json: development")
    print("final_holdout.json: regression")

    print("\nValidation passed: True")

    print("Report saved to:", OUTPUT_PATH)

    print(
        "Historical exposure audit completed successfully."
    )


if __name__ == "__main__":
    main()
