
import json
import re
import hashlib
import unicodedata

from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
from itertools import combinations


ROOT_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT_DIR / "data" / "evaluation"

REPORT_PATH = EVAL_DIR / "benchmark_overlap_report.json"


DATASETS = {
    "development_original": "questions.json",
    "abstention": "abstention_questions.json",
    "independent": "independent_questions.json",
    "annotated": "annotated_questions.json",
    "reviewed": "reviewed_questions.json",
    "historical_holdout": "final_holdout.json",
}


# These datasets represent successive versions of the same benchmark.
LINEAGE_GROUP = {
    "independent",
    "annotated",
    "reviewed",
}


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_question(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()

    # Normalize common typographic variants.
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")

    # Remove terminal question punctuation.
    text = re.sub(r"[?!.]+$", "", text.strip())

    # Normalize whitespace.
    text = " ".join(text.split())

    return text


def load_datasets():

    datasets = {}
    metadata = {}

    for name, filename in DATASETS.items():

        path = EVAL_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing benchmark dataset: {path}"
            )

        questions = load_json(path)

        if not isinstance(questions, list):
            raise ValueError(
                f"{filename}: Expected a list of questions."
            )

        records = []
        seen_ids = set()

        for index, item in enumerate(questions):

            if not isinstance(item, dict):
                raise ValueError(
                    f"{filename}: Invalid record at index {index}."
                )

            question_id = item.get("id")
            question = item.get("question")

            if not isinstance(question_id, str):
                raise ValueError(
                    f"{filename}: Missing or invalid question ID."
                )

            if not isinstance(question, str) or not question.strip():
                raise ValueError(
                    f"{filename}: Invalid question for {question_id}."
                )

            if question_id in seen_ids:
                raise ValueError(
                    f"{filename}: Duplicate ID {question_id}."
                )

            seen_ids.add(question_id)

            records.append({
                "id": question_id,
                "question": question,
                "normalized_question": normalize_question(question),
                "category": item.get("category"),
                "development_overlap": item.get(
                    "development_overlap", False
                ),
            })

        datasets[name] = records

        metadata[name] = {
            "filename": filename,
            "question_count": len(records),
            "sha256": file_hash(path),
        }

    return datasets, metadata


def build_question_index(records):

    index = defaultdict(list)

    for record in records:
        index[record["normalized_question"]].append(record)

    return index


def compare_datasets(name_a, records_a, name_b, records_b):

    index_a = build_question_index(records_a)
    index_b = build_question_index(records_b)

    shared_questions = set(index_a) & set(index_b)

    matches = []

    for question in sorted(shared_questions):

        for record_a in index_a[question]:
            for record_b in index_b[question]:

                matches.append({
                    "dataset_a": name_a,
                    "id_a": record_a["id"],
                    "question_a": record_a["question"],
                    "dataset_b": name_b,
                    "id_b": record_b["id"],
                    "question_b": record_b["question"],
                    "match_type": "normalized_exact",
                })

    return matches


def check_lineage(datasets):

    results = []

    for name_a, name_b in combinations(
        sorted(LINEAGE_GROUP), 2
    ):

        records_a = {
            q["id"]: q for q in datasets[name_a]
        }

        records_b = {
            q["id"]: q for q in datasets[name_b]
        }

        shared_ids = set(records_a) & set(records_b)

        identical_questions = []
        changed_questions = []

        for question_id in sorted(shared_ids):

            question_a = records_a[question_id]["question"]
            question_b = records_b[question_id]["question"]

            if question_a == question_b:
                identical_questions.append(question_id)

            else:
                changed_questions.append({
                    "id": question_id,
                    "question_a": question_a,
                    "question_b": question_b,
                })

        results.append({
            "dataset_a": name_a,
            "dataset_b": name_b,
            "shared_ids": len(shared_ids),
            "identical_question_count": len(
                identical_questions
            ),
            "changed_question_count": len(
                changed_questions
            ),
            "changed_questions": changed_questions,
            "only_in_a": sorted(
                set(records_a) - set(records_b)
            ),
            "only_in_b": sorted(
                set(records_b) - set(records_a)
            ),
        })

    return results


def main():

    print("=" * 80)
    print("SCHOLARAI 2.0 - EXACT BENCHMARK OVERLAP AUDIT")
    print("=" * 80)

    datasets, metadata = load_datasets()

    print("\nDATASET INVENTORY")

    for name, info in metadata.items():
        print(
            f"{name}: "
            f"{info['question_count']} questions"
        )

    # Verify benchmark lineage separately.
    lineage_results = check_lineage(datasets)

    print("\nBENCHMARK LINEAGE")

    for result in lineage_results:

        print(
            f"{result['dataset_a']} vs "
            f"{result['dataset_b']}: "
            f"{result['identical_question_count']} identical, "
            f"{result['changed_question_count']} changed"
        )

    pairwise_results = []
    all_matches = []

    print("\nPAIRWISE EXACT OVERLAPS")

    for name_a, name_b in combinations(datasets, 2):

        # Avoid counting expected lineage as contamination.
        if name_a in LINEAGE_GROUP and name_b in LINEAGE_GROUP:
            continue

        matches = compare_datasets(
            name_a,
            datasets[name_a],
            name_b,
            datasets[name_b],
        )

        pairwise_results.append({
            "dataset_a": name_a,
            "dataset_b": name_b,
            "match_count": len(matches),
        })

        all_matches.extend(matches)

        print(
            f"{name_a} vs {name_b}: "
            f"{len(matches)} matches"
        )

    # Focus on reviewed benchmark overlaps with external datasets.
    reviewed_matches = []

    for match in all_matches:

        if "reviewed" in {
            match["dataset_a"],
            match["dataset_b"],
        }:
            reviewed_matches.append(match)

    reviewed_overlap_ids = set()

    print("\nREVIEWED BENCHMARK EXACT MATCHES")

    for match in reviewed_matches:

        if match["dataset_a"] == "reviewed":
            reviewed_id = match["id_a"]
        else:
            reviewed_id = match["id_b"]

        reviewed_overlap_ids.add(reviewed_id)

        print("-" * 70)

        print(
            f"{match['dataset_a']} "
            f"[{match['id_a']}]"
        )

        print(match["question_a"])

        print(
            f"{match['dataset_b']} "
            f"[{match['id_b']}]"
        )

        print(match["question_b"])

    flagged_ids = {
        q["id"]
        for q in datasets["reviewed"]
        if q["development_overlap"]
    }

    newly_detected = reviewed_overlap_ids - flagged_ids

    flagged_without_exact_match = (
        flagged_ids - reviewed_overlap_ids
    )

    print("\n" + "=" * 80)
    print("AUDIT SUMMARY")
    print("=" * 80)

    print("Reviewed benchmark size:", len(datasets["reviewed"]))

    print(
        "Reviewed questions with exact overlaps:",
        len(reviewed_overlap_ids)
    )

    print(
        "Exact overlap IDs:",
        sorted(reviewed_overlap_ids)
    )

    print(
        "Previously flagged IDs:",
        sorted(flagged_ids)
    )

    print(
        "New exact overlap IDs:",
        sorted(newly_detected)
    )

    print(
        "Flagged IDs without exact matches:",
        sorted(flagged_without_exact_match)
    )

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "audit_type": "normalized_exact_question_overlap",
        "datasets": metadata,
        "lineage_results": lineage_results,
        "pairwise_results": pairwise_results,
        "exact_matches": all_matches,
        "reviewed_benchmark_summary": {
            "total_questions": len(datasets["reviewed"]),
            "exact_overlap_count": len(reviewed_overlap_ids),
            "exact_overlap_ids": sorted(reviewed_overlap_ids),
            "previously_flagged_ids": sorted(flagged_ids),
            "new_exact_overlap_ids": sorted(newly_detected),
            "flagged_without_exact_match": sorted(
                flagged_without_exact_match
            ),
        },
        "limitations": [
            "Exact matching does not detect paraphrases.",
            "Historical evaluation exposure is a separate issue.",
            "Lineage datasets are not treated as independent datasets.",
            "Matching question text does not establish identical labels.",
        ],
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = REPORT_PATH.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    temp_path.replace(REPORT_PATH)

    print(f"\nReport saved to: {REPORT_PATH}")
    print("Exact overlap audit completed successfully.")


if __name__ == "__main__":
    main()
