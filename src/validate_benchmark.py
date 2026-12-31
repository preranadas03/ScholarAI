
import argparse
import json
from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = ROOT_DIR / "data/evaluation/annotated_questions.json"
CHUNKS_PATH = ROOT_DIR / "data/processed/validated_chunks.json"
MANIFEST_PATH = ROOT_DIR / "data/corpus_manifest.json"

REPORT_PATH = (
    ROOT_DIR / "data/evaluation/benchmark_validation_report.json"
)


VALID_CATEGORIES = {
    "single_document",
    "multi_document",
    "hard_negative",
    "out_of_domain",
}


REQUIRED_FIELDS = {
    "id": str,
    "question": str,
    "category": str,
    "expected_sources": list,
    "answerable": bool,
    "expected_evidence": list,
    "reference_answer": str,
    "label_status": str,
    "annotation_notes": str,
    "development_overlap": bool,
}


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_question(question):
    return " ".join(question.casefold().split())


def validate_benchmark(questions, chunks, manifest):

    errors = []
    warnings = []

    chunk_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    valid_sources = {
        paper["filename"]
        for paper in manifest["papers"]
    }

    seen_ids = set()
    seen_questions = set()

    category_counts = Counter()
    label_counts = Counter()

    answerable_count = 0
    unanswerable_count = 0

    overlap_ids = []
    pending_review_ids = []

    for index, item in enumerate(questions):

        qid = item.get("id", f"row_{index}")

        # 1. Validate required fields and types
        invalid_fields = False

        for field, expected_type in REQUIRED_FIELDS.items():

            if field not in item:
                errors.append(f"{qid}: Missing field '{field}'")
                invalid_fields = True

            elif not isinstance(item[field], expected_type):
                errors.append(f"{qid}: Invalid type for '{field}'")
                invalid_fields = True

        if invalid_fields:
            continue

        question = normalize_question(item["question"])
        category = item["category"]
        sources = item["expected_sources"]
        evidence = item["expected_evidence"]
        answerable = item["answerable"]

        category_counts[category] += 1
        label_counts[item["label_status"]] += 1

        # 2. Check duplicate IDs and questions
        if qid in seen_ids:
            errors.append(f"{qid}: Duplicate question ID")

        if question in seen_questions:
            errors.append(f"{qid}: Duplicate question text")

        seen_ids.add(qid)
        seen_questions.add(question)

        # 3. Check empty text fields
        if not question:
            errors.append(f"{qid}: Empty question")

        if not item["reference_answer"].strip():
            errors.append(f"{qid}: Empty reference answer")

        # 4. Validate question category
        if category not in VALID_CATEGORIES:
            errors.append(f"{qid}: Invalid category '{category}'")

        # 5. Validate source and evidence list entries
        if not all(isinstance(s, str) for s in sources):
            errors.append(f"{qid}: Invalid source list entries")
            continue

        if not all(isinstance(e, str) for e in evidence):
            errors.append(f"{qid}: Invalid evidence list entries")
            continue

        # 6. Validate source references
        for source in sources:
            if source not in valid_sources:
                errors.append(
                    f"{qid}: Unknown source '{source}'"
                )

        # 7. Validate evidence references
        evidence_sources = set()

        for chunk_id in evidence:

            if chunk_id not in chunk_lookup:
                errors.append(
                    f"{qid}: Unknown evidence chunk '{chunk_id}'"
                )
                continue

            chunk_source = chunk_lookup[chunk_id]["source"]
            evidence_sources.add(chunk_source)

            if chunk_source not in sources:
                errors.append(
                    f"{qid}: Evidence source mismatch "
                    f"for '{chunk_id}'"
                )

        # 8. Validate answerability
        if answerable:

            answerable_count += 1

            if not sources:
                errors.append(
                    f"{qid}: Answerable question has no sources"
                )

            if not evidence:
                errors.append(
                    f"{qid}: Answerable question has no evidence"
                )

            missing_sources = set(sources) - evidence_sources

            if missing_sources:
                warnings.append(
                    f"{qid}: Expected sources without evidence: "
                    f"{sorted(missing_sources)}"
                )

        else:

            unanswerable_count += 1

            if evidence:
                warnings.append(
                    f"{qid}: Unanswerable question contains "
                    "evidence labels"
                )

        # 9. Validate category consistency
        if category == "single_document" and len(set(sources)) != 1:
            errors.append(
                f"{qid}: Single-document question must have one source"
            )

        if category == "multi_document" and len(set(sources)) < 2:
            errors.append(
                f"{qid}: Multi-document question requires "
                "at least two sources"
            )

        if category in {"hard_negative", "out_of_domain"} and answerable:
            errors.append(
                f"{qid}: Negative question marked answerable"
            )

        # 10. Check development overlap
        if item["development_overlap"]:
            overlap_ids.append(qid)

        # 11. Check annotation review status
        if "pending_review" in item["label_status"]:
            pending_review_ids.append(qid)

    report = {
        "summary": {
            "total_questions": len(questions),
            "total_chunks": len(chunks),
            "total_sources": len(valid_sources),
            "answerable_questions": answerable_count,
            "unanswerable_questions": unanswerable_count,
            "development_overlap_count": len(overlap_ids),
            "pending_review_count": len(pending_review_ids),
            "total_errors": len(errors),
            "total_warnings": len(warnings),
            "structural_validation_passed": len(errors) == 0,
        },
        "category_distribution": dict(category_counts),
        "label_status_distribution": dict(label_counts),
        "development_overlap_ids": overlap_ids,
        "pending_review_ids": pending_review_ids,
        "errors": errors,
        "warnings": warnings,
    }

    return report


def parse_args():

    parser = argparse.ArgumentParser(
        description="Validate a ScholarAI benchmark dataset."
    )

    parser.add_argument(
        "--questions",
        type=Path,
        default=QUESTIONS_PATH,
        help="Path to the benchmark questions JSON file."
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=CHUNKS_PATH,
        help="Path to the validated chunks JSON file."
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to the corpus manifest JSON file."
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path for the validation report."
    )

    return parser.parse_args()


def main():

    args = parse_args()

    questions_path = args.questions.resolve()
    chunks_path = args.chunks.resolve()
    manifest_path = args.manifest.resolve()

    # Determine report output path.
    # Preserve backward compatibility for the original benchmark.
    if args.report is not None:
        report_path = args.report.resolve()

    elif questions_path == QUESTIONS_PATH.resolve():
        report_path = REPORT_PATH

    else:
        report_path = questions_path.with_name(
            f"{questions_path.stem}_validation_report.json"
        )

    # Prevent accidental overwriting of input files.
    if report_path.resolve() in {
        questions_path,
        chunks_path,
        manifest_path,
    }:
        raise ValueError(
            "Report output path must not overwrite an input file."
        )

    print("=" * 60)
    print("SCHOLARAI 2.0 - BENCHMARK VALIDATION")
    print("=" * 60)

    print(f"\nQuestions file: {questions_path}")
    print(f"Chunks file:    {chunks_path}")
    print(f"Manifest file:  {manifest_path}")

    questions = load_json(questions_path)
    chunks = load_json(chunks_path)
    manifest = load_json(manifest_path)

    report = validate_benchmark(
        questions,
        chunks,
        manifest
    )

    # Record actual input paths for traceability.
    report["input_files"] = {
        "questions": str(questions_path),
        "chunks": str(chunks_path),
        "manifest": str(manifest_path),
    }

    print("\nVALIDATION SUMMARY")

    for key, value in report["summary"].items():
        print(f"{key.replace('_', ' ').title()}: {value}")

    print("\nCATEGORY DISTRIBUTION")

    for category, count in report["category_distribution"].items():
        print(f"{category}: {count}")

    print("\nANNOTATION STATUS")

    for status, count in report["label_status_distribution"].items():
        print(f"{status}: {count}")

    print("\nDEVELOPMENT OVERLAP")
    print(report["development_overlap_ids"])

    print("\nERRORS")

    for error in report["errors"]:
        print(f"- {error}")

    if not report["errors"]:
        print("No structural errors detected.")

    print("\nWARNINGS")

    for warning in report["warnings"]:
        print(f"- {warning}")

    if not report["warnings"]:
        print("No structural warnings detected.")

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nReport saved to: {report_path}")

    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
