
import json
import hashlib
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from copy import deepcopy


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "data" / "evaluation"

QUESTIONS_PATH = EVALUATION_DIR / "annotated_questions.json"
REVIEWS_PATH = EVALUATION_DIR / "annotation_reviews.json"
CHUNKS_PATH = ROOT / "data" / "processed" / "validated_chunks.json"

OUTPUT_PATH = EVALUATION_DIR / "reviewed_questions.json"
REPORT_PATH = EVALUATION_DIR / "benchmark_finalization_report.json"


# Explicit corrections identified during annotation review.
CORRECTIONS = {
    "I023": {
        "add_evidence": ["realm.pdf_p4_c3"],
        "reason": (
            "Establishes joint optimization of the retriever "
            "and knowledge-augmented encoder."
        ),
    },
    "I044": {
        "add_evidence": ["awq.pdf_p1_c2"],
        "reason": (
            "Explicitly establishes AWQ's equivalent "
            "transformation for salient weight channels."
        ),
    },
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    temp_path = path.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    temp_path.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_evidence(question, chunk_index):
    question_id = question["id"]
    evidence = question["expected_evidence"]
    sources = set(question["expected_sources"])

    require(
        len(evidence) == len(set(evidence)),
        f"{question_id}: Duplicate evidence IDs."
    )

    if not question["answerable"]:
        require(
            not evidence and not sources,
            f"{question_id}: Negative question contains positive evidence."
        )
        return

    require(
        bool(evidence) and bool(sources),
        f"{question_id}: Missing positive evidence or sources."
    )

    evidence_sources = set()

    for chunk_id in evidence:
        require(
            chunk_id in chunk_index,
            f"{question_id}: Unknown evidence chunk {chunk_id}."
        )

        source = chunk_index[chunk_id]["source"]

        require(
            source in sources,
            f"{question_id}: Evidence source mismatch: {chunk_id}."
        )

        evidence_sources.add(source)

    require(
        evidence_sources == sources,
        f"{question_id}: Not all expected sources have evidence."
    )


def main():
    print("=" * 80)
    print("BENCHMARK FINALIZATION")
    print("=" * 80)

    questions = load_json(QUESTIONS_PATH)
    reviews = load_json(REVIEWS_PATH)
    chunks = load_json(CHUNKS_PATH)

    require(isinstance(questions, list), "Invalid questions format.")
    require(isinstance(reviews, dict), "Invalid reviews format.")
    require(isinstance(chunks, list), "Invalid chunks format.")

    question_ids = [q["id"] for q in questions]
    chunk_index = {c["chunk_id"]: c for c in chunks}

    require(
        len(question_ids) == len(set(question_ids)),
        "Duplicate question IDs detected."
    )

    require(
        len(chunk_index) == len(chunks),
        "Duplicate chunk IDs detected."
    )

    require(
        set(question_ids) == set(reviews),
        "Review IDs do not exactly match benchmark question IDs."
    )

    pending_corrections = {
        question_id
        for question_id, review in reviews.items()
        if review["decision"] == "needs_correction"
    }

    require(
        pending_corrections == set(CORRECTIONS),
        "Pending reviews do not match the defined corrections."
    )

    finalized_questions = []
    applied_corrections = []

    for original in questions:
        question = deepcopy(original)
        question_id = question["id"]
        review = reviews[question_id]
        decision = review["decision"]

        require(
            review["question_id"] == question_id,
            f"{question_id}: Review ID mismatch."
        )

        require(
            decision in {"approved", "needs_correction"},
            f"{question_id}: Unresolved review decision: {decision}."
        )

        if decision == "needs_correction":
            correction = CORRECTIONS[question_id]
            evidence_before = list(question["expected_evidence"])

            for chunk_id in correction["add_evidence"]:
                require(
                    chunk_id not in question["expected_evidence"],
                    f"{question_id}: Correction already present."
                )

                question["expected_evidence"].append(chunk_id)

            applied_corrections.append({
                "question_id": question_id,
                "reason": correction["reason"],
                "evidence_before": evidence_before,
                "evidence_after": list(question["expected_evidence"]),
                "added_evidence": correction["add_evidence"],
            })

            question["label_status"] = (
                "ai_assisted_review_corrected"
            )

            print(f"[CORRECTED] {question_id}")

        else:
            question["label_status"] = (
                "ai_assisted_review_approved"
            )

        validate_evidence(question, chunk_index)

        # Ensure that unrelated annotation fields remain unchanged.
        for field in original:
            if field not in {"expected_evidence", "label_status"}:
                require(
                    question[field] == original[field],
                    f"{question_id}: Unexpected change to {field}."
                )

        finalized_questions.append(question)

    category_counts = Counter(
        q["category"] for q in finalized_questions
    )

    status_counts = Counter(
        q["label_status"] for q in finalized_questions
    )

    overlap_ids = [
        q["id"]
        for q in finalized_questions
        if q["development_overlap"]
    ]

    answerable_count = sum(
        q["answerable"] for q in finalized_questions
    )

    evidence_before = sum(
        len(q["expected_evidence"]) for q in questions
    )

    evidence_after = sum(
        len(q["expected_evidence"])
        for q in finalized_questions
    )

    report = {
        "finalized_at": datetime.now(timezone.utc).isoformat(),
        "review_method": "AI-assisted manual annotation review",
        "input_hashes": {
            "annotated_questions": file_hash(QUESTIONS_PATH),
            "annotation_reviews": file_hash(REVIEWS_PATH),
            "validated_chunks": file_hash(CHUNKS_PATH),
        },
        "total_questions": len(finalized_questions),
        "reviewed_questions": len(reviews),
        "review_coverage": len(reviews) / len(questions),
        "approved_without_correction": status_counts[
            "ai_assisted_review_approved"
        ],
        "corrected_questions": len(applied_corrections),
        "answerable_questions": answerable_count,
        "unanswerable_questions": (
            len(finalized_questions) - answerable_count
        ),
        "category_distribution": dict(category_counts),
        "label_status_distribution": dict(status_counts),
        "development_overlap_ids": overlap_ids,
        "evidence_references_before": evidence_before,
        "evidence_references_after": evidence_after,
        "applied_corrections": applied_corrections,
        "validation_passed": True,
        "limitations": [
            "Reviews were AI-assisted, not independently annotated.",
            "Negative labels rely on targeted corpus screening.",
            "Evidence IDs depend on the current chunking configuration.",
            "Development overlap flags require subsequent verification.",
            "Evidence corrections have not undergone independent review.",
        ],
    }

    save_json(OUTPUT_PATH, finalized_questions)

    report["output_hash"] = file_hash(OUTPUT_PATH)

    save_json(REPORT_PATH, report)

    print("\n" + "=" * 80)
    print("FINALIZATION SUMMARY")
    print("=" * 80)

    print(f"Total Questions:             {len(finalized_questions)}")
    print(f"Reviewed Questions:          {len(reviews)}")
    print(f"Approved Without Correction: {report['approved_without_correction']}")
    print(f"Corrected Questions:         {len(applied_corrections)}")
    print(f"Answerable Questions:        {answerable_count}")
    print(f"Unanswerable Questions:      {report['unanswerable_questions']}")
    print(f"Development Overlap Count:   {len(overlap_ids)}")
    print(f"Evidence References Before:  {evidence_before}")
    print(f"Evidence References After:   {evidence_after}")
    print(f"Evidence References Added:   {evidence_after - evidence_before}")
    print("Validation Passed:           True")

    print("\nCATEGORY DISTRIBUTION")
    for category, count in category_counts.items():
        print(f"{category}: {count}")

    print("\nAPPLIED CORRECTIONS")
    for correction in applied_corrections:
        print(
            f"{correction['question_id']}: "
            f"{correction['added_evidence']}"
        )

    print("\nDEVELOPMENT OVERLAP")
    print(overlap_ids)

    print(f"\nReviewed Benchmark: {OUTPUT_PATH}")
    print(f"Finalization Report: {REPORT_PATH}")
    print("\nBenchmark finalization completed successfully.")


if __name__ == "__main__":
    main()
