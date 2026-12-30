import argparse
import json
import hashlib

from pathlib import Path
from statistics import mean
from collections import Counter


BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

DATASET = EVAL_DIR / "final_holdout.json"
TOP_K = 10


def average(values):

    values = [v for v in values if v is not None]

    return mean(values) if values else None


def evaluate_response(question, response):

    retrieval = response["retrieval"]
    citations = response["citation_validation"]

    retrieved_ids = {
        c["chunk_id"]
        for c in retrieval["results"]
    }

    context_sources = response["evidence_sources"]

    context_ids = {
        c["chunk_id"]
        for c in context_sources.values()
    }

    context_papers = {
        c["source"]
        for c in context_sources.values()
    }

    expected_ids = set(question["expected_evidence"])
    expected_sources = set(question["expected_sources"])

    verification = response.get("semantic_verification") or {}

    def recall(actual, expected):

        return (
            len(actual & expected) / len(expected)
            if expected else None
        )

    return {
        **question,

        "generated_answer": response["answer"],
        "strategy": retrieval["strategy"],

        "abstained": citations["abstained"],
        "abstention_stage": response["abstention_stage"],
        "gate_accepted": response["relevance_gate"]["accepted"],

        "citation_status": citations["status"],
        "citation_validation": citations,

        "retrieval_evidence_recall": recall(
            retrieved_ids, expected_ids
        ),

        "context_evidence_recall": recall(
            context_ids, expected_ids
        ),

        "document_recall": recall(
            context_papers, expected_sources
        ),

        "complete_document_coverage": (
            expected_sources <= context_papers
            if expected_sources else None
        ),

        "retrieved_ids": sorted(retrieved_ids),
        "context_papers": sorted(context_papers),

        "evidence_sources": context_sources,

        "verification_performed": (
            response["verification_performed"]
        ),

        "semantic_verification": verification,

        "claim_status_counts": verification.get(
            "status_counts", {}
        ),

        "support_ratio": verification.get("support_ratio"),

        "verification_error": response.get("verification_error"),
        "reliability": response["reliability"],

        "llm_called": response["llm_called"],
        "api_attempts": response["api_attempts"],
        "token_usage": response["token_usage"],
        "timings": response["timings"],

        "manual_correctness_score": None
    }


def summarize(records):

    answerable = [
        r for r in records if r["answerable"]
    ]

    negatives = [
        r for r in records if not r["answerable"]
    ]

    answered = [
        r for r in records if not r["abstained"]
    ]

    claim_counts = Counter()

    for record in records:
        claim_counts.update(record["claim_status_counts"])

    total_claims = sum(claim_counts.values())

    return {
        "completed_questions": len(records),

        "answerable_questions": len(answerable),
        "unanswerable_questions": len(negatives),

        "answerable_non_abstention_rate": average([
            not r["abstained"] for r in answerable
        ]),

        "negative_abstention_rate": average([
            r["abstained"] for r in negatives
        ]),

        "retrieval_evidence_recall": average([
            r["retrieval_evidence_recall"]
            for r in answerable
        ]),

        "context_evidence_recall": average([
            r["context_evidence_recall"]
            for r in answerable
        ]),

        "document_recall": average([
            r["document_recall"] for r in answerable
        ]),

        "complete_document_coverage": average([
            r["complete_document_coverage"]
            for r in answerable
        ]),

        "valid_citation_rate_non_abstained": average([
            r["citation_status"] == "VALID_REFERENCE_IDS"
            for r in answered
        ]),

        "claim_status_counts": dict(claim_counts),

        "claim_support_ratio": (
            claim_counts["SUPPORTED"] / total_claims
            if total_claims else None
        ),

        "verified_answers": sum(
            r["verification_performed"] for r in records
        ),

        "llm_called_questions": sum(
            r["llm_called"] for r in records
        ),

        "api_attempts_completed_responses": sum(
            r["api_attempts"] for r in records
        ),

        "average_retrieval_ms": average([
            r["timings"]["retrieval_ms"]
            for r in records
        ]),

        "average_end_to_end_ms": average([
            r["timings"]["total_ms"]
            for r in records
        ]),

        "recorded_total_tokens": sum(
            r["token_usage"].get("total_tokens") or 0
            for r in records
        )
    }


def save_report(path, report):

    records = report["records"]

    report["summary"] = summarize(records)

    report["summary_by_category"] = {
        category: summarize([
            r for r in records
            if r["category"] == category
        ])
        for category in sorted({
            r["category"] for r in records
        })
    }

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    temporary.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "enhanced"],
        required=True
    )

    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--run", action="store_true")

    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    dataset_hash = hashlib.sha256(
        DATASET.read_bytes()
    ).hexdigest()

    questions = json.loads(
        DATASET.read_text(encoding="utf-8-sig")
    )

    if args.mode == "baseline":

        questions = [
            q for q in questions
            if q["category"] == "multi_document"
        ]

    output = EVAL_DIR / (
        f"final_holdout_{args.mode}_results.json"
    )

    config = {
        "mode": args.mode,
        "top_k": TOP_K,
        "dataset_sha256": dataset_hash,
        "corpus_sha256": hashlib.sha256(
            (BASE_DIR / "data/processed/validated_chunks.json")
            .read_bytes()
        ).hexdigest()
    }

    if output.exists():

        report = json.loads(
            output.read_text(encoding="utf-8-sig")
        )

        if report["config"] != config:
            raise RuntimeError(
                "Evaluation configuration changed. "
                "Refusing to mix incompatible results."
            )

    else:

        report = {
            "config": config,
            "model": None,
            "records": [],
            "api_errors": []
        }

    completed = {
        r["id"] for r in report["records"]
    }

    pending = [
        q for q in questions
        if q["id"] not in completed
    ]

    batch = pending[:args.limit]

    print("\n--- FINAL END-TO-END EVALUATION ---")
    print("Mode:", args.mode)
    print("Total questions:", len(questions))
    print("Already completed:", len(completed))
    print("Remaining:", len(pending))
    print("This batch:", len(batch))

    if not args.run or not batch:

        print(json.dumps(
            summarize(report["records"]),
            indent=2
        ))

        print("No new API requests.")
        return

    from google.genai import errors
    from src.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline(
        enable_document_scoped=(
            args.mode == "enhanced"
        )
    )

    try:

        model = pipeline.llm.model_name

        if report["model"] not in (None, model):
            raise RuntimeError(
                "Generation model changed during evaluation."
            )

        report["model"] = model

        save_report(output, report)

        for question in batch:

            print("\n" + "=" * 60)
            print(question["id"], question["question"])

            try:

                # Only the question is sent to the pipeline.
                # Gold labels are used afterwards for evaluation.
                response = pipeline.answer(
                    question["question"],
                    top_k=TOP_K
                )

            except errors.APIError as error:

                report["api_errors"].append({
                    "id": question["id"],
                    "status_code": error.code
                })

                save_report(output, report)

                print("API error:", error.code)
                print("Progress saved. Stopping batch.")
                break

            record = evaluate_response(
                question, response
            )

            report["records"].append(record)

            save_report(output, report)

            print("Strategy:", record["strategy"])
            print("Abstained:", record["abstained"])
            print("Citations:", record["citation_status"])
            print("Support ratio:", record["support_ratio"])
            print("Answer:", record["generated_answer"])
            print("Progress saved.")

    finally:

        pipeline.close()

    print("\n--- CURRENT EVALUATION SUMMARY ---")

    print(json.dumps(
        report["summary"],
        indent=2
    ))

    print(
        "Completed:",
        len(report["records"]),
        "/",
        len(questions)
    )

    print("Results saved to:", output)


if __name__ == "__main__":
    main()
