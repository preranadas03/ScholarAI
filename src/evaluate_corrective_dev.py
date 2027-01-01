"""Small, reproducible development-only pilot for ScholarAI corrective RAG."""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median

from src.corrective_rag import CorrectiveRAG, MAX_CORRECTIONS

EVAL_DIR = Path("data/evaluation")
DATASET = EVAL_DIR / "reviewed_questions.json"
SEED = 42
PILOT_COUNTS = {
    "single_document": 4,
    "multi_document": 4,
    "hard_negative": 3,
    "out_of_domain": 1
}
SMALL_COUNTS = {
    "single_document": 2,
    "multi_document": 2,
    "hard_negative": 1,
    "out_of_domain": 1
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_questions(questions, counts):
    rng = random.Random(SEED)
    result = []
    for category, count in counts.items():
        pool = sorted(
            (q for q in questions
             if not q["development_overlap"] and q["category"] == category),
            key=lambda q: q["id"]
        )
        if len(pool) < count:
            raise ValueError(f"Too few {category} development questions.")
        result.extend(rng.sample(pool, count))
    return sorted(result, key=lambda q: q["id"])


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def average(values):
    known = [v for v in values if v is not None]
    return mean(known) if known else None


def recall(expected, retrieved):
    if not expected:
        return None
    return len(set(expected) & set(retrieved)) / len(set(expected))


def row_for(question, response):
    diag = response["graph_diagnostics"]
    citation = response["citation_validation"]
    verifier = response.get("semantic_verification") or {}
    status_counts = verifier.get("status_counts") or {}
    # A format/controller failure must not count as a successful abstention.
    assessment_error = any(a.get("error") for a in diag["assessments"])
    verification_error = bool(response.get("verification_error"))
    answerable = question["answerable"]
    abstained = bool(citation["abstained"])
    expected = question["expected_evidence"] if answerable else []
    context_ids = [
        c["chunk_id"] for c in response["evidence_sources"].values()
    ]

    return {
        "id": question["id"],
        "category": question["category"],
        "question": question["question"],
        "answerable": answerable,
        "reference_answer": question.get("reference_answer"),
        "expected_evidence": expected,
        "expected_sources": question["expected_sources"],
        "answer": response["answer"],
        "abstained": abstained,
        "abstention_stage": response.get("abstention_stage"),
        "abstention_reason": response.get("abstention_reason"),
        "assessment_error": assessment_error,
        "verification_error": verification_error,
        "answerability_decision_correct": (
            not assessment_error and (answerable != abstained)
        ),
        "initial_evidence_recall": recall(expected, diag["initial_chunk_ids"]),
        "final_evidence_recall": recall(expected, diag["final_chunk_ids"]),
        "generation_context_evidence_recall": recall(expected, context_ids),
        "initial_chunk_ids": diag["initial_chunk_ids"],
        "final_chunk_ids": diag["final_chunk_ids"],
        "cited_sources": citation["resolved_sources"],
        "generation_context_sources": response["evidence_sources"],
        "citation_status": citation["status"],
        "valid_citation_count": len(citation["valid_ids"]),
        "invalid_citation_count": len(citation["invalid_ids"]),
        "verified_claim_count": verifier.get("total_claims", 0),
        "supported_claim_count": status_counts.get("SUPPORTED", 0),
        "claim_support_ratio": verifier.get("support_ratio"),
        "semantic_status": verifier.get("overall_status"),
        "verification_performed": response["verification_performed"],
        "reliability_status": response["reliability"]["status"],
        "corrections": diag["corrections"],
        "graph_trace": diag["trace"],
        "graph_total_ms": diag["graph_total_ms"],
        "total_api_attempts": diag["total_api_attempts"],
        "total_token_usage": diag["total_token_usage"],
        "graph_diagnostics": diag,
        "answer_correctness_review": "pending" if not abstained else "not_applicable"
    }


def group_metrics(records):
    positives = [r for r in records if r["answerable"]]
    negatives = [r for r in records if not r["answerable"]]
    answered = [r for r in records if not r["abstained"]]
    corrected = [r for r in positives if r["corrections"]]
    successful_verifications = [
        r for r in answered if r["verification_performed"]
    ]
    supported = sum(r["supported_claim_count"] for r in successful_verifications)
    claims = sum(r["verified_claim_count"] for r in successful_verifications)
    cited_valid = sum(r["valid_citation_count"] for r in answered)
    cited_invalid = sum(r["invalid_citation_count"] for r in answered)

    return {
        "questions": len(records),
        "answerable_questions": len(positives),
        "unanswerable_questions": len(negatives),
        "answerable_coverage": ratio(
            sum(not r["abstained"] and not r["assessment_error"] for r in positives),
            len(positives)
        ),
        "unanswerable_abstention_rate": ratio(
            sum(r["abstained"] and not r["assessment_error"] for r in negatives),
            len(negatives)
        ),
        "answerability_decision_accuracy": ratio(
            sum(r["answerability_decision_correct"] for r in records), len(records)
        ),
        "initial_evidence_recall": average(
            r["initial_evidence_recall"] for r in positives
        ),
        "final_evidence_recall": average(
            r["final_evidence_recall"] for r in positives
        ),
        "generation_context_evidence_recall": average(
            r["generation_context_evidence_recall"] for r in positives
        ),
        "corrected_answerable_questions": len(corrected),
        "corrected_answerable_questions_improved": sum(
            r["final_evidence_recall"] > r["initial_evidence_recall"]
            for r in corrected
        ),
        "corrected_answerable_questions_worsened": sum(
            r["final_evidence_recall"] < r["initial_evidence_recall"]
            for r in corrected
        ),
        "answered_after_correction": sum(
            not r["abstained"] for r in corrected
        ),
        "non_abstained_answers": len(answered),
        "answers_with_valid_reference_ids_rate": ratio(
            sum(r["citation_status"] == "VALID_REFERENCE_IDS" for r in answered),
            len(answered)
        ),
        "citation_id_validity_rate": ratio(cited_valid, cited_valid + cited_invalid),
        "verified_answers": len(successful_verifications),
        "supported_claims": supported,
        "extracted_claims_in_verified_answers": claims,
        "micro_nli_claim_support": ratio(supported, claims),
        "macro_nli_claim_support": average(
            r["claim_support_ratio"] for r in successful_verifications
        ),
        "assessment_errors": sum(r["assessment_error"] for r in records),
        "verification_errors": sum(r["verification_error"] for r in records),
        "mean_graph_latency_ms": average(r["graph_total_ms"] for r in records),
        "median_graph_latency_ms": median(
            r["graph_total_ms"] for r in records
        ) if records else None,
        "total_api_attempts": sum(r["total_api_attempts"] for r in records),
        "known_total_tokens": sum(
            r["total_token_usage"].get("total_tokens") or 0 for r in records
        ),
        "questions_missing_total_token_usage": sum(
            r["total_token_usage"].get("total_tokens") is None for r in records
        )
    }


def summary_for(records):
    return {
        "overall": group_metrics(records),
        "by_category": {
            category: group_metrics([
                r for r in records if r["category"] == category
            ])
            for category in PILOT_COUNTS
        },
        "graph_paths": dict(Counter(
            " -> ".join(r["graph_trace"]) for r in records
        ))
    }


def write_report(path, manifest, records):
    report = {
        "manifest": manifest,
        "complete": len(records) == len(manifest["question_ids"]),
        "summary": summary_for(records),
        "records": records,
        "limitations": [
            "Development pilot, not an unbiased final test.",
            "Evidence recall matches annotated chunk IDs; alternative evidence may be valid.",
            "Answerability decisions are not factual answer correctness.",
            "NLI claim support is advisory; only answers with performed verification enter its denominator, including their unverified claims.",
            "Manual answer correctness review remains pending.",
            "Graph timing includes controller, retrieval, generation and initial lazy model loading.",
            "API attempts include controller and answer generation calls; token totals may be incomplete."
        ]
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="ScholarAI corrective RAG development pilot")
    parser.add_argument("--small", action="store_true", help="Six-question budget-limited pilot")
    parser.add_argument("--resume", action="store_true", help="Resume the same interrupted pilot")
    parser.add_argument("--pause-seconds", type=float, default=15.0, help="Pause between questions to reduce free-tier rate limiting; excluded from per-question latency")
    args = parser.parse_args()
    if args.pause_seconds < 0:
        parser.error("--pause-seconds must not be negative")

    counts = SMALL_COUNTS if args.small else PILOT_COUNTS
    output = EVAL_DIR / ("v2_corrective_dev_small_refined.json" if args.small
                         else "v2_corrective_dev_pilot_refined.json")
    questions = json.loads(DATASET.read_text(encoding="utf-8-sig"))
    selected = choose_questions(questions, counts)
    files = [Path("src") / f for f in (
        "corrective_rag.py", "rag_pipeline.py", "source_conditioned_search.py",
        "llm_client.py", "prompt_builder.py", "claim_verifier.py",
        "evaluate_corrective_dev.py"
    )]
    manifest = {
        "dataset_role": "development",
        "revision": "refined",
        "dataset_sha256": sha256(DATASET),
        "seed": SEED,
        "category_counts": counts,
        "question_ids": [q["id"] for q in selected],
        "top_k": 10,
        "max_corrections": MAX_CORRECTIONS,
        "source_hashes": {str(p): sha256(p) for p in files}
    }

    records = []
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"{output} exists. Use --resume to continue it.")
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved["manifest"] != manifest:
            raise ValueError("Cannot resume: dataset, configuration or code changed.")
        records = saved["records"]
        if [r["id"] for r in records] != manifest["question_ids"][:len(records)]:
            raise ValueError("Invalid checkpoint question IDs.")
        if saved["complete"]:
            print(json.dumps(saved["summary"], indent=2))
            print("Pilot already complete.")
            return
    elif args.resume:
        raise FileNotFoundError(f"No checkpoint to resume: {output}")

    print("Development-only pilot:", manifest["question_ids"])
    print("Maximum logical Gemini calls per question: 3 (API retries may add attempts).")
    print("Already completed:", len(records))
    graph = CorrectiveRAG()
    try:
        for question in selected[len(records):]:
            if records and args.pause_seconds:
                print(f"Waiting {args.pause_seconds:g}s before next question...", flush=True)
                time.sleep(args.pause_seconds)
            response = graph.answer(question["question"], top_k=10)
            record = row_for(question, response)
            records.append(record)
            write_report(output, manifest, records)
            print(
                f"{question['id']} | {question['category']} | "
                f"abstained={record['abstained']} | "
                f"initial={record['initial_evidence_recall']} | "
                f"final={record['final_evidence_recall']} | "
                f"corrections={record['corrections']} | "
                f"calls={record['total_api_attempts']}"
            )
    except KeyboardInterrupt:
        print("Interrupted. Completed questions are saved; resume with --resume.")
    finally:
        graph.close()

    print("\n--- DEVELOPMENT PILOT SUMMARY ---")
    print(json.dumps(summary_for(records), indent=2))
    print(f"Completed {len(records)}/{len(selected)} questions")
    print("Report:", output)


if __name__ == "__main__":
    main()
