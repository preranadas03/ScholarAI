import json
import time
import torch

from pathlib import Path
from statistics import mean

from src.adaptive_search import AdaptiveSearch
from src.relevance_gate import RelevanceGate


BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUESTIONS_FILE = EVAL_DIR / "annotated_questions.json"
OUTPUT_FILE = EVAL_DIR / "reranking_depth_experiment.json"

DEPTHS = [20, 40, 80, 160]
TOP_K = 10


def synchronize():

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize(records):

    answerable = [
        r for r in records if r["answerable"]
    ]

    negatives = [
        r for r in records if not r["answerable"]
    ]

    return {
        "questions": len(records),

        "reranked_recall": mean(
            r["reranked_recall"] for r in answerable
        ),

        "adaptive_recall": mean(
            r["adaptive_recall"] for r in answerable
        ),

        "average_latency_ms": mean(
            r["latency_ms"] for r in records
        ),

        "average_candidates": mean(
            r["candidate_count"] for r in records
        ),

        "answerable_acceptance_rate": mean(
            r["gate_accepted"] for r in answerable
        ),

        "negative_rejection_rate": (
            mean(not r["gate_accepted"] for r in negatives)
            if negatives else None
        )
    }


def main():

    questions = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8-sig")
    )

    questions = [
        q for q in questions
        if not q["development_overlap"]
    ]

    engine = AdaptiveSearch()
    gate = RelevanceGate(threshold=-2.0)

    report = {
        "top_k": TOP_K,
        "gemini_api_requests": 0,
        "experiments": {}
    }

    start_time = time.perf_counter()

    for depth in DEPTHS:

        engine.reranked_search.hybrid.candidate_depth = depth

        print(f"\n--- RERANKING DEPTH: {depth} ---")

        engine.search(
            "Explain contextual word representations.",
            top_k=TOP_K
        )

        synchronize()

        records = []

        for question in questions:

            synchronize()
            start = time.perf_counter()

            response = engine.search(
                question["question"],
                top_k=TOP_K
            )

            synchronize()

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            candidates = response["all_candidates"]

            reranked_ids = {
                c["chunk_id"]
                for c in candidates[:TOP_K]
            }

            adaptive_ids = {
                c["chunk_id"]
                for c in response["results"]
            }

            expected = set(question["expected_evidence"])

            decision = gate.evaluate(response)

            record = {
                "id": question["id"],
                "category": question["category"],
                "answerable": question["answerable"],
                "candidate_count": len(candidates),
                "latency_ms": latency_ms,
                "strategy": response["strategy"],
                "gate_accepted": bool(decision["accepted"]),

                "reranked_recall": (
                    len(expected & reranked_ids)
                    / len(expected)
                    if expected else None
                ),

                "adaptive_recall": (
                    len(expected & adaptive_ids)
                    / len(expected)
                    if expected else None
                ),

                "adaptive_retrieved_ids": [
                    c["chunk_id"]
                    for c in response["results"]
                ]
            }

            records.append(record)

            print(
                f"{question['id']} | "
                f"Candidates: {len(candidates)} | "
                f"Latency: {latency_ms:.1f} ms"
            )

        summary = {
            "overall": summarize(records),

            "single_document": summarize([
                r for r in records
                if r["category"] == "single_document"
            ]),

            "multi_document": summarize([
                r for r in records
                if r["category"] == "multi_document"
            ])
        }

        report["experiments"][str(depth)] = {
            "summary": summary,
            "records": records
        }

        OUTPUT_FILE.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        print("Intermediate results saved.")

    print("\n--- FINAL RERANKING DEPTH COMPARISON ---")

    print(
        f"{'Depth':<8}"
        f"{'Reranked':>12}"
        f"{'Adaptive':>12}"
        f"{'Multi':>12}"
        f"{'Latency(ms)':>14}"
        f"{'Neg Reject':>12}"
    )

    for depth, result in report["experiments"].items():

        overall = result["summary"]["overall"]
        multi = result["summary"]["multi_document"]

        print(
            f"{depth:<8}"
            f"{overall['reranked_recall']:>12.4f}"
            f"{overall['adaptive_recall']:>12.4f}"
            f"{multi['adaptive_recall']:>12.4f}"
            f"{overall['average_latency_ms']:>14.2f}"
            f"{overall['negative_rejection_rate']:>12.4f}"
        )

    print(
        "\nTotal runtime:",
        round(time.perf_counter() - start_time, 2),
        "seconds"
    )

    print("Gemini API requests: 0")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
