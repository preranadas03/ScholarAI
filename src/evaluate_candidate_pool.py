import json
from pathlib import Path
from statistics import mean

from src.adaptive_search import AdaptiveSearch


BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUESTIONS_FILE = EVAL_DIR / "annotated_questions.json"
OUTPUT_FILE = EVAL_DIR / "expanded_candidate_analysis.json"

TOP_K = 10


def main():

    questions = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8-sig")
    )

    questions = [
        q for q in questions
        if q["answerable"]
        and not q["development_overlap"]
    ]

    print("\n--- CANDIDATE POOL ANALYSIS ---")
    print("Answerable questions:", len(questions))
    print("Gemini API requests: 0")

    engine = AdaptiveSearch()
    records = []

    for question in questions:

        expected = set(question["expected_evidence"])

        response = engine.search(
            question["question"],
            top_k=TOP_K
        )

        candidates = response["all_candidates"]

        pool_ids = {
            c["chunk_id"] for c in candidates
        }

        hybrid_top = sorted(
            candidates,
            key=lambda c: c["hybrid_rank"]
        )[:TOP_K]

        hybrid_ids = {
            c["chunk_id"] for c in hybrid_top
        }

        reranked_ids = {
            c["chunk_id"]
            for c in candidates[:TOP_K]
        }

        adaptive_ids = {
            c["chunk_id"]
            for c in response["results"]
        }

        def recall(ids):
            return len(expected & ids) / len(expected)

        record = {
            "id": question["id"],
            "question": question["question"],
            "category": question["category"],
            "strategy": response["strategy"],
            "candidate_count": len(candidates),

            "pool_recall": recall(pool_ids),
            "hybrid_recall": recall(hybrid_ids),
            "reranked_recall": recall(reranked_ids),
            "adaptive_recall": recall(adaptive_ids),

            "missing_from_pool": sorted(
                expected - pool_ids
            ),

            "available_but_not_selected": sorted(
                (expected & pool_ids) - adaptive_ids
            ),

            "evidence_ranks": [
                {
                    "chunk_id": c["chunk_id"],
                    "hybrid_rank": c["hybrid_rank"],
                    "reranked_rank": c["rank"],
                    "reranker_score": c["reranker_score"]
                }
                for c in candidates
                if c["chunk_id"] in expected
            ]
        }

        records.append(record)

        print(
            f"{question['id']} | "
            f"Pool: {record['pool_recall']:.3f} | "
            f"Hybrid: {record['hybrid_recall']:.3f} | "
            f"Reranked: {record['reranked_recall']:.3f} | "
            f"Adaptive: {record['adaptive_recall']:.3f}"
        )

    summary = {}

    groups = {
        "overall": records,
        "single_document": [
            r for r in records
            if r["category"] == "single_document"
        ],
        "multi_document": [
            r for r in records
            if r["category"] == "multi_document"
        ]
    }

    for category, rows in groups.items():

        summary[category] = {
            "questions": len(rows),
            **{
                metric: mean(r[metric] for r in rows)
                for metric in [
                    "pool_recall",
                    "hybrid_recall",
                    "reranked_recall",
                    "adaptive_recall"
                ]
            }
        }

    report = {
        "top_k": TOP_K,
        "gemini_api_requests": 0,
        "label_status": "AI-assisted, pending review",
        "summary": summary,
        "records": records
    }

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n--- FINAL SUMMARY ---")
    print(json.dumps(summary, indent=2))

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()