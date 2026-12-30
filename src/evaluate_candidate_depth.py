import json
from pathlib import Path
from statistics import mean

from src.hybrid_search import HybridSearch


BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUESTIONS_FILE = EVAL_DIR / "annotated_questions.json"
OUTPUT_FILE = EVAL_DIR / "candidate_depth_experiment.json"

DEPTHS = [20, 40, 80, 160]


def main():

    questions = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8-sig")
    )

    questions = [
        q for q in questions
        if q["answerable"]
        and not q["development_overlap"]
    ]

    engine = HybridSearch()

    report = {}

    for depth in DEPTHS:

        print(f"\n--- CANDIDATE DEPTH: {depth} ---")

        engine.candidate_depth = depth
        records = []

        for question in questions:

            expected = set(question["expected_evidence"])

            response = engine.search(
                question["question"],
                top_k=10
            )

            candidates = response["all_candidates"]

            dense_ids = {
                c["chunk_id"] for c in candidates
                if c["dense_rank"] is not None
            }

            sparse_ids = {
                c["chunk_id"] for c in candidates
                if c["sparse_rank"] is not None
            }

            pool_ids = dense_ids | sparse_ids

            def recall(ids):
                return len(expected & ids) / len(expected)

            record = {
                "id": question["id"],
                "category": question["category"],
                "candidate_count": len(pool_ids),
                "dense_recall": recall(dense_ids),
                "sparse_recall": recall(sparse_ids),
                "pool_recall": recall(pool_ids),
                "complete_coverage": expected <= pool_ids,
                "missing_evidence": sorted(
                    expected - pool_ids
                )
            }

            records.append(record)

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

                "dense_recall": mean(
                    r["dense_recall"] for r in rows
                ),

                "sparse_recall": mean(
                    r["sparse_recall"] for r in rows
                ),

                "pool_recall": mean(
                    r["pool_recall"] for r in rows
                ),

                "complete_coverage": mean(
                    r["complete_coverage"] for r in rows
                ),

                "average_candidates": mean(
                    r["candidate_count"] for r in rows
                )
            }

        report[str(depth)] = {
            "summary": summary,
            "records": records
        }

    print("\n--- FINAL DEPTH COMPARISON ---")

    print(
        f"{'Depth':<10}"
        f"{'Overall':>12}"
        f"{'Single':>12}"
        f"{'Multi':>12}"
        f"{'Avg Pool':>12}"
    )

    for depth, result in report.items():

        s = result["summary"]

        print(
            f"{depth:<10}"
            f"{s['overall']['pool_recall']:>12.4f}"
            f"{s['single_document']['pool_recall']:>12.4f}"
            f"{s['multi_document']['pool_recall']:>12.4f}"
            f"{s['overall']['average_candidates']:>12.2f}"
        )

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nGemini API requests: 0")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()