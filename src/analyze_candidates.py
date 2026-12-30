import json

from collections import defaultdict

from statistics import mean

from src.evaluate_retrieval import EVALUATION_DIR


BASELINE_FILE = (
    EVALUATION_DIR / "reranked_baseline.json"
)

RESULTS_FILE = (
    EVALUATION_DIR / "candidate_analysis.json"
)


def analyze():

    with open(
        BASELINE_FILE,
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    records = []

    print("\n--- CANDIDATE POOL ANALYSIS ---")

    for item in baseline["records"]:

        if not item["answerable"]:

            continue

        candidates = item["candidate_ranking"]

        expected = set(item["expected_sources"])

        grouped = defaultdict(list)

        for candidate in candidates:

            grouped[candidate["source"]].append(
                candidate
            )

        available_sources = set(grouped)

        matched_sources = (
            expected & available_sources
        )

        missing_sources = (
            expected - available_sources
        )

        pool_recall = (
            len(matched_sources) / len(expected)
        )

        source_stats = []

        for source, passages in grouped.items():

            best_passage = max(
                passages,
                key=lambda x: x["reranker_score"]
            )

            source_stats.append({
                "source": source,

                "expected_source": source in expected,

                "candidate_count": len(passages),

                "best_reranked_rank": min(
                    p["reranked_rank"]
                    for p in passages
                ),

                "best_hybrid_rank": min(
                    p["hybrid_rank"]
                    for p in passages
                ),

                "best_score": best_passage[
                    "reranker_score"
                ],

                "best_chunk_id": best_passage[
                    "chunk_id"
                ],

                "best_page": best_passage["page"]
            })

        source_stats.sort(
            key=lambda x: -x["best_score"]
        )

        expected_scores = [
            source["best_score"]
            for source in source_stats
            if source["expected_source"]
        ]

        score_gap = None

        if len(expected_scores) >= 2:

            score_gap = (
                max(expected_scores)
                - min(expected_scores)
            )

        record = {
            "id": item["id"],
            "question": item["question"],
            "category": item["category"],

            "expected_sources": sorted(expected),

            "candidate_count": len(candidates),

            "available_sources": sorted(
                available_sources
            ),

            "missing_sources": sorted(
                missing_sources
            ),

            "candidate_pool_recall": pool_recall,

            "expected_source_score_gap": score_gap,

            "source_statistics": source_stats
        }

        records.append(record)

        if item["category"] != "multi_document":

            continue

        print("\n" + "=" * 75)

        print("Question:", item["id"])

        print(item["question"])

        print("Expected sources:", sorted(expected))

        print("Total candidates:", len(candidates))

        print("Candidate pool recall:", pool_recall)

        print("Missing sources:", sorted(missing_sources))

        print(
            f"\n{'Source':<18}"
            f"{'Expected':>10}"
            f"{'Count':>8}"
            f"{'CE Rank':>10}"
            f"{'RRF Rank':>10}"
            f"{'Best Logit':>13}"
        )

        for source in source_stats:

            print(
                f"{source['source']:<18}"
                f"{str(source['expected_source']):>10}"
                f"{source['candidate_count']:>8}"
                f"{source['best_reranked_rank']:>10}"
                f"{source['best_hybrid_rank']:>10}"
                f"{source['best_score']:>13.4f}"
            )

        print("\nBest expected passages:")

        for source in source_stats:

            if source["expected_source"]:

                print(
                    source["source"],
                    "| Chunk:", source["best_chunk_id"],
                    "| Page:", source["best_page"]
                )

        if score_gap is not None:

            print(
                f"Expected source score gap: "
                f"{score_gap:.4f}"
            )

    multi_records = [
        item for item in records
        if item["category"] == "multi_document"
    ]

    overall_recall = mean(
        item["candidate_pool_recall"]
        for item in records
    )

    multi_recall = mean(
        item["candidate_pool_recall"]
        for item in multi_records
    )

    complete_multi_coverage = mean(
        not item["missing_sources"]
        for item in multi_records
    )

    print("\n--- SUMMARY ---")

    print(
        f"Overall candidate pool recall: "
        f"{overall_recall:.4f}"
    )

    print(
        f"Multi-document candidate pool recall: "
        f"{multi_recall:.4f}"
    )

    print(
        f"Complete multi-document pool coverage: "
        f"{complete_multi_coverage:.4f}"
    )

    output = {
        "overall_candidate_pool_recall": overall_recall,

        "multi_document_candidate_pool_recall": (
            multi_recall
        ),

        "complete_multi_document_pool_coverage": (
            complete_multi_coverage
        ),

        "records": records
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=2)

    print("\nResults saved to:", RESULTS_FILE)

    print("New neural inference calls: 0")

    print("Gemini API requests: 0")

    print("\nCandidate analysis completed.")


if __name__ == "__main__":

    analyze()
