import json
from statistics import mean

from src.hybrid_search import (
    HybridSearch,
    CANDIDATE_DEPTH,
    RRF_CONSTANT
)

from src.evaluate_retrieval import (
    load_questions,
    calculate_metrics,
    aggregate_metrics,
    display_summary,
    EVALUATION_DIR,
    K_VALUES
)


RESULTS_FILE = EVALUATION_DIR / "hybrid_baseline.json"


def evaluate():

    questions = load_questions()

    search_engine = HybridSearch()

    print("\nWarming up hybrid retriever...")

    search_engine.search(
        "Research paper retrieval warmup",
        top_k=1
    )

    records = []

    print("\n--- RUNNING HYBRID EVALUATION ---")

    for item in questions:

        response = search_engine.search(
            item["question"],
            top_k=max(K_VALUES)
        )

        results = response["results"]

        record = {
            "id": item["id"],
            "question": item["question"],
            "category": item["category"],
            "answerable": item["answerable"],
            "expected_sources": item["expected_sources"],

            "retrieval_ms": response["total_time_ms"],

            "dense_time_ms": response["dense_time_ms"],

            "sparse_time_ms": response["sparse_time_ms"],

            "fusion_time_ms": response["fusion_time_ms"],

            "shared_candidates": (
                response["shared_candidate_count"]
            ),

            "unique_candidates": (
                response["unique_candidate_count"]
            ),

            "top_score": (
                results[0]["score"] if results else None
            ),

            "retrieved": [
                {
                    "rank": result["rank"],
                    "chunk_id": result["chunk_id"],
                    "source": result["source"],
                    "page": result["page"],
                    "score": result["score"],
                    "dense_rank": result["dense_rank"],
                    "sparse_rank": result["sparse_rank"],
                    "dense_score": result["dense_score"],
                    "sparse_score": result["sparse_score"],
                    "retrieved_by": result["retrieved_by"]
                }
                for result in results
            ],

            "metrics": {}
        }

        if item["answerable"]:

            for k in K_VALUES:

                record["metrics"][str(k)] = (
                    calculate_metrics(
                        results,
                        item["expected_sources"],
                        k
                    )
                )

        records.append(record)

        print(
            f"\n{item['id']} | "
            f"{item['category']}"
        )

        print("Question:", item["question"])

        print("Expected:", item["expected_sources"])

        print(
            "Top 5 sources:",
            [r["source"] for r in results[:5]]
        )

        print(
            "Shared candidates:",
            record["shared_candidates"]
        )

        print(
            "Unique candidates:",
            record["unique_candidates"]
        )

        if item["answerable"]:

            print(
                "Document recall@5:",
                record["metrics"]["5"]["document_recall"]
            )

        else:

            print("Out-of-domain: metrics excluded.")

    overall = aggregate_metrics(records)

    single_document = aggregate_metrics([
        item for item in records
        if item["category"] == "single_document"
    ])

    multi_document = aggregate_metrics([
        item for item in records
        if item["category"] == "multi_document"
    ])

    display_summary(
        overall,
        "OVERALL HYBRID METRICS"
    )

    display_summary(
        single_document,
        "SINGLE-DOCUMENT HYBRID METRICS"
    )

    display_summary(
        multi_document,
        "MULTI-DOCUMENT HYBRID METRICS"
    )

    average_latency = mean(
        item["retrieval_ms"]
        for item in records
    )

    average_fusion = mean(
        item["fusion_time_ms"]
        for item in records
    )

    average_shared = mean(
        item["shared_candidates"]
        for item in records
    )

    average_unique = mean(
        item["unique_candidates"]
        for item in records
    )

    print("\n--- PERFORMANCE ---")

    print("Questions evaluated:", len(records))

    print(
        f"Average retrieval latency: "
        f"{average_latency:.3f} ms"
    )

    print(
        f"Average fusion latency: "
        f"{average_fusion:.3f} ms"
    )

    print(
        f"Average shared candidates: "
        f"{average_shared:.2f}"
    )

    print(
        f"Average unique candidates: "
        f"{average_unique:.2f}"
    )

    print("Gemini API requests: 0")

    output = {
        "method": "hybrid_rrf",
        "candidate_depth": CANDIDATE_DEPTH,
        "rrf_constant": RRF_CONSTANT,
        "k_values": K_VALUES,
        "total_questions": len(records),
        "average_retrieval_ms": average_latency,
        "average_fusion_ms": average_fusion,
        "average_shared_candidates": average_shared,
        "average_unique_candidates": average_unique,
        "overall_metrics": overall,
        "single_document_metrics": single_document,
        "multi_document_metrics": multi_document,
        "records": records
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=2)

    print("\nResults saved to:", RESULTS_FILE)

    compare_methods(output)


def compare_methods(hybrid):

    with open(
        EVALUATION_DIR / "dense_baseline.json",
        encoding="utf-8"
    ) as file:

        dense = json.load(file)

    with open(
        EVALUATION_DIR / "sparse_baseline.json",
        encoding="utf-8"
    ) as file:

        sparse = json.load(file)

    methods = {
        "Dense": dense,
        "BM25": sparse,
        "Hybrid": hybrid
    }

    expected_questions = [
        (
            item["id"],
            item["question"],
            item["category"],
            item["answerable"],
            item["expected_sources"]
        )
        for item in hybrid["records"]
    ]

    for name, data in methods.items():

        actual_questions = [
            (
                item["id"],
                item["question"],
                item["category"],
                item["answerable"],
                item["expected_sources"]
            )
            for item in data["records"]
        ]

        if actual_questions != expected_questions:

            raise ValueError(
                f"Evaluation dataset mismatch: {name}"
            )

    print("\nEvaluation datasets match.")

    for category in [
        "overall_metrics",
        "single_document_metrics",
        "multi_document_metrics"
    ]:

        print(f"\n--- {category.upper()} ---")

        for metric in [
            "document_recall",
            "source_precision",
            "complete_coverage"
        ]:

            print(f"\nMetric: {metric}")

            print(
                f"{'K':<5}"
                f"{'Dense':>12}"
                f"{'BM25':>12}"
                f"{'Hybrid':>12}"
            )

            for k in K_VALUES:

                key = str(k)

                print(
                    f"{k:<5}"
                    f"{dense[category][key][metric]:>12.4f}"
                    f"{sparse[category][key][metric]:>12.4f}"
                    f"{hybrid[category][key][metric]:>12.4f}"
                )

    print("\n--- FINAL TOP-5 COMPARISON ---")

    print(
        f"{'Method':<10}"
        f"{'Recall':>10}"
        f"{'Precision':>12}"
        f"{'Multi Recall':>15}"
        f"{'Multi Cover':>15}"
        f"{'Latency ms':>13}"
    )

    for name, data in methods.items():

        overall = data["overall_metrics"]["5"]

        multi = data["multi_document_metrics"]["5"]

        print(
            f"{name:<10}"
            f"{overall['document_recall']:>10.4f}"
            f"{overall['source_precision']:>12.4f}"
            f"{multi['document_recall']:>15.4f}"
            f"{multi['complete_coverage']:>15.4f}"
            f"{data['average_retrieval_ms']:>13.3f}"
        )

    print("\nHybrid evaluation completed.")


if __name__ == "__main__":

    evaluate()
