import json
from statistics import mean

from src.sparse_search import SparseSearch

from src.evaluate_retrieval import (
    load_questions,
    calculate_metrics,
    aggregate_metrics,
    display_summary,
    EVALUATION_DIR,
    K_VALUES
)


RESULTS_FILE = EVALUATION_DIR / "sparse_baseline.json"

DENSE_FILE = EVALUATION_DIR / "dense_baseline.json"


def evaluate():

    questions = load_questions()

    search_engine = SparseSearch()

    search_engine.search(
        "Research paper retrieval warmup",
        top_k=1
    )

    records = []

    print("\n--- RUNNING BM25 EVALUATION ---")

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
            "top_score": (
                results[0]["score"] if results else None
            ),
            "retrieved": [
                {
                    "rank": result["rank"],
                    "chunk_id": result["chunk_id"],
                    "source": result["source"],
                    "page": result["page"],
                    "score": result["score"]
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
            "Top BM25 score:",
            record["top_score"]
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
        "OVERALL BM25 METRICS"
    )

    display_summary(
        single_document,
        "SINGLE-DOCUMENT BM25 METRICS"
    )

    display_summary(
        multi_document,
        "MULTI-DOCUMENT BM25 METRICS"
    )

    average_latency = mean(
        item["retrieval_ms"]
        for item in records
    )

    print("\n--- PERFORMANCE ---")

    print("Questions evaluated:", len(records))

    print(
        f"Average retrieval latency: "
        f"{average_latency:.3f} ms"
    )

    print(
        "Queries with no results:",
        sum(not item["retrieved"] for item in records)
    )

    print("Gemini API requests: 0")

    output = {
        "method": "sparse_bm25",
        "k_values": K_VALUES,
        "total_questions": len(records),
        "average_retrieval_ms": average_latency,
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

    compare_baselines(output)


def compare_baselines(sparse):

    with open(
        DENSE_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        dense = json.load(file)

    print("\n--- DENSE VS SPARSE COMPARISON ---")

    for category in [
        "overall_metrics",
        "single_document_metrics",
        "multi_document_metrics"
    ]:

        print(f"\n{category.upper()}")

        print(
            f"{'K':<5}"
            f"{'Dense Recall':>15}"
            f"{'BM25 Recall':>15}"
            f"{'Dense Cover':>15}"
            f"{'BM25 Cover':>15}"
        )

        for k in K_VALUES:

            key = str(k)

            d = dense[category][key]
            s = sparse[category][key]

            print(
                f"{k:<5}"
                f"{d['document_recall']:>15.4f}"
                f"{s['document_recall']:>15.4f}"
                f"{d['complete_coverage']:>15.4f}"
                f"{s['complete_coverage']:>15.4f}"
            )

    print("\n--- TOP-5 OVERALL COMPARISON ---")

    print(
        f"{'Metric':<25}"
        f"{'Dense':>12}"
        f"{'BM25':>12}"
    )

    for metric in [
        "hit_rate",
        "document_recall",
        "source_precision",
        "mrr",
        "complete_coverage",
        "unique_documents"
    ]:

        d = dense["overall_metrics"]["5"][metric]
        s = sparse["overall_metrics"]["5"][metric]

        print(
            f"{metric:<25}"
            f"{d:>12.4f}"
            f"{s:>12.4f}"
        )

    dense_ms = dense["average_retrieval_ms"]
    sparse_ms = sparse["average_retrieval_ms"]

    print("\n--- LATENCY COMPARISON ---")

    print(f"Dense: {dense_ms:.3f} ms")
    print(f"BM25: {sparse_ms:.3f} ms")

    if sparse_ms > 0:

        print(
            f"Dense/BM25 latency ratio: "
            f"{dense_ms / sparse_ms:.2f}x"
        )

    print("\nBM25 evaluation completed.")


if __name__ == "__main__":

    evaluate()
