import json
import time

from statistics import mean

from src.mmr import mmr_select

from src.vector_index import load_embedding_artifacts

from src.evaluate_retrieval import (
    calculate_metrics,
    aggregate_metrics,
    display_summary,
    EVALUATION_DIR,
    K_VALUES
)


BASELINE_FILE = (
    EVALUATION_DIR / "reranked_baseline.json"
)

RESULTS_FILE = (
    EVALUATION_DIR / "mmr_experiment.json"
)

LAMBDA_VALUES = [1.0, 0.9, 0.7, 0.5, 0.3]


def evaluate():

    with open(
        BASELINE_FILE,
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    chunks, embeddings = load_embedding_artifacts()

    embeddings_by_id = {
        chunk["chunk_id"]: embedding
        for chunk, embedding in zip(
            chunks,
            embeddings
        )
    }

    print("\n--- MMR OPTIMIZATION EXPERIMENT ---")

    print("Available embeddings:", len(embeddings_by_id))

    print("Questions:", len(baseline["records"]))

    print("Lambda values:", LAMBDA_VALUES)

    experiments = {}

    for lambda_value in LAMBDA_VALUES:

        print("\n" + "=" * 60)

        print("Lambda:", lambda_value)

        records = []

        for item in baseline["records"]:

            candidates = item["candidate_ranking"]

            start_time = time.perf_counter()

            results = mmr_select(
                candidates,
                embeddings_by_id,
                top_k=max(K_VALUES),
                lambda_value=lambda_value
            )

            selection_time = (
                time.perf_counter() - start_time
            ) * 1000

            if lambda_value == 1.0:

                original_ids = [
                    result["chunk_id"]
                    for result in item["retrieved"]
                ]

                selected_ids = [
                    result["chunk_id"]
                    for result in results
                ]

                if original_ids != selected_ids:

                    raise ValueError(
                        "Lambda=1 ranking mismatch: "
                        + item["id"]
                    )

            record = {
                "id": item["id"],
                "question": item["question"],
                "category": item["category"],
                "answerable": item["answerable"],
                "expected_sources": item["expected_sources"],
                "selection_ms": selection_time,
                "retrieved": results,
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

            if item["category"] == "multi_document":

                print("\nQuestion:", item["id"])

                print("Expected:", item["expected_sources"])

                print(
                    "Top 5 sources:",
                    [r["source"] for r in results[:5]]
                )

                print(
                    "Recall@5:",
                    record["metrics"]["5"]["document_recall"]
                )

        overall = aggregate_metrics(records)

        single_document = aggregate_metrics([
            item for item in records
            if item["category"] == "single_document"
        ])

        multi_document = aggregate_metrics([
            item for item in records
            if item["category"] == "multi_document"
        ])

        average_selection = mean(
            item["selection_ms"]
            for item in records
        )

        experiments[str(lambda_value)] = {
            "lambda": lambda_value,
            "overall_metrics": overall,
            "single_document_metrics": single_document,
            "multi_document_metrics": multi_document,
            "average_selection_ms": average_selection,
            "records": records
        }

        display_summary(
            overall,
            f"OVERALL MMR METRICS: {lambda_value}"
        )

        display_summary(
            multi_document,
            f"MULTI-DOCUMENT MMR METRICS: {lambda_value}"
        )

        print(
            f"Average selection latency: "
            f"{average_selection:.3f} ms"
        )

    print("\n--- FINAL MMR COMPARISON AT K=5 ---")

    print(
        f"{'Lambda':<8}"
        f"{'Recall':>10}"
        f"{'Precision':>12}"
        f"{'Single Rec':>12}"
        f"{'Single Prec':>13}"
        f"{'Multi Rec':>12}"
        f"{'Multi Cover':>13}"
        f"{'Select ms':>12}"
    )

    for key, data in experiments.items():

        overall = data["overall_metrics"]["5"]

        single = data["single_document_metrics"]["5"]

        multi = data["multi_document_metrics"]["5"]

        print(
            f"{key:<8}"
            f"{overall['document_recall']:>10.4f}"
            f"{overall['source_precision']:>12.4f}"
            f"{single['document_recall']:>12.4f}"
            f"{single['source_precision']:>13.4f}"
            f"{multi['document_recall']:>12.4f}"
            f"{multi['complete_coverage']:>13.4f}"
            f"{data['average_selection_ms']:>12.3f}"
        )

    output = {
        "method": "cross_encoder_mmr",
        "baseline_file": BASELINE_FILE.name,
        "lambda_values": LAMBDA_VALUES,
        "total_questions": len(baseline["records"]),
        "k_values": K_VALUES,
        "experiments": experiments
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=2)

    print("\nResults saved to:", RESULTS_FILE)

    print("Lambda=1 baseline consistency verified.")

    print("New neural inference calls: 0")

    print("Gemini API requests: 0")

    print("\nMMR evaluation completed.")


if __name__ == "__main__":

    evaluate()
