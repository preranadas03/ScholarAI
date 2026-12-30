import json
import time

from statistics import mean

from src.source_aware import (
    source_aware_select,
    is_comparison_query
)

from src.vector_index import load_embedding_artifacts

from src.evaluate_retrieval import (
    calculate_metrics,
    aggregate_metrics,
    EVALUATION_DIR,
    K_VALUES
)


BASELINE_FILE = (
    EVALUATION_DIR / "reranked_baseline.json"
)

RESULTS_FILE = (
    EVALUATION_DIR / "source_aware_experiment.json"
)


CONFIGURATIONS = [
    {
        "name": "ce_baseline",
        "alpha": 1.0,
        "lambda_value": 1.0,
        "beta": 0.0
    },
    {
        "name": "novelty_only",
        "alpha": 1.0,
        "lambda_value": 1.0,
        "beta": 0.2
    },
    {
        "name": "blended_relevance",
        "alpha": 0.5,
        "lambda_value": 1.0,
        "beta": 0.0
    },
    {
        "name": "source_aware_A",
        "alpha": 0.5,
        "lambda_value": 0.7,
        "beta": 0.2
    },
    {
        "name": "source_aware_B",
        "alpha": 0.3,
        "lambda_value": 0.7,
        "beta": 0.2
    },
    {
        "name": "source_aware_C",
        "alpha": 0.5,
        "lambda_value": 0.7,
        "beta": 0.4
    }
]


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

    print("\n--- SOURCE-AWARE EXPERIMENT ---")

    print("Questions:", len(baseline["records"]))

    print("Embeddings:", len(embeddings_by_id))

    print("Configurations:", len(CONFIGURATIONS))

    print("\n--- QUERY ROUTING ---")

    routing_correct = 0

    for item in baseline["records"]:

        detected = is_comparison_query(
            item["question"]
        )

        expected = (
            item["category"] == "multi_document"
        )

        routing_correct += int(
            detected == expected
        )

        print(
            item["id"],
            "| Comparison:", detected,
            "| Category:", item["category"]
        )

    print(
        "Routing agreement:",
        routing_correct,
        "/",
        len(baseline["records"])
    )

    experiments = {}

    for config in CONFIGURATIONS:

        name = config["name"]

        print("\n" + "=" * 65)

        print("Configuration:", name)

        print("Alpha:", config["alpha"])

        print("Lambda:", config["lambda_value"])

        print("Beta:", config["beta"])

        records = []

        for item in baseline["records"]:

            start_time = time.perf_counter()

            results = source_aware_select(
                query=item["question"],
                candidates=item["candidate_ranking"],
                embeddings_by_id=embeddings_by_id,
                top_k=max(K_VALUES),
                alpha=config["alpha"],
                lambda_value=config["lambda_value"],
                beta=config["beta"],
                adaptive=True
            )

            selection_ms = (
                time.perf_counter() - start_time
            ) * 1000

            if (
                name == "ce_baseline"
                or not is_comparison_query(
                    item["question"]
                )
            ):

                original_ids = [
                    r["chunk_id"]
                    for r in item["retrieved"]
                ]

                selected_ids = [
                    r["chunk_id"]
                    for r in results
                ]

                if original_ids != selected_ids:

                    raise ValueError(
                        "Baseline consistency failure: "
                        + item["id"]
                    )

            record = {
                "id": item["id"],
                "question": item["question"],
                "category": item["category"],
                "answerable": item["answerable"],
                "expected_sources": item["expected_sources"],
                "comparison_query": is_comparison_query(
                    item["question"]
                ),
                "selection_ms": selection_ms,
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

                print(
                    "Expected:",
                    item["expected_sources"]
                )

                print(
                    "Top 5:",
                    [r["source"] for r in results[:5]]
                )

                print(
                    "Recall@5:",
                    record["metrics"]["5"][
                        "document_recall"
                    ]
                )

                print(
                    "Precision@5:",
                    record["metrics"]["5"][
                        "source_precision"
                    ]
                )

        overall = aggregate_metrics(records)

        single = aggregate_metrics([
            r for r in records
            if r["category"] == "single_document"
        ])

        multi = aggregate_metrics([
            r for r in records
            if r["category"] == "multi_document"
        ])

        experiments[name] = {
            "configuration": config,
            "overall_metrics": overall,
            "single_document_metrics": single,
            "multi_document_metrics": multi,
            "average_selection_ms": mean(
                r["selection_ms"]
                for r in records
            ),
            "records": records
        }

    print("\n--- FINAL COMPARISON AT K=5 ---")

    print(
        f"{'Method':<20}"
        f"{'Recall':>9}"
        f"{'Precision':>11}"
        f"{'Single Rec':>12}"
        f"{'Multi Rec':>11}"
        f"{'Multi Cover':>13}"
        f"{'Select ms':>12}"
    )

    for name, data in experiments.items():

        overall = data["overall_metrics"]["5"]

        single = data["single_document_metrics"]["5"]

        multi = data["multi_document_metrics"]["5"]

        print(
            f"{name:<20}"
            f"{overall['document_recall']:>9.4f}"
            f"{overall['source_precision']:>11.4f}"
            f"{single['document_recall']:>12.4f}"
            f"{multi['document_recall']:>11.4f}"
            f"{multi['complete_coverage']:>13.4f}"
            f"{data['average_selection_ms']:>12.3f}"
        )

    print("\n--- COMPARISON WITH EXISTING METHODS ---")

    for filename in [
        "dense_baseline.json",
        "sparse_baseline.json",
        "hybrid_baseline.json",
        "reranked_baseline.json"
    ]:

        with open(
            EVALUATION_DIR / filename,
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        signature = lambda rows: [
            (
                r["id"],
                r["question"],
                r["category"],
                r["answerable"],
                r["expected_sources"]
            )
            for r in rows
        ]

        if signature(data["records"]) != signature(
            baseline["records"]
        ):

            raise ValueError(
                "Dataset mismatch: " + filename
            )

        print(
            filename,
            "| Recall@5:",
            round(
                data["overall_metrics"]["5"][
                    "document_recall"
                ],
                4
            ),
            "| Multi Coverage@5:",
            round(
                data["multi_document_metrics"]["5"][
                    "complete_coverage"
                ],
                4
            )
        )

    output = {
        "method": "adaptive_source_aware",
        "total_questions": len(baseline["records"]),
        "routing_agreement_count": routing_correct,
        "configurations": CONFIGURATIONS,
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

    print("Baseline consistency verified.")

    print("New neural inference calls: 0")

    print("Gemini API requests: 0")

    print("\nSource-aware evaluation completed.")


if __name__ == "__main__":

    evaluate()
