import json
from statistics import mean

from src.reranked_search import RerankedSearch

from src.reranker_model import MODEL_NAME, BATCH_SIZE

from src.evaluate_retrieval import (
    load_questions,
    calculate_metrics,
    aggregate_metrics,
    display_summary,
    EVALUATION_DIR,
    K_VALUES
)


RESULTS_FILE = EVALUATION_DIR / "reranked_baseline.json"


def evaluate():

    questions = load_questions()

    search_engine = RerankedSearch()

    print("\nWarming up retrieval and reranking...")

    search_engine.search(
        "Research paper retrieval warmup",
        top_k=1
    )

    records = []

    print("\n--- RUNNING RERANKING EVALUATION ---")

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

            "hybrid_time_ms": response["hybrid_time_ms"],

            "preparation_time_ms": (
                response["preparation_time_ms"]
            ),

            "reranking_time_ms": (
                response["reranking_time_ms"]
            ),

            "candidate_count": response["candidate_count"],

            "truncated_count": response["truncated_count"],

            "max_pair_tokens": response["max_pair_tokens"],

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
                    "hybrid_rank": result["hybrid_rank"],
                    "dense_rank": result["dense_rank"],
                    "sparse_rank": result["sparse_rank"],
                    "dense_score": result["dense_score"],
                    "sparse_score": result["sparse_score"],
                    "rrf_score": result["rrf_score"],
                    "reranker_score": result["reranker_score"],
                    "pair_token_count": result["pair_token_count"],
                    "reranker_truncated": result["reranker_truncated"]
                }
                for result in results
            ],

            "candidate_ranking": [
                {
                    "chunk_id": result["chunk_id"],
                    "source": result["source"],
                    "page": result["page"],
                    "hybrid_rank": result["hybrid_rank"],
                    "reranked_rank": result["rank"],
                    "reranker_score": result["reranker_score"]
                }
                for result in response["all_candidates"]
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

        print(f"\n{item['id']} | {item['category']}")

        print("Question:", item["question"])

        print("Expected:", item["expected_sources"])

        print(
            "Top 5 sources:",
            [result["source"] for result in results[:5]]
        )

        print("Candidates:", record["candidate_count"])

        print("Truncated pairs:", record["truncated_count"])

        if record["top_score"] is not None:

            print(
                f"Top relevance logit: "
                f"{record['top_score']:.4f}"
            )

        if item["answerable"]:

            print(
                "Document recall@5:",
                record["metrics"]["5"]["document_recall"]
            )

        else:

            print("Out-of-domain: metrics excluded.")

        print(
            f"Total retrieval: "
            f"{record['retrieval_ms']:.3f} ms"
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

    display_summary(
        overall,
        "OVERALL RERANKED METRICS"
    )

    display_summary(
        single_document,
        "SINGLE-DOCUMENT RERANKED METRICS"
    )

    display_summary(
        multi_document,
        "MULTI-DOCUMENT RERANKED METRICS"
    )

    answerable_scores = [
        item["top_score"]
        for item in records
        if item["answerable"]
        and item["top_score"] is not None
    ]

    unanswerable_scores = [
        item["top_score"]
        for item in records
        if not item["answerable"]
        and item["top_score"] is not None
    ]

    score_summary = {
        "answerable_mean": mean(answerable_scores),
        "answerable_min": min(answerable_scores),
        "answerable_max": max(answerable_scores),

        "unanswerable_mean": mean(unanswerable_scores),
        "unanswerable_min": min(unanswerable_scores),
        "unanswerable_max": max(unanswerable_scores)
    }

    print("\n--- RELEVANCE SCORE ANALYSIS ---")

    for name, value in score_summary.items():

        print(f"{name}: {value:.4f}")

    score_gap = (
        min(answerable_scores)
        - max(unanswerable_scores)
    )

    print(f"Observed score separation: {score_gap:.4f}")

    average_latency = mean(
        item["retrieval_ms"]
        for item in records
    )

    average_reranking = mean(
        item["reranking_time_ms"]
        for item in records
    )

    average_candidates = mean(
        item["candidate_count"]
        for item in records
    )

    total_truncated = sum(
        item["truncated_count"]
        for item in records
    )

    max_pair_tokens = max(
        item["max_pair_tokens"]
        for item in records
    )

    print("\n--- PERFORMANCE ---")

    print("Questions evaluated:", len(records))

    print(
        f"Average retrieval latency: "
        f"{average_latency:.3f} ms"
    )

    print(
        f"Average reranking latency: "
        f"{average_reranking:.3f} ms"
    )

    print(
        f"Average candidates: "
        f"{average_candidates:.2f}"
    )

    print("Total truncated pairs:", total_truncated)

    print("Maximum original pair tokens:", max_pair_tokens)

    print("Gemini API requests: 0")

    output = {
        "method": "hybrid_cross_encoder",
        "reranker_model": MODEL_NAME,
        "batch_size": BATCH_SIZE,
        "k_values": K_VALUES,
        "total_questions": len(records),

        "average_retrieval_ms": average_latency,
        "average_reranking_ms": average_reranking,
        "average_candidates": average_candidates,

        "total_truncated_pairs": total_truncated,
        "max_pair_tokens": max_pair_tokens,

        "overall_metrics": overall,
        "single_document_metrics": single_document,
        "multi_document_metrics": multi_document,

        "relevance_score_analysis": score_summary,
        "observed_score_separation": score_gap,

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


def compare_methods(reranked):

    methods = {}

    baseline_files = {
        "Dense": "dense_baseline.json",
        "BM25": "sparse_baseline.json",
        "Hybrid": "hybrid_baseline.json"
    }

    for name, filename in baseline_files.items():

        with open(
            EVALUATION_DIR / filename,
            encoding="utf-8"
        ) as file:

            methods[name] = json.load(file)

    methods["Reranked"] = reranked

    def dataset_signature(data):

        return [
            (
                item["id"],
                item["question"],
                item["category"],
                item["answerable"],
                item["expected_sources"]
            )
            for item in data["records"]
        ]

    expected_signature = dataset_signature(reranked)

    for name, data in methods.items():

        if dataset_signature(data) != expected_signature:

            raise ValueError(
                f"Evaluation dataset mismatch: {name}"
            )

    print("\nEvaluation datasets match.")

    for k in K_VALUES:

        key = str(k)

        print(f"\n--- TOP-{k} COMPARISON ---")

        print(
            f"{'Method':<12}"
            f"{'Recall':>10}"
            f"{'Precision':>12}"
            f"{'MRR':>10}"
            f"{'Coverage':>12}"
            f"{'Multi Recall':>15}"
            f"{'Multi Cover':>15}"
            f"{'Latency ms':>13}"
        )

        for name, data in methods.items():

            overall = data["overall_metrics"][key]

            multi = data["multi_document_metrics"][key]

            print(
                f"{name:<12}"
                f"{overall['document_recall']:>10.4f}"
                f"{overall['source_precision']:>12.4f}"
                f"{overall['mrr']:>10.4f}"
                f"{overall['complete_coverage']:>12.4f}"
                f"{multi['document_recall']:>15.4f}"
                f"{multi['complete_coverage']:>15.4f}"
                f"{data['average_retrieval_ms']:>13.3f}"
            )

    print("\nReranking evaluation completed.")


if __name__ == "__main__":

    evaluate()
