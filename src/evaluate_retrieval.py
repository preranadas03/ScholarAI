import json
from pathlib import Path
from statistics import mean

from src.semantic_search import SemanticSearch


BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "data" / "evaluation"

QUESTIONS_FILE = EVALUATION_DIR / "questions.json"

RESULTS_FILE = EVALUATION_DIR / "dense_baseline.json"

K_VALUES = [1, 3, 5, 10]


def load_questions():

    with open(
        QUESTIONS_FILE,
        "r",
        encoding="utf-8-sig"
    ) as file:

        questions = json.load(file)

    if not questions:
        raise ValueError("Evaluation dataset is empty.")

    ids = [item["id"] for item in questions]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs.")

    print("Evaluation questions:", len(questions))

    return questions


def calculate_metrics(results, expected_sources, k):

    retrieved = results[:k]

    expected = set(expected_sources)

    retrieved_sources = {
        item["source"] for item in retrieved
    }

    matched = expected & retrieved_sources

    reciprocal_rank = 0.0

    for rank, item in enumerate(retrieved, start=1):

        if item["source"] in expected:

            reciprocal_rank = 1.0 / rank

            break

    relevant_count = sum(
        item["source"] in expected
        for item in retrieved
    )

    return {
        "hit_rate": float(bool(matched)),

        "document_recall": (
            len(matched) / len(expected)
        ),

        "source_precision": (
            relevant_count / len(retrieved)
            if retrieved else 0.0
        ),

        "mrr": reciprocal_rank,

        "complete_coverage": float(
            expected.issubset(retrieved_sources)
        ),

        "unique_documents": len(retrieved_sources)
    }


def aggregate_metrics(records):

    summary = {}

    answerable = [
        item for item in records
        if item["answerable"]
    ]

    if not answerable:
        return summary

    for k in K_VALUES:

        key = str(k)

        metrics = [
            item["metrics"][key]
            for item in answerable
        ]

        summary[key] = {
            metric: mean(
                result[metric]
                for result in metrics
            )
            for metric in metrics[0]
        }

    return summary


def display_summary(summary, title):

    print(f"\n--- {title} ---")

    print(
        f"{'K':<5}"
        f"{'Hit Rate':>12}"
        f"{'Doc Recall':>13}"
        f"{'Precision':>12}"
        f"{'MRR':>10}"
        f"{'Coverage':>12}"
        f"{'Diversity':>12}"
    )

    for k, metrics in summary.items():

        print(
            f"{k:<5}"
            f"{metrics['hit_rate']:>12.4f}"
            f"{metrics['document_recall']:>13.4f}"
            f"{metrics['source_precision']:>12.4f}"
            f"{metrics['mrr']:>10.4f}"
            f"{metrics['complete_coverage']:>12.4f}"
            f"{metrics['unique_documents']:>12.4f}"
        )


def evaluate():

    questions = load_questions()

    search_engine = SemanticSearch()

    print("\nWarming up embedding model...")

    search_engine.search(
        "Research paper retrieval warmup",
        top_k=1
    )

    records = []

    print("\n--- RUNNING DENSE RETRIEVAL EVALUATION ---")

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
            "top_score": results[0]["score"] if results else None,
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
            f"Top similarity: "
            f"{record['top_score']:.4f}"
        )

        if item["answerable"]:

            print(
                "Document recall@5:",
                record["metrics"]["5"]["document_recall"]
            )

        else:

            print(
                "Out-of-domain: "
                "retrieval metrics excluded."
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
        "OVERALL RETRIEVAL METRICS"
    )

    display_summary(
        single_document,
        "SINGLE-DOCUMENT METRICS"
    )

    display_summary(
        multi_document,
        "MULTI-DOCUMENT METRICS"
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

    print("\n--- SIMILARITY SCORE ANALYSIS ---")

    for name, value in score_summary.items():

        print(f"{name}: {value:.4f}")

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

    print("Gemini API requests: 0")

    output = {
        "method": "dense_faiss",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "k_values": K_VALUES,
        "total_questions": len(records),
        "average_retrieval_ms": average_latency,
        "overall_metrics": overall,
        "single_document_metrics": single_document,
        "multi_document_metrics": multi_document,
        "similarity_analysis": score_summary,
        "records": records
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=2)

    print("\nResults saved to:", RESULTS_FILE)

    print("Baseline evaluation completed.")


if __name__ == "__main__":

    evaluate()
