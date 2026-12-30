import gc
import json
import time

from pathlib import Path
from statistics import mean

import torch

from src.semantic_search import SemanticSearch
from src.sparse_search import SparseSearch
from src.hybrid_search import HybridSearch
from src.reranked_search import RerankedSearch
from src.adaptive_search import AdaptiveSearch
from src.relevance_gate import RelevanceGate


BASE_DIR = Path(__file__).resolve().parent.parent

EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUESTIONS_FILE = EVAL_DIR / "annotated_questions.json"

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed" / "validated_chunks.json"
)

OUTPUT_FILE = EVAL_DIR / "expanded_retrieval_benchmark.json"

K_VALUES = [5, 10]

ENGINES = [
    ("dense", SemanticSearch),
    ("sparse", SparseSearch),
    ("hybrid", HybridSearch),
    ("reranked", RerankedSearch),
    ("adaptive", AdaptiveSearch)
]


def load_json(path):

    with open(path, encoding="utf-8-sig") as file:

        return json.load(file)


def synchronize():

    if torch.cuda.is_available():

        torch.cuda.synchronize()


def calculate_metrics(question, results):

    expected_sources = set(question["expected_sources"])

    expected_evidence = set(question["expected_evidence"])

    retrieved_sources = {
        result["source"] for result in results
    }

    retrieved_ids = {
        result["chunk_id"] for result in results
    }

    matched_sources = expected_sources & retrieved_sources

    matched_evidence = expected_evidence & retrieved_ids

    reciprocal_rank = 0.0

    for rank, result in enumerate(results, start=1):

        if result["chunk_id"] in expected_evidence:

            reciprocal_rank = 1.0 / rank

            break

    return {

        "document_recall": (
            len(matched_sources) / len(expected_sources)
        ),

        "evidence_recall": (
            len(matched_evidence) / len(expected_evidence)
        ),

        "document_coverage": float(
            expected_sources <= retrieved_sources
        ),

        "evidence_coverage": float(
            expected_evidence <= retrieved_ids
        ),

        "evidence_hit": float(bool(matched_evidence)),

        "evidence_mrr": reciprocal_rank,

        "retrieved_evidence": sorted(matched_evidence),

        "missing_evidence": sorted(
            expected_evidence - retrieved_ids
        ),

        "missing_sources": sorted(
            expected_sources - retrieved_sources
        )
    }


def aggregate(records):

    if not records:

        return {}

    answerable = [
        row for row in records if row["answerable"]
    ]

    summary = {

        "questions": len(records),

        "answerable_questions": len(answerable),

        "average_latency_ms": mean(
            row["latency_ms"] for row in records
        ),

        "average_returned_chunks": mean(
            row["returned_chunks"] for row in records
        )
    }

    if answerable:

        for metric in [

            "document_recall",
            "evidence_recall",
            "document_coverage",
            "evidence_coverage",
            "evidence_hit",
            "evidence_mrr"
        ]:

            summary[metric] = mean(

                row["metrics"][metric]

                for row in answerable
            )

    return summary


def evaluate_engine(name, engine_class, questions, chunk_map):

    print("\n" + "=" * 75)

    print("EVALUATING:", name.upper())

    print("=" * 75)

    engine = None

    records = []

    try:

        start = time.perf_counter()

        engine = engine_class()

        initialization_seconds = time.perf_counter() - start

        print("\nInitialization time:",
              round(initialization_seconds, 3), "seconds")

        print("Warming up search engine...")

        engine.search(
            "Explain contextual word representations.",
            top_k=5
        )

        synchronize()

        gate = (
            RelevanceGate(threshold=-2.0)
            if name == "adaptive"
            else None
        )

        for k in K_VALUES:

            print(f"\n--- {name.upper()} | K={k} ---")

            for question in questions:

                synchronize()

                start = time.perf_counter()

                response = engine.search(
                    question["question"],
                    top_k=k
                )

                synchronize()

                latency_ms = (
                    time.perf_counter() - start
                ) * 1000

                results = response["results"]

                if len(results) > k:

                    raise RuntimeError(
                        f"{name} returned more than {k} results."
                    )

                result_ids = [
                    result["chunk_id"] for result in results
                ]

                if len(result_ids) != len(set(result_ids)):

                    raise RuntimeError(
                        "Duplicate retrieved chunk IDs."
                    )

                for result in results:

                    chunk_id = result["chunk_id"]

                    if chunk_id not in chunk_map:

                        raise RuntimeError(
                            f"Unknown chunk: {chunk_id}"
                        )

                    if (
                        result["source"]
                        != chunk_map[chunk_id]["source"]
                    ):

                        raise RuntimeError(
                            f"Source mismatch: {chunk_id}"
                        )

                record = {

                    "id": question["id"],

                    "question": question["question"],

                    "category": question["category"],

                    "answerable": question["answerable"],

                    "k": k,

                    "latency_ms": latency_ms,

                    "returned_chunks": len(results),

                    "retrieved_ids": result_ids,

                    "retrieved_sources": [
                        result["source"]
                        for result in results
                    ],

                    "metrics": None,

                    "relevance_gate": None
                }

                if question["answerable"]:

                    record["metrics"] = calculate_metrics(
                        question, results
                    )

                if gate is not None and k == 5:

                    decision = gate.evaluate(response)

                    record["relevance_gate"] = {

                        "accepted": bool(decision["accepted"]),

                        "reason": decision["reason"],

                        "top_score": (
                            float(decision["top_score"])
                            if decision["top_score"] is not None
                            else None
                        )
                    }

                records.append(record)

                if record["metrics"] is not None:

                    recall = record["metrics"]["evidence_recall"]

                    print(
                        f"{question['id']} | "
                        f"Evidence recall: {recall:.3f} | "
                        f"{latency_ms:.1f} ms"
                    )

                else:

                    print(
                        f"{question['id']} | "
                        f"Unanswerable | "
                        f"{latency_ms:.1f} ms"
                    )

        summaries = {}

        for k in K_VALUES:

            selected = [

                row for row in records

                if row["k"] == k
            ]

            summaries[str(k)] = {

                "overall": aggregate(selected),

                "single_document": aggregate([

                    row for row in selected

                    if row["category"] == "single_document"
                ]),

                "multi_document": aggregate([

                    row for row in selected

                    if row["category"] == "multi_document"
                ])
            }

        return {

            "initialization_seconds": initialization_seconds,

            "summary": summaries,

            "records": records
        }

    finally:

        del engine

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


def evaluate_gate(records):

    selected = [

        row for row in records

        if row["relevance_gate"] is not None
    ]

    tp = fp = tn = fn = 0

    for row in selected:

        accepted = row["relevance_gate"]["accepted"]

        answerable = row["answerable"]

        if answerable and accepted:

            tp += 1

        elif answerable:

            fn += 1

        elif accepted:

            fp += 1

        else:

            tn += 1

    return {

        "threshold": -2.0,

        "true_positives": tp,

        "false_positives": fp,

        "true_negatives": tn,

        "false_negatives": fn,

        "answerable_recall": tp / (tp + fn),

        "negative_rejection_rate": tn / (tn + fp),

        "potential_api_calls_avoided": tn,

        "false_rejected_questions": [

            row["id"] for row in selected

            if row["answerable"]

            and not row["relevance_gate"]["accepted"]
        ],

        "false_accepted_questions": [

            row["id"] for row in selected

            if not row["answerable"]

            and row["relevance_gate"]["accepted"]
        ]
    }


def save_results(report):

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    temporary_file.write_text(

        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),

        encoding="utf-8"
    )

    temporary_file.replace(OUTPUT_FILE)


def display_comparison(report):

    for k in K_VALUES:

        print(f"\n--- FINAL COMPARISON | K={k} ---")

        print(
            f"{'Engine':<12}"
            f"{'Doc Recall':>12}"
            f"{'Ev Recall':>12}"
            f"{'Ev MRR':>10}"
            f"{'Ev Cover':>11}"
            f"{'Latency':>12}"
        )

        for name, result in report["engines"].items():

            metrics = result["summary"][str(k)]["overall"]

            print(
                f"{name:<12}"
                f"{metrics['document_recall']:>12.4f}"
                f"{metrics['evidence_recall']:>12.4f}"
                f"{metrics['evidence_mrr']:>10.4f}"
                f"{metrics['evidence_coverage']:>11.4f}"
                f"{metrics['average_latency_ms']:>10.2f} ms"
            )

        print(f"\n--- MULTI-DOCUMENT COMPARISON | K={k} ---")

        for name, result in report["engines"].items():

            metrics = result["summary"][str(k)][
                "multi_document"
            ]

            print(
                f"{name:<12} | "
                f"Doc recall: {metrics['document_recall']:.4f} | "
                f"Evidence recall: {metrics['evidence_recall']:.4f} | "
                f"Doc coverage: {metrics['document_coverage']:.4f}"
            )


def main():

    all_questions = load_json(QUESTIONS_FILE)

    chunks = load_json(CHUNKS_FILE)

    chunk_map = {

        chunk["chunk_id"]: chunk

        for chunk in chunks
    }

    questions = [

        question for question in all_questions

        if not question["development_overlap"]
    ]

    assert len(chunks) == 3200

    assert len(chunk_map) == len(chunks)

    assert len(questions) == 58

    assert sum(q["answerable"] for q in questions) == 44

    for question in questions:

        if question["answerable"]:

            assert question["expected_sources"]

            assert question["expected_evidence"]

            assert all(

                cid in chunk_map

                for cid in question["expected_evidence"]
            )

    print("\n--- EXPANDED RETRIEVAL BENCHMARK ---")

    print("Corpus chunks:", len(chunks))

    print("Papers:", len({
        chunk["source"] for chunk in chunks
    }))

    print("Held-out questions:", len(questions))

    print("Answerable:", sum(
        q["answerable"] for q in questions
    ))

    print("Unanswerable:", sum(
        not q["answerable"] for q in questions
    ))

    print("K values:", K_VALUES)

    print("Gemini API requests: 0")

    report = {

        "corpus_version": "v2",

        "corpus_chunks": len(chunks),

        "evaluation_questions": len(questions),

        "excluded_questions": [

            q["id"] for q in all_questions

            if q["development_overlap"]
        ],

        "label_status": "AI-assisted, pending human review",

        "k_values": K_VALUES,

        "gemini_api_requests": 0,

        "complete": False,

        "engines": {}
    }

    start = time.perf_counter()

    for name, engine_class in ENGINES:

        report["engines"][name] = evaluate_engine(

            name,

            engine_class,

            questions,

            chunk_map
        )

        save_results(report)

        print("Intermediate results saved.")

    report["relevance_gate"] = evaluate_gate(

        report["engines"]["adaptive"]["records"]
    )

    report["total_runtime_seconds"] = (
        time.perf_counter() - start
    )

    report["complete"] = True

    save_results(report)

    display_comparison(report)

    print("\n--- RELEVANCE GATE RESULTS ---")

    print(json.dumps(
        report["relevance_gate"], indent=2
    ))

    print("\nTotal runtime:",
          round(report["total_runtime_seconds"], 2),
          "seconds")

    print("Gemini API requests: 0")

    print("Results saved:", OUTPUT_FILE)

    print("Benchmark completed successfully.")


if __name__ == "__main__":

    main()
