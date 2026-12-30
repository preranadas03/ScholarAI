import json

from pathlib import Path
from time import perf_counter

from src.context_expansion import ContextExpander


BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = (
    BASE_DIR / "data" / "evaluation"
)

INPUT_FILE = (
    EVALUATION_DIR
    / "attention_evidence_analysis.json"
)

OUTPUT_FILE = (
    EVALUATION_DIR
    / "context_expansion_experiment.json"
)

TARGET_CHUNKS = {
    "transformer.pdf_p4_c3",
    "transformer.pdf_p4_c4"
}

RADII = [0, 1, 2, 3]

MAX_CHUNKS = 12

MAX_TEXT_CHARS = 9000


def evaluate():

    with open(
        INPUT_FILE,
        encoding="utf-8-sig"
    ) as file:

        analysis = json.load(file)

    original_results = analysis[
        "selected_evidence"
    ]

    expander = ContextExpander()

    experiments = []

    original_chars = sum(
        len(item["text"])
        for item in original_results
    )

    print("\n--- CONTEXT EXPANSION EXPERIMENT ---")

    print("Question:", analysis["query"])

    print("Original chunks:", len(original_results))

    print("Original text characters:", original_chars)

    for radius in RADII:

        start = perf_counter()

        response = expander.expand(
            original_results,
            radius=radius,
            max_chunks=MAX_CHUNKS,
            max_text_chars=MAX_TEXT_CHARS
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        results = response["results"]

        selected_ids = {
            item["chunk_id"]
            for item in results
        }

        recovered = (
            TARGET_CHUNKS & selected_ids
        )

        missing = (
            TARGET_CHUNKS - selected_ids
        )

        target_recall = (
            len(recovered) / len(TARGET_CHUNKS)
        )

        growth = (
            response["text_characters"]
            / original_chars
        )

        assert len(selected_ids) == len(results)

        assert len(results) <= MAX_CHUNKS

        assert (
            response["text_characters"]
            <= MAX_TEXT_CHARS
        )

        record = {
            **response,

            "target_recall": target_recall,

            "recovered_targets": sorted(recovered),

            "missing_targets": sorted(missing),

            "context_growth": growth,

            "expansion_time_ms": elapsed_ms
        }

        experiments.append(record)

        print(f"\n--- RADIUS {radius} ---")

        print(
            "Total chunks:",
            response["expanded_count"]
        )

        print(
            "Retained anchors:",
            response["retained_anchor_count"]
        )

        print(
            "Added neighbors:",
            response["neighbor_count"]
        )

        print(
            "Text characters:",
            response["text_characters"]
        )

        print(
            f"Context growth: {growth:.2f}x"
        )

        print(
            f"Target recall: {target_recall:.2%}"
        )

        print(
            "Recovered targets:",
            sorted(recovered)
        )

        print(
            "Missing targets:",
            sorted(missing)
        )

        print(
            f"Expansion time: {elapsed_ms:.3f} ms"
        )

        print("\nSelected passages:")

        for item in results:

            print(
                f"{item['rank']:2d} | "
                f"{item['chunk_id']} | "
                f"{item['evidence_type']} | "
                f"Distance: "
                f"{item['neighbor_distance']}"
            )

    best = max(
        experiments,
        key=lambda item: (
            item["target_recall"],
            -item["text_characters"],
            -item["radius"]
        )
    )

    print("\n--- EXPERIMENT SUMMARY ---")

    print(
        f"{'Radius':>8}"
        f"{'Chunks':>10}"
        f"{'Chars':>10}"
        f"{'Recall':>12}"
        f"{'Growth':>10}"
    )

    for item in experiments:

        print(
            f"{item['radius']:>8}"
            f"{item['expanded_count']:>10}"
            f"{item['text_characters']:>10}"
            f"{item['target_recall']:>12.2%}"
            f"{item['context_growth']:>9.2f}x"
        )

    print(
        "\nBest radius for this question:",
        best["radius"]
    )

    print(
        "Recovered target recall:",
        best["target_recall"]
    )

    output = {
        "query": analysis["query"],

        "target_chunks": sorted(TARGET_CHUNKS),

        "original_text_characters": original_chars,

        "experiments": experiments,

        "best_radius_for_this_question": best["radius"]
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nSaved to:", OUTPUT_FILE)

    print("Neural model inference: 0")

    print("Gemini API requests: 0")


if __name__ == "__main__":

    evaluate()
