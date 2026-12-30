import json

from pathlib import Path
from time import perf_counter

from src.adaptive_search import AdaptiveSearch
from src.context_builder import build_context


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    BASE_DIR / "data" / "evaluation"
    / "rank_balancing_experiment.json"
)

QUERY = (
    "Why does the Transformer divide attention "
    "scores by the square root of the key dimension?"
)

TARGET_CHUNKS = {
    "transformer.pdf_p4_c3",
    "transformer.pdf_p4_c4"
}

CONFIGURATIONS = [
    ("CE-5", 5, 0),
    ("Hybrid-5", 0, 5),
    ("CE-5 + Hybrid-5", 5, 5),
    ("CE-5 + Hybrid-7", 5, 7),
    ("CE-5 + Hybrid-10", 5, 10)
]


def select_evidence(
    candidates,
    ce_count,
    hybrid_count
):

    ce_ranked = sorted(
        candidates,
        key=lambda item: item["rank"]
    )

    hybrid_ranked = sorted(
        candidates,
        key=lambda item: item["hybrid_rank"]
    )

    selected = []

    seen = set()

    def add(item, method):

        chunk_id = item["chunk_id"]

        if chunk_id in seen:

            return

        result = dict(item)

        result["original_ce_rank"] = (
            item["rank"]
        )

        result["selection_method"] = method

        result["rank"] = len(selected) + 1

        selected.append(result)

        seen.add(chunk_id)

    for item in ce_ranked[:ce_count]:

        add(item, "cross_encoder")

    for item in hybrid_ranked[:hybrid_count]:

        add(item, "hybrid")

    return selected


def evaluate():

    engine = AdaptiveSearch()

    response = engine.search(
        QUERY,
        top_k=5
    )

    candidates = response["all_candidates"]

    experiments = []

    print("\n--- RANK BALANCING EXPERIMENT ---")

    print("Question:", QUERY)

    print("Candidate count:", len(candidates))

    for name, ce_count, hybrid_count in (
        CONFIGURATIONS
    ):

        start = perf_counter()

        selected = select_evidence(
            candidates,
            ce_count,
            hybrid_count
        )

        context_data = build_context(
            selected
        )

        supplied_ids = {
            source["chunk_id"]
            for source in
            context_data["sources"].values()
        }

        selected_ids = {
            item["chunk_id"]
            for item in selected
        }

        recovered = (
            TARGET_CHUNKS & supplied_ids
        )

        missing = (
            TARGET_CHUNKS - supplied_ids
        )

        recall = (
            len(recovered) / len(TARGET_CHUNKS)
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        record = {
            "strategy": name,

            "selected_count": len(selected),

            "supplied_count": len(supplied_ids),

            "context_characters": (
                context_data["character_count"]
            ),

            "target_recall": recall,

            "recovered_targets": sorted(
                recovered
            ),

            "missing_targets": sorted(
                missing
            ),

            "excluded_by_context_builder": sorted(
                selected_ids - supplied_ids
            ),

            "selection_and_context_ms": elapsed_ms,

            "selected_evidence": selected,

            "evidence_sources": (
                context_data["sources"]
            )
        }

        experiments.append(record)

        print(f"\n--- {name} ---")

        print("Selected chunks:", len(selected))

        print(
            "Supplied chunks:",
            len(supplied_ids)
        )

        print(
            "Context characters:",
            context_data["character_count"]
        )

        print(
            f"Target recall: {recall:.2%}"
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
            "Excluded by context budget:",
            record["excluded_by_context_builder"]
        )

        print("\nSelected passages:")

        for item in selected:

            chunk_id = item["chunk_id"]

            target = (
                " [TARGET]"
                if chunk_id in TARGET_CHUNKS
                else ""
            )

            supplied = (
                "SUPPLIED"
                if chunk_id in supplied_ids
                else "EXCLUDED"
            )

            print(
                f"{item['rank']:2d} | "
                f"{chunk_id} | "
                f"CE rank: "
                f"{item['original_ce_rank']} | "
                f"Hybrid rank: "
                f"{item['hybrid_rank']} | "
                f"{supplied}"
                f"{target}"
            )

    best = max(
        experiments,
        key=lambda item: (
            item["target_recall"],
            -item["context_characters"]
        )
    )

    print("\n--- EXPERIMENT SUMMARY ---")

    print(
        f"{'Strategy':<22}"
        f"{'Chunks':>8}"
        f"{'Chars':>10}"
        f"{'Recall':>12}"
    )

    for item in experiments:

        print(
            f"{item['strategy']:<22}"
            f"{item['supplied_count']:>8}"
            f"{item['context_characters']:>10}"
            f"{item['target_recall']:>12.2%}"
        )

    print(
        "\nBest strategy for this question:",
        best["strategy"]
    )

    print(
        "Best target recall:",
        best["target_recall"]
    )

    output = {
        "query": QUERY,

        "target_chunks": sorted(
            TARGET_CHUNKS
        ),

        "candidate_count": len(candidates),

        "experiments": experiments,

        "best_strategy_for_this_question": (
            best["strategy"]
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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

    print("Gemini API requests: 0")


if __name__ == "__main__":

    evaluate()
