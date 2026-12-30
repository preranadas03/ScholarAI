import json

from pathlib import Path

from src.adaptive_search import AdaptiveSearch


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed"
    / "validated_chunks.json"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "evaluation"
    / "attention_evidence_analysis.json"
)

QUERY = (
    "Why does the Transformer divide attention "
    "scores by the square root of the key dimension?"
)

KEYWORDS = [
    "small gradients",
    "large magnitude",
    "grow large",
    "variance",
    "scaling factor",
    "softmax function"
]


def inspect():

    with open(
        CHUNKS_FILE,
        encoding="utf-8-sig"
    ) as file:

        chunks = json.load(file)

    engine = AdaptiveSearch()

    response = engine.search(
        QUERY,
        top_k=5
    )

    candidates = {
        item["chunk_id"]: item
        for item in response["all_candidates"]
    }

    selected = {
        item["chunk_id"]: item["rank"]
        for item in response["results"]
    }

    matches = []

    print("\n--- QUESTION ---")

    print(QUERY)

    print("\n--- SELECTED EVIDENCE ---")

    for item in response["results"]:

        print(
            f"\nRank: {item['rank']} | "
            f"{item['chunk_id']}"
        )

        print(
            "CE logit:",
            item["reranker_score"]
        )

        print(item["text"])

    print("\n--- CORPUS EVIDENCE SEARCH ---")

    for chunk in chunks:

        if chunk["source"] != "transformer.pdf":

            continue

        text = chunk["text"].casefold()

        matched_terms = [
            keyword
            for keyword in KEYWORDS
            if keyword in text
        ]

        if not matched_terms:

            continue

        chunk_id = chunk["chunk_id"]

        candidate = candidates.get(chunk_id)

        record = {
            "chunk_id": chunk_id,

            "source": chunk["source"],

            "page": chunk["page"],

            "matched_terms": matched_terms,

            "text": chunk["text"],

            "in_candidate_pool": (
                candidate is not None
            ),

            "selected": chunk_id in selected,

            "selected_rank": selected.get(
                chunk_id
            ),

            "reranked_rank": (
                candidate["rank"]
                if candidate else None
            ),

            "hybrid_rank": (
                candidate["hybrid_rank"]
                if candidate else None
            ),

            "reranker_score": (
                candidate["reranker_score"]
                if candidate else None
            )
        }

        matches.append(record)

        print("\nChunk:", chunk_id)

        print("Page:", chunk["page"])

        print("Matched terms:", matched_terms)

        print(
            "In candidate pool:",
            record["in_candidate_pool"]
        )

        print(
            "Selected:",
            record["selected"]
        )

        print(
            "Hybrid rank:",
            record["hybrid_rank"]
        )

        print(
            "Reranked rank:",
            record["reranked_rank"]
        )

        print(
            "CE logit:",
            record["reranker_score"]
        )

        print("\nPassage:")

        print(chunk["text"])

    print("\n--- DIAGNOSTIC SUMMARY ---")

    print("Candidate count:", len(candidates))

    print("Keyword-matching passages:", len(matches))

    print(
        "Matching passages in candidate pool:",
        sum(
            item["in_candidate_pool"]
            for item in matches
        )
    )

    print(
        "Matching passages selected:",
        sum(
            item["selected"]
            for item in matches
        )
    )

    output = {
        "query": QUERY,

        "candidate_count": len(candidates),

        "selected_evidence": response["results"],

        "matching_passages": matches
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

    inspect()
