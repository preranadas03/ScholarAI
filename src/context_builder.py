import json

from src.semantic_search import SemanticSearch


DEFAULT_TOP_K = 5
MAX_CONTEXT_CHARS = 12000


def build_context(
    results,
    max_context_chars=MAX_CONTEXT_CHARS
):

    if max_context_chars < 1:
        raise ValueError(
            "Context budget must be positive."
        )

    context_blocks = []
    sources = {}
    seen_chunks = set()

    for result in results:

        chunk_id = result["chunk_id"]

        if chunk_id in seen_chunks:
            continue

        text = result["text"].strip()

        if not text:
            continue

        reference_id = f"S{len(sources) + 1}"

        source = {
            "reference_id": reference_id,
            "chunk_id": chunk_id,
            "source": result["source"],
            "page": result["page"],
            "score": result["score"],
            "text": text
        }

        block = json.dumps(
            {
                "reference_id": reference_id,
                "source": result["source"],
                "pdf_page": result["page"],
                "content": text
            },
            ensure_ascii=False,
            indent=2
        )

        candidate_context = "\n\n".join(
            context_blocks + [block]
        )

        if len(candidate_context) > max_context_chars:
            continue

        context_blocks.append(block)

        sources[reference_id] = source

        seen_chunks.add(chunk_id)

    context = "\n\n".join(context_blocks)

    return {
        "context": context,
        "sources": sources,
        "number_of_sources": len(sources),
        "character_count": len(context)
    }


def test_context_builder():

    search_engine = SemanticSearch()

    query = "How does LoRA reduce trainable parameters?"

    response = search_engine.search(
        query,
        top_k=DEFAULT_TOP_K
    )

    context_data = build_context(
        response["results"]
    )

    print("\n--- USER QUESTION ---")
    print(query)

    print("\n--- CONSTRUCTED CONTEXT ---")
    print(context_data["context"])

    print("\n--- SOURCE MAPPING ---")

    for reference_id, source in context_data["sources"].items():

        print(
            f"[{reference_id}] "
            f"{source['source']} | "
            f"PDF page {source['page']} | "
            f"Score: {source['score']:.4f}"
        )

    print("\n--- CONTEXT STATISTICS ---")

    print(
        "Retrieved chunks:",
        len(response["results"])
    )

    print(
        "Included sources:",
        context_data["number_of_sources"]
    )

    print(
        "Context characters:",
        context_data["character_count"]
    )

    print(
        "Maximum allowed characters:",
        MAX_CONTEXT_CHARS
    )

    print(
        "Within context budget:",
        context_data["character_count"]
        <= MAX_CONTEXT_CHARS
    )

    if not context_data["sources"]:
        raise ValueError("No context available.")

    print("\nContext construction successful.")


if __name__ == "__main__":
    test_context_builder()
