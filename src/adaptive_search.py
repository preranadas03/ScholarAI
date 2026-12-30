import time

from src.reranked_search import RerankedSearch

from src.source_aware import (
    source_aware_select,
    is_comparison_query
)

from src.vector_index import load_embedding_artifacts


DEFAULT_TOP_K = 5

ALPHA = 0.3

LAMBDA = 0.7

BETA = 0.2


class AdaptiveSearch:

    def __init__(self):

        print("\n--- INITIALIZING ADAPTIVE SEARCH ---")

        self.reranked_search = RerankedSearch()

        chunks, embeddings = load_embedding_artifacts()

        self.embeddings_by_id = {
            chunk["chunk_id"]: embedding
            for chunk, embedding in zip(
                chunks,
                embeddings
            )
        }

        print("\nAdaptive configuration:")

        print("Alpha:", ALPHA)

        print("Lambda:", LAMBDA)

        print("Beta:", BETA)

        print(
            "Available embeddings:",
            len(self.embeddings_by_id)
        )

        print("Adaptive search initialized successfully.")

    def search(self, query, top_k=DEFAULT_TOP_K):

        query = query.strip()

        if not query:

            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        start_time = time.perf_counter()

        response = self.reranked_search.search(
            query,
            top_k=top_k
        )

        candidates = response["all_candidates"]

        comparison = is_comparison_query(query)

        selection_start = time.perf_counter()

        if comparison:

            results = source_aware_select(
                query=query,
                candidates=candidates,
                embeddings_by_id=self.embeddings_by_id,
                top_k=top_k,
                alpha=ALPHA,
                lambda_value=LAMBDA,
                beta=BETA,
                adaptive=True
            )

            strategy = "source_aware"

        else:

            results = [
                candidate.copy()
                for candidate in response["results"]
            ]

            strategy = "cross_encoder"

        selection_time = (
            time.perf_counter() - selection_start
        ) * 1000

        candidate_ids = {
            item["chunk_id"]
            for item in candidates
        }

        selected_ids = [
            item["chunk_id"]
            for item in results
        ]

        if len(selected_ids) != len(set(selected_ids)):

            raise ValueError(
                "Duplicate selected passages."
            )

        if not set(selected_ids).issubset(candidate_ids):

            raise ValueError(
                "Selected passage not in candidate pool."
            )

        for rank, result in enumerate(results, start=1):

            result["rank"] = rank

            result["score"] = float(
                result["reranker_score"]
            )

            result["retrieval_strategy"] = strategy

        unique_sources = sorted({
            result["source"]
            for result in results
        })

        top_relevance = max(
            (
                candidate["reranker_score"]
                for candidate in candidates
            ),
            default=None
        )

        total_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "query": query,

            "results": results,

            "all_candidates": candidates,

            "strategy": strategy,

            "comparison_query": comparison,

            "candidate_count": len(candidates),

            "unique_sources": unique_sources,

            "number_of_sources": len(unique_sources),

            "top_relevance_logit": top_relevance,

            "truncated_count": response[
                "truncated_count"
            ],

            "hybrid_time_ms": response[
                "hybrid_time_ms"
            ],

            "preparation_time_ms": response[
                "preparation_time_ms"
            ],

            "reranking_time_ms": response[
                "reranking_time_ms"
            ],

            "selection_time_ms": selection_time,

            "total_time_ms": total_time
        }


def display_results(response):

    print("\n" + "=" * 70)

    print("Query:", response["query"])

    print("Strategy:", response["strategy"])

    print(
        "Comparison query:",
        response["comparison_query"]
    )

    print(
        "Candidate count:",
        response["candidate_count"]
    )

    print(
        "Unique sources:",
        response["unique_sources"]
    )

    top_logit = response["top_relevance_logit"]

    if top_logit is not None:

        print(
            f"Top relevance logit: "
            f"{top_logit:.4f}"
        )

    for result in response["results"]:

        print("\n" + "-" * 60)

        print("Rank:", result["rank"])

        print("Chunk ID:", result["chunk_id"])

        print("Source:", result["source"])

        print("PDF page:", result["page"])

        print(
            f"Cross-encoder logit: "
            f"{result['reranker_score']:.4f}"
        )

        print("Hybrid rank:", result["hybrid_rank"])

        if "selection_score" in result:

            print(
                f"Blended relevance: "
                f"{result['blended_relevance']:.4f}"
            )

            print(
                f"Selection score: "
                f"{result['selection_score']:.4f}"
            )

            print(
                "Source novelty:",
                result["source_novelty"]
            )

        print("\nPassage:")

        print(result["text"][:500])

    print("\n--- PERFORMANCE ---")

    for key in [
        "hybrid_time_ms",
        "preparation_time_ms",
        "reranking_time_ms",
        "selection_time_ms",
        "total_time_ms"
    ]:

        print(f"{key}: {response[key]:.3f} ms")

    print(
        "Truncated pairs:",
        response["truncated_count"]
    )


def interactive_search():

    search_engine = AdaptiveSearch()

    print("\nWarming up retrieval pipeline...")

    search_engine.search(
        "Research paper retrieval warmup",
        top_k=1
    )

    print("\nScholarAI Adaptive Search")

    print("Type exit to quit.")

    while True:

        try:

            query = input("\nEnter query: ").strip()

            if query.casefold() in ("exit", "quit"):

                break

            if not query:

                continue

            response = search_engine.search(query)

            display_results(response)

        except ValueError as error:

            print("Error:", error)

        except (KeyboardInterrupt, EOFError):

            break


if __name__ == "__main__":

    interactive_search()
