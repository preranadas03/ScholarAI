import time

from src.semantic_search import SemanticSearch
from src.sparse_search import SparseSearch


DEFAULT_TOP_K = 5
CANDIDATE_DEPTH = 20
RRF_CONSTANT = 60


def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    constant=RRF_CONSTANT,
    dense_weight=1.0,
    sparse_weight=1.0
):

    if constant <= 0:
        raise ValueError("RRF constant must be positive.")

    if dense_weight < 0 or sparse_weight < 0:
        raise ValueError("Weights cannot be negative.")

    if dense_weight + sparse_weight == 0:
        raise ValueError("At least one weight must be positive.")

    fused = {}

    rankings = [
        ("dense", dense_results, dense_weight),
        ("sparse", sparse_results, sparse_weight)
    ]

    for method, results, weight in rankings:

        seen = set()

        for rank, result in enumerate(
            results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            if chunk_id not in fused:

                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "source": result["source"],
                    "page": result["page"],
                    "text": result["text"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None
                }

            entry = fused[chunk_id]

            entry["rrf_score"] += (
                weight / (constant + rank)
            )

            entry[f"{method}_rank"] = rank

            entry[f"{method}_score"] = result["score"]

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["chunk_id"]
        )
    )

    for rank, item in enumerate(ranked, start=1):

        item["rank"] = rank

        item["score"] = item["rrf_score"]

        item["retrieved_by"] = [
            method
            for method in ("dense", "sparse")
            if item[f"{method}_rank"] is not None
        ]

    return ranked


class HybridSearch:

    def __init__(
        self,
        candidate_depth=CANDIDATE_DEPTH,
        rrf_constant=RRF_CONSTANT
    ):

        if not isinstance(candidate_depth, int):
            raise ValueError("Candidate depth must be an integer.")

        if candidate_depth < 1:
            raise ValueError("Candidate depth must be positive.")

        if rrf_constant <= 0:
            raise ValueError("RRF constant must be positive.")

        print("\n--- INITIALIZING HYBRID SEARCH ---")

        self.dense = SemanticSearch()

        self.sparse = SparseSearch()

        dense_chunks = {
            chunk["chunk_id"]: (
                chunk["source"],
                chunk["page"],
                chunk["text"]
            )
            for chunk in self.dense.chunks
        }

        sparse_chunks = {
            chunk["chunk_id"]: (
                chunk["source"],
                chunk["page"],
                chunk["text"]
            )
            for chunk in self.sparse.chunks
        }

        if dense_chunks != sparse_chunks:
            raise ValueError(
                "Dense and sparse corpora do not match."
            )

        self.candidate_depth = candidate_depth

        self.rrf_constant = rrf_constant

        print("\nCorpus consistency verified.")

        print("Available chunks:", len(dense_chunks))

        print("Candidate depth:", self.candidate_depth)

        print("RRF constant:", self.rrf_constant)

        print("Hybrid search initialized successfully.")


    def search(self, query, top_k=DEFAULT_TOP_K):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(
                "top_k must be a positive integer."
            )

        depth = max(self.candidate_depth, top_k)

        start_time = time.perf_counter()

        dense_response = self.dense.search(
            query,
            top_k=depth
        )

        sparse_response = self.sparse.search(
            query,
            top_k=depth
        )

        fusion_start = time.perf_counter()

        fused_results = reciprocal_rank_fusion(
            dense_response["results"],
            sparse_response["results"],
            constant=self.rrf_constant
        )

        fusion_time = (
            time.perf_counter() - fusion_start
        ) * 1000

        dense_ids = {
            item["chunk_id"]
            for item in dense_response["results"]
        }

        sparse_ids = {
            item["chunk_id"]
            for item in sparse_response["results"]
        }

        return {
            "query": query,
            "results": fused_results[:top_k],
            "all_candidates": fused_results,

            "dense_candidate_count": len(dense_ids),

            "sparse_candidate_count": len(sparse_ids),

            "shared_candidate_count": len(
                dense_ids & sparse_ids
            ),

            "unique_candidate_count": len(fused_results),

            "dense_time_ms": (
                dense_response["total_time_ms"]
            ),

            "sparse_time_ms": (
                sparse_response["total_time_ms"]
            ),

            "fusion_time_ms": fusion_time,

            "total_time_ms": (
                time.perf_counter() - start_time
            ) * 1000
        }


def display_results(response):

    print("\n" + "=" * 60)

    print("Query:", response["query"])

    print("\n--- CANDIDATE ANALYSIS ---")

    print(
        "Dense candidates:",
        response["dense_candidate_count"]
    )

    print(
        "Sparse candidates:",
        response["sparse_candidate_count"]
    )

    print(
        "Shared candidates:",
        response["shared_candidate_count"]
    )

    print(
        "Unique fused candidates:",
        response["unique_candidate_count"]
    )

    for result in response["results"]:

        print("\n" + "-" * 60)

        print(
            f"Rank {result['rank']} | "
            f"RRF score: {result['rrf_score']:.6f}"
        )

        print("Chunk ID:", result["chunk_id"])

        print("Source:", result["source"])

        print("PDF page:", result["page"])

        print("Dense rank:", result["dense_rank"])

        print("BM25 rank:", result["sparse_rank"])

        print("Dense score:", result["dense_score"])

        print("BM25 score:", result["sparse_score"])

        print("Retrieved by:", result["retrieved_by"])

        print("\nText:")

        print(result["text"][:500])

    print("\n--- PERFORMANCE ---")

    for name in [
        "dense_time_ms",
        "sparse_time_ms",
        "fusion_time_ms",
        "total_time_ms"
    ]:

        print(f"{name}: {response[name]:.3f} ms")


def interactive_search():

    search_engine = HybridSearch()

    print("\nEnter a research question.")

    print("Type 'exit' or 'quit' to stop.")

    try:

        while True:

            query = input("\nYour query: ").strip()

            if query.lower() in ("exit", "quit"):
                break

            if not query:
                continue

            response = search_engine.search(query)

            display_results(response)

    except (KeyboardInterrupt, EOFError):

        print("\nSession interrupted.")

    print("\nHybrid search session ended.")


if __name__ == "__main__":

    interactive_search()

