import time

import numpy as np
import torch

from src.hybrid_search import HybridSearch

from src.reranker_model import (
    load_reranker,
    BATCH_SIZE,
    MAX_SEQUENCE_LENGTH
)


DEFAULT_TOP_K = 5


class RerankedSearch:

    def __init__(self):

        print("\n--- INITIALIZING RERANKED SEARCH ---")

        self.hybrid = HybridSearch()

        self.reranker = load_reranker()

        self.tokenizer = self.reranker.tokenizer

        self.max_length = MAX_SEQUENCE_LENGTH

        print("\nReranked search initialized successfully.")


    def prepare_pairs(self, query, candidates):

        pairs = []

        token_counts = []

        truncated_count = 0

        query_tokens = self.tokenizer.encode(
            query,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        special_tokens = (
            self.tokenizer.num_special_tokens_to_add(
                pair=True
            )
        )

        passage_budget = (
            self.max_length
            - len(query_tokens)
            - special_tokens
        )

        if passage_budget < 1:

            raise ValueError(
                "Query exceeds reranker token budget."
            )

        for candidate in candidates:

            passage = candidate["text"]

            passage_tokens = self.tokenizer.encode(
                passage,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            )

            original_length = (
                len(query_tokens)
                + len(passage_tokens)
                + special_tokens
            )

            token_counts.append(original_length)

            if len(passage_tokens) > passage_budget:

                truncated_count += 1

                passage = self.tokenizer.decode(
                    passage_tokens[:passage_budget],
                    skip_special_tokens=True
                )

            pairs.append((query, passage))

        return pairs, token_counts, truncated_count


    def search(self, query, top_k=DEFAULT_TOP_K):

        query = query.strip()

        if not query:

            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        start_time = time.perf_counter()

        hybrid_response = self.hybrid.search(
            query,
            top_k=top_k
        )

        candidates = hybrid_response["all_candidates"]

        preparation_start = time.perf_counter()

        pairs, token_counts, truncated_count = (
            self.prepare_pairs(query, candidates)
        )

        preparation_time = (
            time.perf_counter() - preparation_start
        ) * 1000

        inference_start = time.perf_counter()

        if pairs:

            scores = self.reranker.predict(
                pairs,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                activation_fn=torch.nn.Identity()
            )

            scores = np.asarray(scores).reshape(-1)

        else:

            scores = np.array([], dtype=np.float32)

        inference_time = (
            time.perf_counter() - inference_start
        ) * 1000

        if len(scores) != len(candidates):

            raise ValueError(
                "Reranker score count mismatch."
            )

        if not np.isfinite(scores).all():

            raise ValueError(
                "Non-finite reranker scores."
            )

        sorting_start = time.perf_counter()

        reranked = []

        for candidate, score, token_count in zip(
            candidates,
            scores,
            token_counts
        ):

            result = candidate.copy()

            result["hybrid_rank"] = candidate["rank"]

            result["reranker_score"] = float(score)

            result["score"] = float(score)

            result["pair_token_count"] = token_count

            result["reranker_truncated"] = (
                token_count > self.max_length
            )

            reranked.append(result)

        reranked.sort(
            key=lambda item: (
                -item["reranker_score"],
                item["hybrid_rank"]
            )
        )

        for rank, result in enumerate(
            reranked,
            start=1
        ):

            result["rank"] = rank

        sorting_time = (
            time.perf_counter() - sorting_start
        ) * 1000

        total_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "query": query,

            "results": reranked[:top_k],

            "all_candidates": reranked,

            "candidate_count": len(candidates),

            "truncated_count": truncated_count,

            "max_pair_tokens": max(
                token_counts,
                default=0
            ),

            "hybrid_time_ms": (
                hybrid_response["total_time_ms"]
            ),

            "preparation_time_ms": preparation_time,

            "reranking_time_ms": inference_time,

            "sorting_time_ms": sorting_time,

            "total_time_ms": total_time
        }


def display_results(response):

    print("\n" + "=" * 60)

    print("Query:", response["query"])

    print("\n--- CANDIDATE ANALYSIS ---")

    print(
        "Candidates reranked:",
        response["candidate_count"]
    )

    print(
        "Maximum original pair tokens:",
        response["max_pair_tokens"]
    )

    print(
        "Truncated pairs:",
        response["truncated_count"]
    )

    for result in response["results"]:

        print("\n" + "-" * 60)

        print(
            f"Rank {result['rank']} | "
            f"Relevance logit: "
            f"{result['reranker_score']:.4f}"
        )

        print("Chunk ID:", result["chunk_id"])

        print("Source:", result["source"])

        print("PDF page:", result["page"])

        print("Original hybrid rank:", result["hybrid_rank"])

        print("Dense rank:", result["dense_rank"])

        print("BM25 rank:", result["sparse_rank"])

        print("RRF score:", result["rrf_score"])

        print("Pair tokens:", result["pair_token_count"])

        print("Truncated:", result["reranker_truncated"])

        print("\nText:")

        print(result["text"][:500])

    print("\n--- PERFORMANCE ---")

    for name in [
        "hybrid_time_ms",
        "preparation_time_ms",
        "reranking_time_ms",
        "sorting_time_ms",
        "total_time_ms"
    ]:

        print(f"{name}: {response[name]:.3f} ms")

    if torch.cuda.is_available():

        print(
            "Allocated GPU memory:",
            round(
                torch.cuda.memory_allocated()
                / 1024**2,
                2
            ),
            "MiB"
        )

        print(
            "Reserved GPU memory:",
            round(
                torch.cuda.memory_reserved()
                / 1024**2,
                2
            ),
            "MiB"
        )


def interactive_search():

    search_engine = RerankedSearch()

    print("\nWarming up retrieval and reranking...")

    search_engine.search(
        "Research paper retrieval warmup",
        top_k=1
    )

    print("\nEnter a research question.")

    print("Type 'exit' or 'quit' to stop.")

    try:

        while True:

            query = input("\nYour query: ").strip()

            if query.lower() in ("exit", "quit"):

                break

            if not query:

                continue

            try:

                response = search_engine.search(query)

                display_results(response)

            except ValueError as error:

                print("Error:", error)

    except (KeyboardInterrupt, EOFError):

        print("\nSession interrupted.")

    print("\nReranked search session ended.")


if __name__ == "__main__":

    interactive_search()
