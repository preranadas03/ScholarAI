import json
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed"
    / "validated_chunks.json"
)

DEFAULT_TOP_K = 5

K1 = 1.5
B = 0.75


def tokenize(text):

    return re.findall(
        r"\b\w+(?:[-_]\w+)*\b",
        text.casefold()
    )


class SparseSearch:

    def __init__(self):

        print("\n--- INITIALIZING SPARSE SEARCH ---")

        start_time = time.perf_counter()

        with open(
            CHUNKS_FILE,
            "r",
            encoding="utf-8-sig"
        ) as file:

            self.chunks = json.load(file)

        if not self.chunks:
            raise ValueError("No research chunks found.")

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in self.chunks
        ]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Duplicate chunk IDs.")

        self.tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=K1,
            b=B
        )

        build_time = (
            time.perf_counter() - start_time
        ) * 1000

        vocabulary = {
            token
            for document in self.tokenized_corpus
            for token in document
        }

        print("Available chunks:", len(self.chunks))

        print("Vocabulary size:", len(vocabulary))

        print(
            "Average passage length:",
            round(self.bm25.avgdl, 2),
            "tokens"
        )

        print("BM25 k1:", K1)
        print("BM25 b:", B)

        print(f"Initialization time: {build_time:.3f} ms")

        print("Sparse search initialized successfully.")


    def search(self, query, top_k=DEFAULT_TOP_K):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(
                "top_k must be a positive integer."
            )

        start_time = time.perf_counter()

        query_tokens = tokenize(query)

        tokenization_time = (
            time.perf_counter() - start_time
        )

        search_start = time.perf_counter()

        results = []

        if query_tokens:

            scores = self.bm25.get_scores(
                query_tokens
            )

            ranked_indices = np.argsort(
                -scores,
                kind="stable"
            )

            for index in ranked_indices:

                score = float(scores[index])

                if score <= 0:
                    break

                chunk = self.chunks[int(index)]

                results.append({
                    "rank": len(results) + 1,
                    "score": score,
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "text": chunk["text"]
                })

                if len(results) >= top_k:
                    break

        search_time = (
            time.perf_counter() - search_start
        )

        total_time = (
            time.perf_counter() - start_time
        )

        return {
            "query": query,
            "query_tokens": query_tokens,
            "results": results,
            "tokenization_time_ms": (
                tokenization_time * 1000
            ),
            "search_time_ms": search_time * 1000,
            "total_time_ms": total_time * 1000
        }


def display_results(response):

    print("\n" + "=" * 60)

    print("Query:", response["query"])

    print("Query tokens:", response["query_tokens"])

    print(
        "Retrieved passages:",
        len(response["results"])
    )

    if not response["results"]:

        print("No positive-score passages found.")

    for result in response["results"]:

        print("\n" + "-" * 60)

        print(
            f"Rank {result['rank']} | "
            f"BM25 score: {result['score']:.4f}"
        )

        print("Chunk ID:", result["chunk_id"])

        print("Source:", result["source"])

        print("PDF page:", result["page"])

        print("\nText:")

        print(result["text"][:500])

    print("\n--- PERFORMANCE ---")

    print(
        f"Tokenization: "
        f"{response['tokenization_time_ms']:.3f} ms"
    )

    print(
        f"BM25 search: "
        f"{response['search_time_ms']:.3f} ms"
    )

    print(
        f"Total retrieval: "
        f"{response['total_time_ms']:.3f} ms"
    )


def interactive_search():

    search_engine = SparseSearch()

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

    print("\nSparse search session ended.")


if __name__ == "__main__":

    interactive_search()
