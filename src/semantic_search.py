import time

import faiss
import numpy as np

from src.embedding_model import load_embedding_model

from src.vector_index import (
    INDEX_FILE,
    load_embedding_artifacts
)


QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

DEFAULT_TOP_K = 5


class SemanticSearch:

    def __init__(self):

        print("\n--- INITIALIZING SEMANTIC SEARCH ---")

        self.chunks, embeddings = load_embedding_artifacts()

        self.index = faiss.read_index(str(INDEX_FILE))

        self.model = load_embedding_model()

        if self.index.ntotal != len(self.chunks):
            raise ValueError("Index vector count mismatch.")

        if self.index.d != self.model.get_embedding_dimension():
            raise ValueError("Embedding dimension mismatch.")

        if self.index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Incorrect similarity metric.")

        indexed_vectors = self.index.reconstruct_n(
            0, self.index.ntotal
        )

        if not np.array_equal(indexed_vectors, embeddings):
            raise ValueError("Index and embeddings mismatch.")

        print("\nSemantic search initialized successfully.")
        print("Available chunks:", len(self.chunks))
        print("Embedding dimensions:", self.index.d)


    def encode_query(self, query):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        query_text = QUERY_PREFIX + query

        token_count = len(
            self.model.tokenizer.encode(
                query_text,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )
        )

        if token_count > self.model.max_seq_length:
            raise ValueError("Query exceeds model token limit.")

        embedding = self.model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.ascontiguousarray(
            embedding, dtype=np.float32
        )


    def search(self, query, top_k=DEFAULT_TOP_K):

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        top_k = min(top_k, self.index.ntotal)

        start_time = time.perf_counter()

        query_embedding = self.encode_query(query)

        encoding_time = time.perf_counter() - start_time

        search_start = time.perf_counter()

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        search_time = time.perf_counter() - search_start

        results = []

        for rank, (score, index) in enumerate(
            zip(scores[0], indices[0]),
            start=1
        ):

            if index < 0:
                continue

            chunk = self.chunks[int(index)]

            result = {
                "rank": rank,
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"]
            }

            results.append(result)

        return {
            "query": query,
            "results": results,
            "encoding_time_ms": encoding_time * 1000,
            "search_time_ms": search_time * 1000,
            "total_time_ms": (
                time.perf_counter() - start_time
            ) * 1000
        }


def display_results(response):

    print("\n" + "=" * 70)
    print("QUERY:", response["query"])
    print("=" * 70)

    for result in response["results"]:

        print(f"\nRank: {result['rank']}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"PDF page: {result['page']}")
        print(f"Chunk ID: {result['chunk_id']}")

        print("\nRetrieved text:")
        print(result["text"])

        print("-" * 70)

    print("\n--- RETRIEVAL PERFORMANCE ---")

    print(
        f"Query encoding: "
        f"{response['encoding_time_ms']:.3f} ms"
    )

    print(
        f"FAISS search: "
        f"{response['search_time_ms']:.3f} ms"
    )

    print(
        f"Total retrieval time: "
        f"{response['total_time_ms']:.3f} ms"
    )


def interactive_search():

    search_engine = SemanticSearch()

    print("\n" + "=" * 70)
    print("ScholarAI - Interactive Semantic Search")
    print("Type 'exit' to quit.")
    print("=" * 70)

    while True:

        try:

            query = input("\nEnter your research question: ").strip()

            if query.lower() in {"exit", "quit"}:
                print("Exiting ScholarAI.")
                break

            if not query:
                print("Please enter a valid question.")
                continue

            response = search_engine.search(
                query,
                top_k=DEFAULT_TOP_K
            )

            display_results(response)

        except ValueError as error:

            print(f"Error: {error}")

        except (KeyboardInterrupt, EOFError):

            print("\nExiting ScholarAI.")
            break


if __name__ == "__main__":
    interactive_search()
