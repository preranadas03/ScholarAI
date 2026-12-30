import re
import numpy as np

from rank_bm25 import BM25Okapi


def tokenize(text):

    return re.findall(
        r"\b\w+(?:[-_]\w+)*\b",
        text.casefold()
    )


def run_experiment():

    documents = [
        "LoRA reduces trainable parameters using low-rank matrices.",

        "QLoRA uses 4-bit quantization and low-rank adapters.",

        "BERT uses masked language modeling.",

        "RAG retrieves relevant documents before generation.",

        "The Transformer uses multi-head attention.",

        "Parameter-efficient fine-tuning reduces training costs."
    ]

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    bm25 = BM25Okapi(
        tokenized_documents,
        k1=1.5,
        b=0.75
    )

    queries = [
        "LoRA trainable parameters",
        "4-bit quantization",
        "multi-head attention",
        "parameter-efficient adaptation",
        "chocolate cake recipe"
    ]

    print("--- BM25 RETRIEVAL EXPERIMENT ---")

    print("\nTotal documents:", len(documents))

    print("\n--- TOKENIZED DOCUMENTS ---")

    for index, tokens in enumerate(
        tokenized_documents,
        start=1
    ):

        print(f"Document {index}: {tokens}")

    for query in queries:

        query_tokens = tokenize(query)

        scores = bm25.get_scores(query_tokens)

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        print("\n" + "=" * 60)

        print("Query:", query)

        print("Query tokens:", query_tokens)

        print("\nRanked results:")

        for rank, index in enumerate(
            ranked_indices,
            start=1
        ):

            print(
                f"Rank {rank} | "
                f"Score: {scores[index]:.4f}"
            )

            print(documents[index])

        print(
            "\nPositive-score documents:",
            int(np.sum(scores > 0))
        )


if __name__ == "__main__":

    run_experiment()
