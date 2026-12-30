import numpy as np

from src.embedding_model import load_embedding_model


QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def run_retrieval_experiment():

    model = load_embedding_model()

    query = "How does LoRA reduce the cost of fine-tuning?"

    passages = [
        "LoRA freezes pretrained model weights and introduces trainable low-rank matrices, reducing the number of parameters required for fine-tuning.",

        "BERT uses bidirectional self-attention to learn contextual representations of text.",

        "Retrieval-augmented generation combines external knowledge retrieval with language model generation.",

        "QLoRA uses quantization and low-rank adapters to reduce memory requirements during fine-tuning.",

        "The weather is pleasant today."
    ]

    document_embeddings = model.encode(
        passages,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = model.encode(
        QUERY_PREFIX + query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores = document_embeddings @ query_embedding

    ranked_indices = np.argsort(scores)[::-1]

    print("\n--- USER QUERY ---")
    print(query)

    print("\n--- EMBEDDING SHAPES ---")
    print("Query:", query_embedding.shape)
    print("Documents:", document_embeddings.shape)

    print("\n--- RANKED RETRIEVAL RESULTS ---")

    for rank, index in enumerate(ranked_indices, start=1):

        print(f"\nRank {rank}")
        print(f"Passage: {index + 1}")
        print(f"Similarity: {scores[index]:.4f}")
        print(f"Text: {passages[index]}")

    print("\n--- VALIDATION ---")

    print(
        "LoRA passage ranked first:",
        ranked_indices[0] == 0
    )

    print(
        "LoRA and QLoRA in top two:",
        set(ranked_indices[:2]) == {0, 3}
    )


if __name__ == "__main__":
    run_retrieval_experiment()
