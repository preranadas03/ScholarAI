import numpy as np

from src.embedding_model import load_embedding_model


def run_similarity_experiment():

    model = load_embedding_model()

    sentences = [
        "LoRA reduces the number of trainable parameters.",
        "Low-rank adaptation enables parameter-efficient fine-tuning.",
        "The weather is pleasant today."
    ]

    embeddings = model.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarity_matrix = embeddings @ embeddings.T

    print("\n--- INPUT SENTENCES ---")

    for i, sentence in enumerate(sentences):
        print(f"S{i + 1}: {sentence}")

    print("\n--- EMBEDDING SHAPE ---")
    print(embeddings.shape)

    print("\n--- SIMILARITY MATRIX ---")
    print(np.round(similarity_matrix, 4))

    print("\n--- PAIRWISE SIMILARITIES ---")

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):

            score = similarity_matrix[i, j]

            print(f"S{i + 1} vs S{j + 1}: {score:.4f}")

    print("\n--- VALIDATION ---")

    print(
        "Diagonal values equal to 1:",
        np.allclose(np.diag(similarity_matrix), 1.0)
    )

    print(
        "Matrix is symmetric:",
        np.allclose(similarity_matrix, similarity_matrix.T)
    )

    print(
        "Related sentences rank higher:",
        similarity_matrix[0, 1] > max(
            similarity_matrix[0, 2],
            similarity_matrix[1, 2]
        )
    )


if __name__ == "__main__":
    run_similarity_experiment()