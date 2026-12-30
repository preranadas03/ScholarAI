import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_embedding_model():

    print(f"Loading model: {MODEL_NAME}")
    print(f"Using device: {DEVICE}")

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE
    )

    print("Model loaded successfully.")

    return model


if __name__ == "__main__":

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

    print("\n--- MODEL INFORMATION ---")

    print("Model:", MODEL_NAME)
    print("Device:", model.device)
    print("Maximum sequence length:", model.max_seq_length)
    print("Embedding dimensions:",
          model.get_embedding_dimension())

    print("\n--- EMBEDDING INFORMATION ---")

    print("Number of sentences:", len(sentences))
    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)

    print("\n--- SAMPLE EMBEDDING ---")

    print(embeddings[0][:20])

    print("\n--- VECTOR NORMS ---")

    for i, embedding in enumerate(embeddings):

        norm = (embedding ** 2).sum() ** 0.5

        print(f"Sentence {i + 1}: {norm:.6f}")