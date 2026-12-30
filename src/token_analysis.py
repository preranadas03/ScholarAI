import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.embedding_model import load_embedding_model


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"


def analyze_token_lengths():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    model = load_embedding_model()

    tokenizer = model.tokenizer
    max_tokens = model.max_seq_length

    token_lengths = []
    oversized_chunks = []

    for chunk in chunks:

        token_ids = tokenizer.encode(
            chunk["text"],
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )

        token_count = len(token_ids)

        token_lengths.append(token_count)

        if token_count > max_tokens:
            oversized_chunks.append(
                (chunk["chunk_id"], token_count)
            )

    lengths = np.array(token_lengths)

    print("\n--- TOKEN LENGTH STATISTICS ---")

    print("Total chunks:", len(chunks))
    print("Model token limit:", max_tokens)
    print("Minimum tokens:", lengths.min())
    print("Maximum tokens:", lengths.max())
    print("Average tokens:", round(lengths.mean(), 2))
    print("Median tokens:", np.median(lengths))
    print("95th percentile:", round(np.percentile(lengths, 95), 2))

    print("\n--- TOKEN DISTRIBUTION ---")

    for threshold in [128, 256, 384, 512]:

        print(
            f"Chunks above {threshold} tokens:",
            np.sum(lengths > threshold)
        )

    print("\n--- VALIDATION ---")

    print("Oversized chunks:", len(oversized_chunks))
    print("All chunks within model limit:", len(oversized_chunks) == 0)

    if oversized_chunks:

        print("\n--- OVERSIZED CHUNKS ---")

        for chunk_id, token_count in oversized_chunks:
            print(chunk_id, token_count)

    print("\n--- FIVE LONGEST CHUNKS ---")

    longest_indices = np.argsort(lengths)[::-1][:5]

    for index in longest_indices:

        print(
            chunks[index]["chunk_id"],
            "| Tokens:", lengths[index],
            "| Characters:", chunks[index]["char_count"]
        )

    plt.figure(figsize=(10, 5))

    plt.hist(lengths, bins=30, edgecolor="black")

    plt.axvline(
        max_tokens,
        color="red",
        linestyle="--",
        label=f"Model limit: {max_tokens}"
    )

    plt.title("ScholarAI - Chunk Token Length Distribution")
    plt.xlabel("Number of tokens")
    plt.ylabel("Number of chunks")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        CHUNKS_FILE.parent / "token_distribution.png",
        dpi=150
    )

    print("\nToken distribution plot saved.")

    plt.show()


if __name__ == "__main__":
    analyze_token_lengths()
