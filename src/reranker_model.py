import time

import torch
import numpy as np

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_SEQUENCE_LENGTH = 512

BATCH_SIZE = 8


def load_reranker():

    print("\n--- LOADING CROSS-ENCODER ---")

    print("Model:", MODEL_NAME)

    print("Device:", DEVICE)

    start_time = time.perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        device=DEVICE,
        max_length=MAX_SEQUENCE_LENGTH
    )

    elapsed = time.perf_counter() - start_time

    print("Model loaded successfully.")

    print("Maximum sequence length:", model.max_length)

    print("Batch size:", BATCH_SIZE)

    print(f"Loading time: {elapsed:.3f} seconds")

    return model


def test_reranker():

    model = load_reranker()

    query = "How does LoRA reduce trainable parameters?"

    passages = [
        (
            "LoRA freezes pretrained model weights "
            "and trains low-rank decomposition matrices "
            "to represent weight updates."
        ),
        (
            "QLoRA reduces memory consumption by "
            "quantizing pretrained model weights to "
            "4-bit precision and training LoRA adapters."
        ),
        (
            "Large language models contain millions "
            "or billions of trainable parameters."
        ),
        (
            "The Transformer architecture uses "
            "multi-head self-attention."
        ),
        (
            "Chocolate cake is prepared using flour, "
            "sugar, cocoa powder and eggs."
        )
    ]

    pairs = [
        (query, passage)
        for passage in passages
    ]

    print("\nWarming up cross-encoder...")

    model.predict(
        [pairs[0]],
        show_progress_bar=False
    )

    start_time = time.perf_counter()

    scores = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        activation_fn=torch.nn.Identity()
    )

    elapsed = time.perf_counter() - start_time

    scores = np.asarray(scores).reshape(-1)

    if len(scores) != len(passages):

        raise ValueError("Unexpected score count.")

    if not np.isfinite(scores).all():

        raise ValueError("Non-finite reranker scores.")

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    print("\n--- CROSS-ENCODER EXPERIMENT ---")

    print("Query:", query)

    for rank, index in enumerate(
        ranked_indices,
        start=1
    ):

        print("\n" + "-" * 60)

        print(
            f"Rank {rank} | "
            f"Relevance logit: {scores[index]:.4f}"
        )

        print("Passage:", passages[index])

    print("\n--- PERFORMANCE ---")

    print("Passages scored:", len(passages))

    print(f"Total inference: {elapsed * 1000:.3f} ms")

    print(
        f"Average time per passage: "
        f"{elapsed * 1000 / len(passages):.3f} ms"
    )

    if DEVICE == "cuda":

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

    print("\nCross-encoder experiment completed.")


if __name__ == "__main__":

    test_reranker()
