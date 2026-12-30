import json
import hashlib
import time
from pathlib import Path

import numpy as np

from src.embedding_model import load_embedding_model, MODEL_NAME


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHUNKS_FILE = PROCESSED_DIR / "validated_chunks.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
MANIFEST_FILE = PROCESSED_DIR / "embedding_manifest.json"

BATCH_SIZE = 32


def load_chunks():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks available.")

    return chunks


def generate_embeddings(chunks, model):

    texts = [chunk["text"] for chunk in chunks]

    print("\n--- GENERATING EMBEDDINGS ---")
    print("Total chunks:", len(texts))
    print("Batch size:", BATCH_SIZE)

    start_time = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype(np.float32, copy=False)

    elapsed_time = time.perf_counter() - start_time

    print("\nEmbedding generation completed.")
    print(f"Time taken: {elapsed_time:.2f} seconds")
    print(f"Chunks per second: {len(texts) / elapsed_time:.2f}")

    return embeddings


def validate_embeddings(embeddings, chunks, model):

    expected_shape = (
        len(chunks),
        model.get_embedding_dimension()
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Incorrect embedding shape.")

    if embeddings.dtype != np.float32:
        raise ValueError("Incorrect embedding data type.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinity.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalized.")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs.")

    print("\n--- EMBEDDING VALIDATION ---")
    print("Shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)
    print("All values finite:", True)
    print("All vectors normalized:", True)
    print("Unique chunk IDs:", True)
    print("Minimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())
    print("All embedding validation checks passed.")


def save_embeddings(embeddings, chunks, model, dataset_hash):

    np.save(EMBEDDINGS_FILE, embeddings)

    manifest = {
        "model_name": MODEL_NAME,
        "embedding_dimension": int(embeddings.shape[1]),
        "number_of_chunks": len(chunks),
        "dtype": str(embeddings.dtype),
        "normalized": True,
        "max_sequence_length": model.max_seq_length,
        "batch_size": BATCH_SIZE,
        "dataset_file": CHUNKS_FILE.name,
        "dataset_sha256": dataset_hash,
        "embeddings_sha256": hashlib.sha256(
            EMBEDDINGS_FILE.read_bytes()
        ).hexdigest(),
        "chunk_ids": [
            chunk["chunk_id"] for chunk in chunks
        ]
    }

    with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print("\n--- SAVED FILES ---")

    print("Embeddings:", EMBEDDINGS_FILE)
    print("Manifest:", MANIFEST_FILE)

    print(
        f"Embedding file size: "
        f"{EMBEDDINGS_FILE.stat().st_size / 1024**2:.3f} MiB"
    )


def run_embedding_pipeline():

    chunks = load_chunks()

    dataset_hash = hashlib.sha256(
        CHUNKS_FILE.read_bytes()
    ).hexdigest()

    model = load_embedding_model()

    for chunk in chunks:

        token_count = len(
            model.tokenizer.encode(
                chunk["text"],
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )
        )

        if token_count > model.max_seq_length:
            raise ValueError(
                f"Oversized chunk: {chunk['chunk_id']}"
            )

    embeddings = generate_embeddings(chunks, model)

    validate_embeddings(embeddings, chunks, model)

    save_embeddings(
        embeddings,
        chunks,
        model,
        dataset_hash
    )

    print("\n--- SAMPLE EMBEDDING ---")
    print("Chunk ID:", chunks[0]["chunk_id"])
    print("First 10 dimensions:", embeddings[0][:10])


if __name__ == "__main__":
    run_embedding_pipeline()
