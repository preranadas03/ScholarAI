import json
import hashlib
import time
from pathlib import Path

import faiss
import numpy as np

from src.embedding_model import MODEL_NAME


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHUNKS_FILE = PROCESSED_DIR / "validated_chunks.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
MANIFEST_FILE = PROCESSED_DIR / "embedding_manifest.json"
INDEX_FILE = PROCESSED_DIR / "research_index.faiss"


def calculate_hash(file_path):

    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()


def load_embedding_artifacts():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    embeddings = np.load(
        EMBEDDINGS_FILE,
        allow_pickle=False
    )

    if manifest["model_name"] != MODEL_NAME:
        raise ValueError("Embedding model mismatch.")

    if calculate_hash(CHUNKS_FILE) != manifest["dataset_sha256"]:
        raise ValueError("Dataset fingerprint mismatch.")

    if calculate_hash(EMBEDDINGS_FILE) != manifest["embeddings_sha256"]:
        raise ValueError("Embedding fingerprint mismatch.")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    if chunk_ids != manifest["chunk_ids"]:
        raise ValueError("Chunk ordering mismatch.")

    if len(chunks) != manifest["number_of_chunks"]:
        raise ValueError("Chunk count mismatch.")

    expected_shape = (
        len(chunks),
        manifest["embedding_dimension"]
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Embedding shape mismatch.")

    if embeddings.dtype != np.float32:
        raise ValueError("Invalid embedding data type.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid numerical values.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    ):
        raise ValueError("Embeddings are not normalized.")

    print("All artifact integrity checks passed.")

    return chunks, np.ascontiguousarray(embeddings)


def build_faiss_index(embeddings):

    dimensions = embeddings.shape[1]

    print("\n--- BUILDING FAISS INDEX ---")
    print("Index type: IndexFlatIP")
    print("Dimensions:", dimensions)

    start_time = time.perf_counter()

    index = faiss.IndexFlatIP(dimensions)

    index.add(embeddings)

    elapsed_time = time.perf_counter() - start_time

    print("Indexed vectors:", index.ntotal)
    print(f"Index build time: {elapsed_time:.6f} seconds")

    return index


def save_index(index):

    faiss.write_index(index, str(INDEX_FILE))

    print("\n--- INDEX SAVED ---")
    print("File:", INDEX_FILE)

    print(
        f"Index size: "
        f"{INDEX_FILE.stat().st_size / 1024**2:.3f} MiB"
    )


def validate_index(embeddings, chunks):

    index = faiss.read_index(str(INDEX_FILE))

    if index.ntotal != len(chunks):
        raise ValueError("Index vector count mismatch.")

    if index.d != embeddings.shape[1]:
        raise ValueError("Index dimension mismatch.")

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Incorrect similarity metric.")

    query = embeddings[0:1]

    scores, indices = index.search(query, 5)

    print("\n--- SELF-RETRIEVAL TEST ---")
    print("Query chunk:", chunks[0]["chunk_id"])

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        print(
            f"Rank {rank}: "
            f"{chunks[idx]['chunk_id']} | "
            f"Similarity: {score:.6f}"
        )

    self_matches = [
        score for score, idx in zip(scores[0], indices[0])
        if idx == 0
    ]

    self_retrieved = bool(self_matches)

    self_similarity_valid = (
        self_retrieved
        and np.isclose(self_matches[0], 1.0, atol=1e-5)
    )

    print("\n--- INDEX VALIDATION ---")
    print("Index loaded successfully:", True)
    print("Vector count:", index.ntotal)
    print("Dimensions:", index.d)
    print("Index trained:", index.is_trained)
    print("Original vector retrieved:", self_retrieved)
    print("Self-similarity equals 1:", self_similarity_valid)

    if not self_similarity_valid:
        raise ValueError("Self-retrieval validation failed.")

    print("All index validation checks passed.")


def run_indexing_pipeline():

    chunks, embeddings = load_embedding_artifacts()

    index = build_faiss_index(embeddings)

    save_index(index)

    validate_index(embeddings, chunks)


if __name__ == "__main__":
    run_indexing_pipeline()
