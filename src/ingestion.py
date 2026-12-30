import json
from pathlib import Path
from collections import Counter

from src.document_loader import load_documents
from src.preprocessing import preprocess_documents
from src.chunking import chunk_documents, CHUNK_SIZE


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "chunks.json"


def filter_chunks(chunks):

    filtered_chunks = []
    removed_chunks = []

    for chunk in chunks:

        text = chunk["text"].strip()

        # Remove isolated page-number artifacts
        if text == str(chunk["page"]):

            removed_chunks.append(chunk)
            continue

        filtered_chunks.append(chunk)

    return filtered_chunks, removed_chunks


def validate_chunks(chunks):

    if not chunks:
        raise ValueError("No chunks available.")

    chunk_ids = set()

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        if chunk_id in chunk_ids:
            raise ValueError(
                f"Duplicate chunk ID: {chunk_id}"
            )

        chunk_ids.add(chunk_id)

        if not chunk["text"].strip():
            raise ValueError(
                f"Empty chunk: {chunk_id}"
            )

        if len(chunk["text"]) > CHUNK_SIZE:
            raise ValueError(
                f"Oversized chunk: {chunk_id}"
            )

        if not 1 <= chunk["page"] <= chunk["total_pages"]:
            raise ValueError(
                f"Invalid page number: {chunk_id}"
            )

        if len(chunk["text"]) != chunk["char_count"]:
            raise ValueError(
                f"Incorrect character count: {chunk_id}"
            )

    print("All chunk validation checks passed.")


def save_chunks(chunks, output_path=OUTPUT_FILE):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nSaved chunks to: {output_path}")

    file_size = output_path.stat().st_size / 1024

    print(f"File size: {file_size:.2f} KB")


def run_ingestion():

    print("\n--- STARTING DOCUMENT INGESTION ---\n")

    documents = load_documents()

    processed_documents = preprocess_documents(documents)

    chunks = chunk_documents(processed_documents)

    filtered_chunks, removed_chunks = filter_chunks(chunks)

    print("\n--- REMOVED CHUNKS ---")

    for chunk in removed_chunks:

        print(
            f"{chunk['chunk_id']}: "
            f"{repr(chunk['text'])}"
        )

    print("\n--- FINAL INGESTION STATISTICS ---")

    print("Total extracted pages:", len(documents))

    print("Original chunks:", len(chunks))

    print("Removed chunks:", len(removed_chunks))

    print("Final chunks:", len(filtered_chunks))

    print("\n--- VALIDATION ---")

    validate_chunks(filtered_chunks)

    print("\n--- FINAL CHUNKS PER PAPER ---")

    paper_counts = Counter(
        chunk["source"] for chunk in filtered_chunks
    )

    for source, count in sorted(paper_counts.items()):

        print(f"{source}: {count}")

    save_chunks(filtered_chunks)

    return filtered_chunks


if __name__ == "__main__":

    run_ingestion()