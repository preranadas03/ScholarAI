import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.embedding_model import load_embedding_model


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "chunks.json"
OUTPUT_FILE = PROCESSED_DIR / "validated_chunks.json"

TARGET_TOKENS = 450
TOKEN_OVERLAP = 50


def count_tokens(text, tokenizer):

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )
    )


def validate_and_split_chunks(chunks, tokenizer, max_tokens):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=min(TARGET_TOKENS, max_tokens),
        chunk_overlap=TOKEN_OVERLAP,
        length_function=lambda text: count_tokens(text, tokenizer),
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    validated_chunks = []
    oversized_count = 0

    for chunk in chunks:

        token_count = count_tokens(chunk["text"], tokenizer)

        if token_count <= max_tokens:

            validated_chunks.append({
                **chunk,
                "token_count": token_count
            })

            continue

        oversized_count += 1

        print(f"\nSplitting: {chunk['chunk_id']}")
        print(f"Original tokens: {token_count}")

        subchunks = splitter.split_text(chunk["text"])

        for index, text in enumerate(subchunks):

            new_chunk = {
                **chunk,
                "chunk_id": f"{chunk['chunk_id']}_s{index}",
                "parent_chunk_id": chunk["chunk_id"],
                "subchunk_index": index,
                "text": text,
                "char_count": len(text),
                "token_count": count_tokens(text, tokenizer)
            }

            validated_chunks.append(new_chunk)

            print(
                f"Created: {new_chunk['chunk_id']} | "
                f"Tokens: {new_chunk['token_count']}"
            )

    return validated_chunks, oversized_count


def validate_final_chunks(chunks, tokenizer, max_tokens):

    if not chunks:
        raise ValueError("No chunks available.")

    chunk_ids = set()

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        if chunk_id in chunk_ids:
            raise ValueError(f"Duplicate ID: {chunk_id}")

        chunk_ids.add(chunk_id)

        if not chunk["text"].strip():
            raise ValueError(f"Empty chunk: {chunk_id}")

        actual_tokens = count_tokens(chunk["text"], tokenizer)

        if actual_tokens > max_tokens:
            raise ValueError(f"Oversized chunk: {chunk_id}")

        if actual_tokens != chunk["token_count"]:
            raise ValueError(f"Token count mismatch: {chunk_id}")

        if len(chunk["text"]) != chunk["char_count"]:
            raise ValueError(f"Character count mismatch: {chunk_id}")

        if not 1 <= chunk["page"] <= chunk["total_pages"]:
            raise ValueError(f"Invalid page: {chunk_id}")

    print("All final validation checks passed.")


def run_token_validation():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    model = load_embedding_model()

    tokenizer = model.tokenizer
    max_tokens = model.max_seq_length

    validated_chunks, oversized_count = validate_and_split_chunks(
        chunks,
        tokenizer,
        max_tokens
    )

    print("\n--- FINAL STATISTICS ---")

    print("Original chunks:", len(chunks))
    print("Oversized chunks corrected:", oversized_count)
    print("Final chunks:", len(validated_chunks))
    print(
        "Maximum token length:",
        max(chunk["token_count"] for chunk in validated_chunks)
    )

    print("\n--- FINAL VALIDATION ---")

    validate_final_chunks(
        validated_chunks,
        tokenizer,
        max_tokens
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            validated_chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nSaved validated chunks to: {OUTPUT_FILE}")


if __name__ == "__main__":
    run_token_validation()
