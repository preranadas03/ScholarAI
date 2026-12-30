import re
import unicodedata

from src.document_loader import load_documents


def clean_text(text):

    # Step 1: Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Step 2: Standardize newline characters
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Step 3: Replace non-breaking spaces
    text = text.replace("\u00a0", " ")

    # Step 4: Remove excessive horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Step 5: Remove whitespace around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Step 6: Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Step 7: Remove leading and trailing whitespace
    text = text.strip()

    return text


def preprocess_documents(documents):

    processed_documents = []

    for document in documents:

        cleaned_text = clean_text(document["text"])

        if not cleaned_text:
            continue

        processed_document = {
            **document,
            "text": cleaned_text
        }

        processed_documents.append(processed_document)

    return processed_documents


if __name__ == "__main__":

    documents = load_documents()

    processed_documents = preprocess_documents(documents)

    original_chars = sum(
        len(doc["text"]) for doc in documents
    )

    processed_chars = sum(
        len(doc["text"]) for doc in processed_documents
    )

    print("\n--- PREPROCESSING STATISTICS ---")

    print("Original documents:", len(documents))
    print("Processed documents:", len(processed_documents))
    print("Original characters:", original_chars)
    print("Processed characters:", processed_chars)
    print("Characters removed:", original_chars - processed_chars)

    if processed_documents:

        print("\n--- BEFORE PREPROCESSING ---\n")
        print(documents[0]["text"][:1000])

        print("\n--- AFTER PREPROCESSING ---\n")
        print(processed_documents[0]["text"][:1000])
        