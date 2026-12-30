from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_loader import load_documents
from src.preprocessing import preprocess_documents


CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def chunk_documents(
    documents,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:

        text_chunks = text_splitter.split_text(
            document["text"]
        )

        for chunk_index, chunk_text in enumerate(text_chunks):

            if not chunk_text.strip():
                continue

            chunk = {
                "chunk_id": (
                    f"{document['source']}_"
                    f"p{document['page']}_"
                    f"c{chunk_index}"
                ),
                "text": chunk_text,
                "source": document["source"],
                "page": document["page"],
                "total_pages": document["total_pages"],
                "chunk_index": chunk_index,
                "char_count": len(chunk_text)
            }

            chunks.append(chunk)

    return chunks


if __name__ == "__main__":

    documents = load_documents()

    processed_documents = preprocess_documents(documents)

    chunks = chunk_documents(processed_documents)

    print("\n--- CHUNKING STATISTICS ---")

    print("Total documents:", len(processed_documents))
    print("Total chunks:", len(chunks))
    print("Configured chunk size:", CHUNK_SIZE)
    print("Configured chunk overlap:", CHUNK_OVERLAP)

    if chunks:

        lengths = [
            chunk["char_count"] for chunk in chunks
        ]

        print("Minimum chunk length:", min(lengths))
        print("Maximum chunk length:", max(lengths))
        print(
            "Average chunk length:",
            round(sum(lengths) / len(lengths), 2)
        )

        print("\n--- SAMPLE CHUNK ---")

        sample = chunks[0]

        for key, value in sample.items():

            if key != "text":
                print(f"{key}: {value}")

        print("\nChunk text:\n")
        print(sample["text"])