from pathlib import Path
import pymupdf
import pymupdf4llm


BASE_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = BASE_DIR / "data" / "papers"


def load_pdf(pdf_path):

    pdf_path = Path(pdf_path)
    documents = []

    with pymupdf.open(pdf_path) as pdf:

        total_pages = len(pdf)

        page_chunks = pymupdf4llm.to_markdown(
            pdf,
            page_chunks=True,
            show_progress=False
        )

        for page_chunk in page_chunks:

            text = page_chunk["text"]

            if not text.strip():
                continue

            document = {
                "text": text,
                "source": pdf_path.name,
                "page": page_chunk["metadata"]["page"],
                "total_pages": total_pages
            }

            documents.append(document)

    return documents


def load_documents(folder_path=PAPERS_DIR):

    documents = []

    pdf_files = sorted(Path(folder_path).glob("*.pdf"))

    for pdf_path in pdf_files:

        try:
            pages = load_pdf(pdf_path)

            documents.extend(pages)

            print(
                f"Loaded: {pdf_path.name} | "
                f"Extracted pages: {len(pages)}"
            )

        except (RuntimeError, OSError, ValueError) as error:
            print(f"Error loading {pdf_path.name}: {error}")

    return documents


if __name__ == "__main__":

    documents = load_documents()

    print("\nTotal extracted pages:", len(documents))

    if documents:

        sample = documents[0]

        print("\n--- SAMPLE DOCUMENT ---")
        print("Source:", sample["source"])
        print("Page:", sample["page"])
        print("Total pages:", sample["total_pages"])
        print("\nExtracted text:\n")
        print(sample["text"][:1500])