import time
import json
import requests
import pymupdf

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

PAPERS_DIR = BASE_DIR / "data" / "papers"

MANIFEST_FILE = BASE_DIR / "data" / "corpus_manifest.json"


PAPERS = {
    "transformer": "1706.03762",
    "bert": "1810.04805",
    "rag": "2005.11401",
    "lora": "2106.09685",
    "qlora": "2305.14314",
    "roformer": "2104.09864",
    "flashattention": "2205.14135",
    "transformer_xl": "1901.02860",
    "gpt3": "2005.14165",
    "roberta": "1907.11692",
    "t5": "1910.10683",
    "dpr": "2004.04906",
    "colbert": "2004.12832",
    "realm": "2002.08909",
    "self_rag": "2310.11511",
    "adalora": "2303.10512",
    "prefix_tuning": "2101.00190",
    "adapterhub": "2007.07779",
    "gptq": "2210.17323",
    "awq": "2306.00978"
}


def inspect_pdf(path):

    with pymupdf.open(path) as document:

        if not document.is_pdf:

            raise ValueError("File is not a valid PDF.")

        if len(document) == 0:

            raise ValueError("PDF contains no pages.")

        return len(document)


def download_paper(name, arxiv_id, session):

    destination = PAPERS_DIR / f"{name}.pdf"

    temporary = PAPERS_DIR / f"{name}.pdf.part"

    url = f"https://arxiv.org/pdf/{arxiv_id}"

    if destination.exists():

        pages = inspect_pdf(destination)

        return {
            "filename": destination.name,
            "arxiv_id": arxiv_id,
            "url": url,
            "pages": pages,
            "size_bytes": destination.stat().st_size,
            "status": "existing"
        }

    for attempt in range(1, 4):

        try:

            print(
                f"Downloading {name} "
                f"(attempt {attempt}/3)..."
            )

            with session.get(
                url,
                timeout=(15, 120),
                stream=True
            ) as response:

                response.raise_for_status()

                with temporary.open("wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=65536
                    ):

                        if chunk:

                            file.write(chunk)

            with temporary.open("rb") as file:

                if file.read(5) != b"%PDF-":

                    raise ValueError(
                        "Downloaded file is not a PDF."
                    )

            pages = inspect_pdf(temporary)

            temporary.replace(destination)

            return {
                "filename": destination.name,
                "arxiv_id": arxiv_id,
                "url": url,
                "pages": pages,
                "size_bytes": destination.stat().st_size,
                "status": "downloaded"
            }

        except Exception as error:

            temporary.unlink(missing_ok=True)

            print(
                f"Attempt failed: "
                f"{type(error).__name__}: {error}"
            )

            if attempt < 3:

                time.sleep(5 * attempt)

    raise RuntimeError(
        f"Unable to download {name}."
    )


def main():

    PAPERS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    failures = []

    start = time.perf_counter()

    print("\n--- SCHOLARAI CORPUS EXPANSION ---")

    print("Target papers:", len(PAPERS))

    with requests.Session() as session:

        session.headers.update({
            "User-Agent": "ScholarAI-ResearchProject/1.0"
        })

        for index, (name, arxiv_id) in enumerate(
            PAPERS.items(), start=1
        ):

            print(
                f"\n[{index}/{len(PAPERS)}] {name}"
            )

            try:

                record = download_paper(
                    name,
                    arxiv_id,
                    session
                )

                records.append(record)

                print("Status:", record["status"])

                print("Pages:", record["pages"])

                print(
                    f"Size: "
                    f"{record['size_bytes'] / 1048576:.2f} MiB"
                )

                if record["status"] == "downloaded":

                    time.sleep(3)

            except Exception as error:

                failures.append({
                    "name": name,
                    "arxiv_id": arxiv_id,
                    "error": str(error)
                })

                print("FAILED:", error)

    summary = {
        "corpus_version": "v2",
        "target_papers": len(PAPERS),
        "successful_papers": len(records),
        "existing_papers": sum(
            r["status"] == "existing"
            for r in records
        ),
        "new_downloads": sum(
            r["status"] == "downloaded"
            for r in records
        ),
        "failed_papers": len(failures),
        "total_pages": sum(
            r["pages"] for r in records
        ),
        "total_size_mib": sum(
            r["size_bytes"] for r in records
        ) / 1048576,
        "runtime_seconds": (
            time.perf_counter() - start
        )
    }

    manifest = {
        "summary": summary,
        "papers": records,
        "failures": failures
    }

    MANIFEST_FILE.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print("\n--- CORPUS EXPANSION SUMMARY ---")

    print(json.dumps(summary, indent=2))

    print("\nManifest saved:", MANIFEST_FILE)

    if failures:

        print(
            "\nSome downloads failed. "
            "Rerun the script to retry missing papers."
        )

    else:

        print("\nCorpus expansion completed successfully.")


if __name__ == "__main__":

    main()
