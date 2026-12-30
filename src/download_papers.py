from pathlib import Path
import requests


BASE_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = BASE_DIR / "data" / "papers"

PAPERS = {
    "transformer": "https://arxiv.org/pdf/1706.03762",
    "bert": "https://arxiv.org/pdf/1810.04805",
    "rag": "https://arxiv.org/pdf/2005.11401",
    "lora": "https://arxiv.org/pdf/2106.09685",
    "qlora": "https://arxiv.org/pdf/2305.14314"
}


def download_papers():

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    for name, url in PAPERS.items():

        file_path = PAPERS_DIR / f"{name}.pdf"

        if file_path.exists():
            print(f"Already exists: {name}.pdf")
            continue

        try:
            print(f"Downloading {name}...")

            response = requests.get(url, timeout=60)
            response.raise_for_status()

            if not response.content.startswith(b"%PDF"):
                raise ValueError("Invalid PDF file")

            file_path.write_bytes(response.content)

            print(f"Downloaded: {name}.pdf")

        except (requests.RequestException, ValueError, OSError) as error:
            print(f"Failed to download {name}: {error}")


if __name__ == "__main__":
    download_papers()