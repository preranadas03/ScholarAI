import json
from pathlib import Path
from collections import defaultdict


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = (
    BASE_DIR / "data" / "processed"
    / "validated_chunks.json"
)

QUESTIONS_FILE = (
    BASE_DIR / "data" / "evaluation"
    / "independent_questions.json"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "evaluation"
    / "annotation"
)


def main():

    chunks = json.loads(
        CHUNKS_FILE.read_text(encoding="utf-8-sig")
    )

    questions = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8-sig")
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    grouped_chunks = defaultdict(list)

    grouped_questions = defaultdict(list)

    for chunk in chunks:

        grouped_chunks[chunk["source"]].append(chunk)

    for question in questions:

        for source in question["expected_sources"]:

            grouped_questions[source].append(question)

    for source, passages in sorted(
        grouped_chunks.items()
    ):

        passages.sort(
            key=lambda c: (
                c["page"],
                c["chunk_index"],
                c.get("subchunk_index", 0)
            )
        )

        lines = [
            f"# Research paper: {source}",
            "",
            f"Total chunks: {len(passages)}",
            "",
            "## Associated evaluation questions",
            ""
        ]

        for question in grouped_questions[source]:

            lines.append(
                f'{question["id"]}: '
                f'{question["question"]}'
            )

        lines.extend([
            "",
            "## Complete extracted evidence",
            ""
        ])

        for chunk in passages:

            lines.extend([
                "-" * 70,
                f'Chunk ID: {chunk["chunk_id"]}',
                f'PDF page: {chunk["page"]}',
                f'Tokens: {chunk["token_count"]}',
                "",
                chunk["text"],
                ""
            ])

        output_file = (
            OUTPUT_DIR
            / f"{Path(source).stem}_evidence.txt"
        )

        output_file.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        print(
            f"{source}: "
            f"{len(passages)} chunks, "
            f"{len(grouped_questions[source])} questions"
        )

    annotation_template = []

    for question in questions:

        annotation_template.append({
            **question,
            "expected_evidence": [],
            "reference_answer": None,
            "annotation_notes": "",
            "label_status": "provisional"
        })

    template_file = (
        OUTPUT_DIR / "annotation_template.json"
    )

    if not template_file.exists():

        template_file.write_text(
            json.dumps(
                annotation_template,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

    print("\n--- ANNOTATION EXPORT SUMMARY ---")

    print("Research papers:", len(grouped_chunks))

    print("Exported chunks:", len(chunks))

    print("Evaluation questions:", len(questions))

    print("Evidence files:", len(grouped_chunks))

    print("Gemini API requests: 0")

    print("Retrieval model calls: 0")

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
