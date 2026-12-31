
import json
import argparse
import textwrap
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone


ROOT_DIR = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = (
    ROOT_DIR / "data/evaluation/annotated_questions.json"
)

CHUNKS_PATH = (
    ROOT_DIR / "data/processed/validated_chunks.json"
)

REVIEWS_PATH = (
    ROOT_DIR / "data/evaluation/annotation_reviews.json"
)

DECISIONS = {
    "a": "approved",
    "c": "needs_correction",
    "r": "rejected",
    "u": "uncertain",
}

WIDTH = 80


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_reviews(reviews):
    REVIEWS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = REVIEWS_PATH.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(
            reviews,
            file,
            indent=4,
            ensure_ascii=False
        )

    temp_path.replace(REVIEWS_PATH)


def load_reviews():
    if REVIEWS_PATH.exists():
        return load_json(REVIEWS_PATH)

    return {}


def print_text(text):
    for paragraph in text.splitlines():
        print(
            textwrap.fill(
                paragraph,
                width=WIDTH
            )
        )


def print_separator():
    print("=" * WIDTH)


def print_progress(questions, reviews):

    question_ids = {q["id"] for q in questions}

    valid_reviews = {
        qid: review
        for qid, review in reviews.items()
        if qid in question_ids
    }

    counts = Counter(
        review["decision"]
        for review in valid_reviews.values()
    )

    total = len(questions)
    reviewed = len(valid_reviews)

    print_separator()
    print("BENCHMARK REVIEW PROGRESS")
    print_separator()

    print(f"Total questions:   {total}")
    print(f"Reviewed:          {reviewed}")
    print(f"Remaining:         {total - reviewed}")

    for decision in DECISIONS.values():
        print(
            f"{decision.replace('_', ' ').title():18}"
            f" {counts[decision]}"
        )

    if total:
        print(
            f"\nReview coverage: "
            f"{reviewed / total * 100:.2f}%"
        )

    print_separator()


def display_chunk(chunk):

    print(f"\nChunk ID: {chunk['chunk_id']}")
    print(f"Source:   {chunk['source']}")
    print(f"Page:     {chunk['page']}")

    print("-" * WIDTH)

    print_text(chunk["text"])

    print("-" * WIDTH)


def display_question(question, chunk_lookup, reviews):

    print()
    print_separator()

    print(f"QUESTION ID: {question['id']}")
    print(f"Category: {question['category']}")
    print(f"Answerable: {question['answerable']}")
    print(f"Label status: {question['label_status']}")

    print(
        f"Development overlap: "
        f"{question['development_overlap']}"
    )

    print_separator()

    print("\nQUESTION")
    print_text(question["question"])

    print("\nREFERENCE ANSWER")
    print_text(question["reference_answer"])

    print("\nEXPECTED SOURCES")

    if question["expected_sources"]:
        for source in question["expected_sources"]:
            print(f"- {source}")
    else:
        print("No expected sources.")

    print("\nANNOTATION NOTES")
    print_text(question["annotation_notes"])

    print("\nEXPECTED EVIDENCE")

    evidence_ids = question["expected_evidence"]

    if not evidence_ids:
        print("No positive evidence annotated.")

    for chunk_id in evidence_ids:

        chunk = chunk_lookup.get(chunk_id)

        if chunk is None:
            print(f"Missing chunk: {chunk_id}")
            continue

        display_chunk(chunk)

    existing_review = reviews.get(question["id"])

    if existing_review:
        print("\nPREVIOUS REVIEW")
        print(f"Decision: {existing_review['decision']}")
        print(f"Notes: {existing_review['notes']}")

    print_separator()


def search_chunks(chunks, question):

    query = input(
        "Search keyword or phrase: "
    ).strip().casefold()

    if not query:
        return

    source_filter = input(
        "Restrict to expected sources? [y/N]: "
    ).strip().lower()

    expected_sources = set(
        question["expected_sources"]
    )

    matches = []

    for chunk in chunks:

        if (
            source_filter == "y"
            and chunk["source"] not in expected_sources
        ):
            continue

        if query in chunk["text"].casefold():
            matches.append(chunk)

    print(f"\nMatching chunks: {len(matches)}")

    for chunk in matches[:10]:
        display_chunk(chunk)

    if len(matches) > 10:
        print(
            "\nShowing the first 10 matches. "
            "Use a more specific search phrase."
        )


def review_question(
    question,
    chunks,
    chunk_lookup,
    reviews
):

    display_question(
        question,
        chunk_lookup,
        reviews
    )

    while True:

        print("\nREVIEW OPTIONS")
        print("[a] Approve")
        print("[c] Needs correction")
        print("[r] Reject")
        print("[u] Uncertain")
        print("[f] Find additional evidence")
        print("[v] View question again")
        print("[s] Skip")
        print("[q] Save and quit")

        choice = input(
            "\nEnter decision: "
        ).strip().lower()

        if choice == "q":
            return "quit"

        if choice == "s":
            return "skip"

        if choice == "f":
            search_chunks(chunks, question)
            continue

        if choice == "v":
            display_question(
                question,
                chunk_lookup,
                reviews
            )
            continue

        if choice not in DECISIONS:
            print("Invalid option. Try again.")
            continue

        decision = DECISIONS[choice]

        notes = input(
            "Review notes: "
        ).strip()

        if decision != "approved" and not notes:
            print(
                "Please provide a reason for "
                "this review decision."
            )
            continue

        reviews[question["id"]] = {
            "question_id": question["id"],
            "decision": decision,
            "notes": notes,
            "reviewed_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        save_reviews(reviews)

        print(
            f"\nReview saved: "
            f"{question['id']} -> {decision}"
        )

        return "reviewed"


def main():

    parser = argparse.ArgumentParser(
        description="ScholarAI benchmark review utility"
    )

    parser.add_argument(
        "--start",
        type=int,
        default=1
    )

    parser.add_argument(
        "--end",
        type=int,
        default=None
    )

    parser.add_argument(
        "--include-reviewed",
        action="store_true"
    )

    parser.add_argument(
        "--summary",
        action="store_true"
    )

    args = parser.parse_args()

    questions = load_json(QUESTIONS_PATH)
    reviews = load_reviews()

    print_progress(questions, reviews)

    if args.summary:
        return

    chunks = load_json(CHUNKS_PATH)

    chunk_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    end = (
        args.end
        if args.end is not None
        else len(questions)
    )

    if not 1 <= args.start <= end <= len(questions):
        parser.error(
            "Invalid question range."
        )

    selected_questions = questions[
        args.start - 1:end
    ]

    for question in selected_questions:

        if (
            question["id"] in reviews
            and not args.include_reviewed
        ):
            continue

        result = review_question(
            question,
            chunks,
            chunk_lookup,
            reviews
        )

        if result == "quit":
            break

    print()
    print_progress(questions, reviews)

    print(f"\nReviews file: {REVIEWS_PATH}")


if __name__ == "__main__":
    main()
