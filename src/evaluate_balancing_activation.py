import json

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "data" / "evaluation"

INPUT_FILE = (
    EVALUATION_DIR / "abstention_experiment.json"
)

OUTPUT_FILE = (
    EVALUATION_DIR / "balancing_activation.json"
)

REJECTION_THRESHOLD = -2.0

BALANCING_THRESHOLDS = [0.0, 1.0, 2.0, 3.0, 4.0]


def evaluate():

    with open(
        INPUT_FILE,
        encoding="utf-8-sig"
    ) as file:

        data = json.load(file)

    records = data["records"]

    experiments = []

    print("\n--- BALANCING ACTIVATION EXPERIMENT ---")

    print("Total questions:", len(records))

    print(
        "Rejection threshold:",
        REJECTION_THRESHOLD
    )

    for threshold in BALANCING_THRESHOLDS:

        rejected = []

        balanced = []

        standard = []

        for record in records:

            score = record["top_score"]

            if (
                score is None
                or score < REJECTION_THRESHOLD
            ):

                rejected.append(record)

            elif score < threshold:

                balanced.append(record)

            else:

                standard.append(record)

        balanced_answerable = [
            item for item in balanced
            if item["answerable"]
        ]

        balanced_negative = [
            item for item in balanced
            if not item["answerable"]
        ]

        accepted_count = (
            len(balanced) + len(standard)
        )

        activation_rate = (
            len(balanced) / accepted_count
            if accepted_count else 0.0
        )

        result = {
            "balancing_threshold": threshold,

            "rejected_count": len(rejected),

            "balanced_count": len(balanced),

            "standard_count": len(standard),

            "balanced_answerable_count": (
                len(balanced_answerable)
            ),

            "balanced_negative_count": (
                len(balanced_negative)
            ),

            "activation_rate_among_accepted": (
                activation_rate
            ),

            "balanced_questions": balanced
        }

        experiments.append(result)

        print(
            f"\n--- BALANCING THRESHOLD "
            f"{threshold:.1f} ---"
        )

        print("Rejected:", len(rejected))

        print("Rank balanced:", len(balanced))

        print("Standard selection:", len(standard))

        print(
            "Answerable questions balanced:",
            len(balanced_answerable)
        )

        print(
            "Unanswerable questions balanced:",
            len(balanced_negative)
        )

        print(
            f"Activation rate among accepted: "
            f"{activation_rate:.2%}"
        )

        print("\nQuestions triggering balancing:")

        for item in balanced:

            print(
                f"\n{item['id']} | "
                f"Score: {item['top_score']:.4f} | "
                f"Answerable: {item['answerable']}"
            )

            print(item["question"])

    print("\n--- SUMMARY ---")

    print(
        f"{'Threshold':>10}"
        f"{'Rejected':>10}"
        f"{'Balanced':>10}"
        f"{'Standard':>10}"
        f"{'Positive':>10}"
        f"{'Negative':>10}"
        f"{'Activation':>12}"
    )

    for item in experiments:

        print(
            f"{item['balancing_threshold']:>10.1f}"
            f"{item['rejected_count']:>10}"
            f"{item['balanced_count']:>10}"
            f"{item['standard_count']:>10}"
            f"{item['balanced_answerable_count']:>10}"
            f"{item['balanced_negative_count']:>10}"
            f"{item['activation_rate_among_accepted']:>12.2%}"
        )

    output = {
        "total_questions": len(records),

        "rejection_threshold": REJECTION_THRESHOLD,

        "experiments": experiments
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nSaved to:", OUTPUT_FILE)

    print("Neural model inference: 0")

    print("Gemini API requests: 0")


if __name__ == "__main__":

    evaluate()
