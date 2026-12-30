import json

from statistics import mean

from src.adaptive_search import AdaptiveSearch

from src.evaluate_retrieval import EVALUATION_DIR


BASELINE_FILE = (
    EVALUATION_DIR / "reranked_baseline.json"
)

QUESTIONS_FILE = (
    EVALUATION_DIR / "abstention_questions.json"
)

RESULTS_FILE = (
    EVALUATION_DIR / "abstention_experiment.json"
)

THRESHOLDS = [
    -10.0,
    -8.0,
    -6.0,
    -4.0,
    -2.0,
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0
]


def load_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


def calculate_metrics(records, threshold):

    tp = fp = tn = fn = 0

    false_rejections = []

    false_acceptances = []

    for item in records:

        predicted_answerable = (
            item["top_score"] >= threshold
        )

        actual_answerable = item["answerable"]

        if predicted_answerable and actual_answerable:

            tp += 1

        elif predicted_answerable:

            fp += 1

            false_acceptances.append(item["id"])

        elif actual_answerable:

            fn += 1

            false_rejections.append(item["id"])

        else:

            tn += 1

    return {
        "threshold": threshold,

        "true_positive": tp,

        "false_positive": fp,

        "true_negative": tn,

        "false_negative": fn,

        "answerable_recall": (
            tp / (tp + fn)
            if tp + fn else None
        ),

        "negative_rejection_rate": (
            tn / (tn + fp)
            if tn + fp else None
        ),

        "accuracy": (
            (tp + tn) / len(records)
        ),

        "potential_api_calls_avoided": tn + fn,

        "correct_api_calls_avoided": tn,

        "false_rejections": false_rejections,

        "false_acceptances": false_acceptances
    }


def evaluate():

    baseline = load_json(BASELINE_FILE)

    questions = load_json(QUESTIONS_FILE)

    records = []

    for item in baseline["records"]:

        records.append({
            "id": item["id"],
            "question": item["question"],
            "category": item["category"],
            "answerable": item["answerable"],
            "top_score": item["top_score"],
            "dataset": "original_development"
        })

    engine = AdaptiveSearch()

    engine.search(
        "Research paper retrieval warmup",
        top_k=1
    )

    print("\n--- NEW QUESTION SCORES ---")

    for item in questions:

        response = engine.search(
            item["question"],
            top_k=5
        )

        top_score = response["top_relevance_logit"]

        if top_score is None:

            raise ValueError(
                "No candidate scores: " + item["id"]
            )

        best_candidate = max(
            response["all_candidates"],
            key=lambda r: r["reranker_score"]
        )

        record = {
            **item,

            "dataset": "abstention_calibration",

            "top_score": top_score,

            "retrieval_ms": response["total_time_ms"],

            "best_candidate": {
                "chunk_id": best_candidate["chunk_id"],
                "source": best_candidate["source"],
                "page": best_candidate["page"],
                "text": best_candidate["text"]
            },

            "selected_evidence": [
                {
                    "chunk_id": result["chunk_id"],
                    "source": result["source"],
                    "page": result["page"],
                    "text": result["text"],
                    "score": result["reranker_score"]
                }
                for result in response["results"]
            ]
        }

        records.append(record)

        print(
            f"{item['id']} | "
            f"{item['category']:<15} | "
            f"Logit: {top_score:>8.4f} | "
            f"{best_candidate['source']}"
        )

    print("\n--- SCORE DISTRIBUTIONS ---")

    groups = {
        "all_answerable": [
            r for r in records
            if r["answerable"]
        ],

        "easy_negatives": [
            r for r in records
            if r["category"] in (
                "out_of_domain",
                "easy_negative"
            )
        ],

        "hard_negatives": [
            r for r in records
            if r["category"] == "hard_negative"
        ]
    }

    distributions = {}

    for name, group in groups.items():

        scores = [
            item["top_score"]
            for item in group
        ]

        distributions[name] = {
            "count": len(scores),
            "minimum": min(scores),
            "maximum": max(scores),
            "mean": mean(scores)
        }

        print(
            f"{name:<18} | "
            f"Count: {len(scores):>2} | "
            f"Min: {min(scores):>8.4f} | "
            f"Max: {max(scores):>8.4f} | "
            f"Mean: {mean(scores):>8.4f}"
        )

    print("\n--- THRESHOLD EVALUATION ---")

    print(
        f"{'Threshold':>10}"
        f"{'Answer Rec':>13}"
        f"{'Easy Reject':>13}"
        f"{'Hard Reject':>13}"
        f"{'False Reject':>14}"
        f"{'Saved Calls':>13}"
    )

    experiments = []

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            records,
            threshold
        )

        easy = calculate_metrics(
            groups["easy_negatives"],
            threshold
        )

        hard = calculate_metrics(
            groups["hard_negatives"],
            threshold
        )

        metrics["easy_negative_rejection"] = (
            easy["negative_rejection_rate"]
        )

        metrics["hard_negative_rejection"] = (
            hard["negative_rejection_rate"]
        )

        experiments.append(metrics)

        print(
            f"{threshold:>10.1f}"
            f"{metrics['answerable_recall']:>13.4f}"
            f"{easy['negative_rejection_rate']:>13.4f}"
            f"{hard['negative_rejection_rate']:>13.4f}"
            f"{metrics['false_negative']:>14}"
            f"{metrics['correct_api_calls_avoided']:>13}"
        )

    safe_candidates = [
        item for item in experiments
        if item["false_negative"] == 0
    ]

    provisional_choice = None

    if safe_candidates:

        provisional_choice = max(
            safe_candidates,
            key=lambda item: (
                item["true_negative"],
                -item["threshold"]
            )
        )

        print("\n--- PROVISIONAL THRESHOLD ---")

        print(
            "Threshold:",
            provisional_choice["threshold"]
        )

        print(
            "Answerable recall:",
            provisional_choice["answerable_recall"]
        )

        print(
            "Negative rejection rate:",
            provisional_choice[
                "negative_rejection_rate"
            ]
        )

        print(
            "False acceptances:",
            provisional_choice["false_acceptances"]
        )

    else:

        print(
            "\nNo tested threshold preserves "
            "all answerable questions."
        )

    print("\n--- HARD NEGATIVE DETAILS ---")

    for item in sorted(
        groups["hard_negatives"],
        key=lambda r: -r["top_score"]
    ):

        print(
            f"\n{item['id']} | "
            f"Logit: {item['top_score']:.4f}"
        )

        print(item["question"])

        print(
            "Best source:",
            item["best_candidate"]["source"]
        )

        print(
            "Best passage:",
            item["best_candidate"]["text"][:300]
        )

    output = {
        "method": "cross_encoder_relevance_gate",

        "total_questions": len(records),

        "label_status": "provisional",

        "score_distributions": distributions,

        "threshold_experiments": experiments,

        "provisional_choice": provisional_choice,

        "records": records
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nResults saved to:", RESULTS_FILE)

    print("New retrieval queries:", len(questions))

    print("Gemini API requests: 0")

    print("\nAbstention evaluation completed.")


if __name__ == "__main__":

    evaluate()
