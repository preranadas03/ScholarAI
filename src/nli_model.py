import math
import time

import numpy as np
import torch

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_SEQUENCE_LENGTH = 512

BATCH_SIZE = 8

DEFAULT_ENTAILMENT_THRESHOLD = 0.70

DEFAULT_CONTRADICTION_THRESHOLD = 0.80


def classify_scores(
    scores,
    entailment_threshold=DEFAULT_ENTAILMENT_THRESHOLD,
    contradiction_threshold=DEFAULT_CONTRADICTION_THRESHOLD
):

    for threshold in (
        entailment_threshold,
        contradiction_threshold
    ):

        if (
            not math.isfinite(threshold)
            or not 0.5 < threshold <= 1.0
        ):

            raise ValueError(
                "Thresholds must be greater than "
                "0.5 and at most 1.0."
            )

    required_labels = {
        "entailment",
        "neutral",
        "contradiction"
    }

    if set(scores) != required_labels:

        raise ValueError(
            "Invalid NLI score labels."
        )

    values = list(scores.values())

    if any(
        not math.isfinite(value)
        or not 0 <= value <= 1
        for value in values
    ):

        raise ValueError(
            "Invalid NLI score values."
        )

    if not math.isclose(
        sum(values),
        1.0,
        abs_tol=0.001
    ):

        raise ValueError(
            "NLI scores must sum to one."
        )

    if scores["entailment"] >= entailment_threshold:

        return "SUPPORTED"

    if scores["contradiction"] >= contradiction_threshold:

        return "CONFLICTING"

    return "UNVERIFIED"


class NLIModel:

    def __init__(
        self,
        entailment_threshold=DEFAULT_ENTAILMENT_THRESHOLD,
        contradiction_threshold=DEFAULT_CONTRADICTION_THRESHOLD
    ):

        classify_scores(
            {
                "entailment": 0.0,
                "neutral": 1.0,
                "contradiction": 0.0
            },
            entailment_threshold,
            contradiction_threshold
        )

        self.entailment_threshold = (
            entailment_threshold
        )

        self.contradiction_threshold = (
            contradiction_threshold
        )

        print("\n--- LOADING NLI MODEL ---")

        print("Model:", MODEL_NAME)

        print("Device:", DEVICE)

        start = time.perf_counter()

        self.model = CrossEncoder(
            MODEL_NAME,
            device=DEVICE,
            max_length=MAX_SEQUENCE_LENGTH
        )

        self.tokenizer = self.model.tokenizer

        self.label_mapping = {
            int(index): str(label).lower()
            for index, label in
            self.model.model.config.id2label.items()
        }

        if set(self.label_mapping.values()) != {
            "entailment",
            "neutral",
            "contradiction"
        }:

            raise RuntimeError(
                "Unexpected NLI label mapping."
            )

        print("Label mapping:", self.label_mapping)

        print(
            "Entailment threshold:",
            self.entailment_threshold
        )

        print(
            "Contradiction threshold:",
            self.contradiction_threshold
        )

        print(
            f"Loading time: "
            f"{time.perf_counter() - start:.3f} s"
        )

        print("NLI model initialized successfully.")


    def verify_pairs(self, pairs):

        start = time.perf_counter()

        results = []

        valid_pairs = []

        valid_indices = []

        for premise, hypothesis in pairs:

            if not isinstance(premise, str):

                raise TypeError(
                    "Premise must be a string."
                )

            if not isinstance(hypothesis, str):

                raise TypeError(
                    "Hypothesis must be a string."
                )

            premise = premise.strip()

            hypothesis = hypothesis.strip()

            if not premise or not hypothesis:

                raise ValueError(
                    "Premise and hypothesis "
                    "must not be empty."
                )

            encoded = self.tokenizer(
                premise,
                hypothesis,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )

            token_count = len(
                encoded["input_ids"]
            )

            record = {
                "premise": premise,

                "hypothesis": hypothesis,

                "token_count": token_count,

                "scores": None,

                "predicted_label": None,

                "verification_status": "UNVERIFIED",

                "reason": None
            }

            results.append(record)

            if token_count > MAX_SEQUENCE_LENGTH:

                record["reason"] = (
                    "sequence_length_exceeded"
                )

                continue

            valid_pairs.append(
                (premise, hypothesis)
            )

            valid_indices.append(
                len(results) - 1
            )

        inference_time = 0.0

        if valid_pairs:

            inference_start = time.perf_counter()

            logits = self.model.predict(
                valid_pairs,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                activation_fn=torch.nn.Identity()
            )

            inference_time = (
                time.perf_counter()
                - inference_start
            ) * 1000

            logits = np.asarray(logits)

            if logits.shape != (
                len(valid_pairs), 3
            ):

                raise RuntimeError(
                    f"Unexpected output shape: "
                    f"{logits.shape}"
                )

            if not np.isfinite(logits).all():

                raise RuntimeError(
                    "Non-finite NLI outputs."
                )

            probabilities = torch.softmax(
                torch.from_numpy(logits),
                dim=1
            ).numpy()

            for index, row in zip(
                valid_indices,
                probabilities
            ):

                scores = {
                    self.label_mapping[i]: float(value)
                    for i, value in enumerate(row)
                }

                predicted_label = self.label_mapping[
                    int(np.argmax(row))
                ]

                status = classify_scores(
                    scores,
                    self.entailment_threshold,
                    self.contradiction_threshold
                )

                results[index].update({
                    "scores": scores,

                    "predicted_label": predicted_label,

                    "verification_status": status,

                    "reason": "nli_classification"
                })

        total_time = (
            time.perf_counter() - start
        ) * 1000

        return {
            "results": results,

            "total_pairs": len(results),

            "evaluated_pairs": len(valid_pairs),

            "skipped_pairs": (
                len(results) - len(valid_pairs)
            ),

            "inference_time_ms": inference_time,

            "total_time_ms": total_time
        }


if __name__ == "__main__":

    from src.nli_experiment import TEST_CASES

    model = NLIModel()

    pairs = [
        (
            item["premise"],
            item["hypothesis"]
        )
        for item in TEST_CASES
    ]

    # Warm up before measuring inference.

    model.verify_pairs(pairs[:1])

    response = model.verify_pairs(pairs)

    print("\n--- CONSERVATIVE VERIFICATION ---")

    counts = {
        "SUPPORTED": 0,
        "UNVERIFIED": 0,
        "CONFLICTING": 0
    }

    for index, result in enumerate(
        response["results"], 1
    ):

        status = result["verification_status"]

        counts[status] += 1

        print(f"\n--- CASE {index} ---")

        print("Claim:", result["hypothesis"])

        print(
            "Raw NLI prediction:",
            result["predicted_label"]
        )

        print("Verification status:", status)

        print("Token count:", result["token_count"])

        if result["scores"]:

            for label, score in result["scores"].items():

                print(f"{label}: {score:.4f}")

    print("\n--- SUMMARY ---")

    for status, count in counts.items():

        print(f"{status}: {count}")

    print(
        "Evaluated pairs:",
        response["evaluated_pairs"]
    )

    print(
        "Skipped pairs:",
        response["skipped_pairs"]
    )

    print(
        f"Inference time: "
        f"{response['inference_time_ms']:.3f} ms"
    )

    print(
        f"Total verification time: "
        f"{response['total_time_ms']:.3f} ms"
    )

    print("Gemini API requests: 0")
