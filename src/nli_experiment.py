import time

import numpy as np
import torch

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


TEST_CASES = [
    {
        "premise": (
            "LoRA freezes the pretrained model weights "
            "and trains low-rank decomposition matrices."
        ),
        "hypothesis": (
            "LoRA keeps pretrained weights frozen."
        ),
        "expected": "entailment"
    },
    {
        "premise": (
            "LoRA freezes the pretrained model weights "
            "and trains low-rank decomposition matrices."
        ),
        "hypothesis": (
            "LoRA updates all pretrained model weights."
        ),
        "expected": "contradiction"
    },
    {
        "premise": (
            "LoRA freezes pretrained weights and trains "
            "low-rank matrices."
        ),
        "hypothesis": (
            "LoRA achieves 99 percent accuracy on ImageNet."
        ),
        "expected": "neutral"
    },
    {
        "premise": (
            "QLoRA quantizes pretrained model weights "
            "to 4-bit precision."
        ),
        "hypothesis": (
            "QLoRA stores pretrained weights in 4-bit precision."
        ),
        "expected": "entailment"
    },
    {
        "premise": (
            "QLoRA uses a 4-bit storage data type."
        ),
        "hypothesis": (
            "QLoRA uses an 8-bit storage data type."
        ),
        "expected": "contradiction"
    },
    {
        "premise": (
            "BERT uses masked language modeling "
            "during pretraining."
        ),
        "hypothesis": (
            "BERT was trained on an NVIDIA RTX 5090."
        ),
        "expected": "neutral"
    },
    {
        "premise": (
            "For large key dimensions, dot products "
            "grow large in magnitude, pushing softmax "
            "into regions with extremely small gradients. "
            "Scaling counteracts this effect."
        ),
        "hypothesis": (
            "Attention scaling counteracts the small "
            "gradient problem caused by large dot products."
        ),
        "expected": "entailment"
    },
    {
        "premise": (
            "The Transformer achieved a BLEU score "
            "of 41.0 on English to French translation."
        ),
        "hypothesis": (
            "The Transformer achieved a BLEU score "
            "of 41.0 on English to Odia translation."
        ),
        "expected": "neutral"
    },
    {
        "premise": (
            "The first token of every sequence is "
            "a special classification token CLS."
        ),
        "hypothesis": (
            "BERT places the CLS token at the end "
            "of every sequence."
        ),
        "expected": "contradiction"
    }
]


def run_experiment():

    print("\n--- NLI MODEL EXPERIMENT ---")

    print("Model:", MODEL_NAME)

    print("Device:", DEVICE)

    load_start = time.perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        device=DEVICE,
        max_length=512
    )

    load_time = time.perf_counter() - load_start

    print(f"Model loading time: {load_time:.3f} s")

    label_mapping = {
        int(index): str(label).lower()
        for index, label in
        model.model.config.id2label.items()
    }

    print("Model label mapping:", label_mapping)

    expected_labels = {
        "entailment",
        "neutral",
        "contradiction"
    }

    if set(label_mapping.values()) != expected_labels:

        raise RuntimeError(
            "Unexpected NLI label mapping. "
            "Inspect the model configuration."
        )

    pairs = [
        (
            item["premise"],
            item["hypothesis"]
        )
        for item in TEST_CASES
    ]

    # Warm up the model.

    model.predict(
        pairs[:1],
        show_progress_bar=False
    )

    inference_start = time.perf_counter()

    logits = model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False,
        convert_to_numpy=True,
        activation_fn=torch.nn.Identity()
    )

    inference_time = (
        time.perf_counter() - inference_start
    ) * 1000

    logits = np.asarray(logits)

    if logits.shape != (len(TEST_CASES), 3):

        raise RuntimeError(
            f"Unexpected output shape: {logits.shape}"
        )

    if not np.isfinite(logits).all():

        raise RuntimeError(
            "Non-finite model outputs detected."
        )

    probabilities = torch.softmax(
        torch.from_numpy(logits),
        dim=1
    ).numpy()

    correct = 0

    for index, (item, scores) in enumerate(
        zip(TEST_CASES, probabilities), 1
    ):

        predicted_index = int(np.argmax(scores))

        predicted_label = label_mapping[
            predicted_index
        ]

        matched = (
            predicted_label == item["expected"]
        )

        correct += int(matched)

        print(f"\n--- TEST {index} ---")

        print("Premise:", item["premise"])

        print("Hypothesis:", item["hypothesis"])

        print("Expected:", item["expected"])

        print("Predicted:", predicted_label)

        for label_index, score in enumerate(scores):

            print(
                f"{label_mapping[label_index]}: "
                f"{score:.4f}"
            )

        print(
            "Result:",
            "MATCH" if matched else "MISMATCH"
        )

    print("\n--- EXPERIMENT SUMMARY ---")

    print("Total cases:", len(TEST_CASES))

    print("Correct predictions:", correct)

    print(
        f"Toy test accuracy: "
        f"{correct / len(TEST_CASES):.2%}"
    )

    print(
        f"Total inference time: "
        f"{inference_time:.3f} ms"
    )

    print(
        f"Average inference time per pair: "
        f"{inference_time / len(TEST_CASES):.3f} ms"
    )

    print("Gemini API requests: 0")


if __name__ == "__main__":

    run_experiment()
