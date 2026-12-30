import json

from src.evaluate_retrieval import EVALUATION_DIR


OUTPUT_FILE = (
    EVALUATION_DIR / "abstention_questions.json"
)


QUESTION_GROUPS = {

    "answerable": [

        "Why does the Transformer divide attention scores by the square root of the key dimension?",

        "What is the purpose of residual connections in the original Transformer?",

        "Why does BERT use the special CLS token?",

        "What are the BERT Base and BERT Large model configurations?",

        "How does RAG retrieve documents using dense passage retrieval?",

        "What is the role of non-parametric memory in RAG?",

        "Why can LoRA merge its learned weight updates into the pretrained weights?",

        "How are the low-rank matrices initialized in LoRA?",

        "Why is NormalFloat suitable for normally distributed neural network weights?",

        "How do paged optimizers manage memory spikes in QLoRA?"

    ],

    "easy_negative": [

        "How do I renew my driving licence?",

        "What ingredients are required to make tomato soup?",

        "What causes volcanic eruptions?",

        "How do I repair a leaking kitchen tap?",

        "Who won the 2026 FIFA World Cup?"

    ],

    "hard_negative": [

        "What ImageNet classification accuracy did QLoRA achieve?",

        "What was the measured energy consumption in kilowatt-hours for training the original Transformer?",

        "What was BERT's reported inference latency on a Raspberry Pi 5?",

        "What BLEU score did the original Transformer achieve on English to Odia translation?",

        "What was the reported accuracy of LoRA on the CIFAR-100 image classification benchmark?",

        "What exact monetary cost in US dollars did the authors report for training BERT Large?",

        "What were the results of applying the original RAG model to automated lung cancer diagnosis?",

        "What was the performance of QLoRA on the HumanEval benchmark using a 2-bit NormalFloat base model?",

        "What were the reported LoRA fine-tuning results on GPT-4?",

        "What was the measured inference throughput of BERT Large on an NVIDIA RTX 5090?"

    ]

}


def create_dataset():

    records = []

    for category, questions in QUESTION_GROUPS.items():

        for question in questions:

            records.append({
                "id": f"A{len(records) + 1:02d}",
                "question": question,
                "category": category,
                "answerable": category == "answerable",
                "label_status": "provisional"
            })

    questions = [
        item["question"].casefold()
        for item in records
    ]

    if len(questions) != len(set(questions)):

        raise ValueError("Duplicate questions found.")

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            records,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n--- ABSTENTION DATASET ---")

    for category, questions in QUESTION_GROUPS.items():

        print(
            category,
            ":",
            len(questions)
        )

    print("Total questions:", len(records))

    print("Label status: provisional")

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":

    create_dataset()
