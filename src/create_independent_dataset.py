import json
from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    BASE_DIR / "data" / "evaluation"
    / "independent_questions.json"
)

PAPERS_DIR = BASE_DIR / "data" / "papers"


SINGLE_DOCUMENT = [

    ("What is the purpose of the position-wise feed-forward network in the original Transformer?",
     "transformer"),

    ("Why does the Transformer decoder use masked self-attention?",
     "transformer"),

    ("How are segment embeddings used to distinguish sentence pairs in BERT?",
     "bert"),

    ("How does the original RAG model marginalize over retrieved documents?",
     "rag"),

    ("How does LoRA initialize its two low-rank matrices?",
     "lora"),

    ("Which Transformer weight matrices does the LoRA paper investigate adapting?",
     "lora"),

    ("How does QLoRA use low-precision storage with higher-precision computation?",
     "qlora"),

    ("How does RoPE incorporate relative positional information into attention?",
     "roformer"),

    ("What long-term decay property is discussed in the RoFormer paper?",
     "roformer"),

    ("Why does FlashAttention recompute attention values during the backward pass?",
     "flashattention"),

    ("How does FlashAttention avoid storing the full attention matrix in HBM?",
     "flashattention"),

    ("How does Transformer-XL reuse hidden states from previous segments?",
     "transformer_xl"),

    ("Why does Transformer-XL introduce a relative positional encoding scheme?",
     "transformer_xl"),

    ("How is few-shot learning performed in GPT-3 without gradient updates?",
     "gpt3"),

    ("What distinguishes zero-shot, one-shot and few-shot evaluation in GPT-3?",
     "gpt3"),

    ("How does RoBERTa change the masking strategy used during BERT pretraining?",
     "roberta"),

    ("What does RoBERTa report about removing next sentence prediction?",
     "roberta"),

    ("How does T5 formulate different NLP tasks using a text-to-text framework?",
     "t5"),

    ("How does the T5 span corruption objective use sentinel tokens?",
     "t5"),

    ("How does DPR train its question and passage encoders using negative examples?",
     "dpr"),

    ("What similarity function does DPR use to rank passages?",
     "dpr"),

    ("Why does ColBERT introduce special query and document tokens?",
     "colbert"),

    ("How does REALM incorporate a latent document retrieval variable into language model pretraining?",
     "realm"),

    ("Why does REALM periodically refresh its document index?",
     "realm"),

    ("What role do reflection tokens play in Self-RAG?",
     "self_rag"),

    ("How does Self-RAG decide whether retrieval is necessary?",
     "self_rag"),

    ("How does AdaLoRA allocate a parameter budget using importance scores?",
     "adalora"),

    ("How does Prefix-Tuning introduce trainable continuous prefixes while keeping model weights frozen?",
     "prefix_tuning"),

    ("How does AdapterHub support sharing and reusing pretrained adapters?",
     "adapterhub"),

    ("How does GPTQ use approximate second-order information during weight quantization?",
     "gptq")
]


MULTI_DOCUMENT = [

    ("Contrast the positional encoding mechanisms used in the original Transformer and RoFormer.",
     ["transformer", "roformer"]),

    ("How does Transformer-XL extend the original Transformer to model longer contexts?",
     ["transformer", "transformer_xl"]),

    ("Compare the standard attention computation in the Transformer with FlashAttention's IO-aware implementation.",
     ["transformer", "flashattention"]),

    ("Compare BERT and RoBERTa in terms of pretraining objectives and masking.",
     ["bert", "roberta"]),

    ("Contrast BERT's encoder-based approach with T5's text-to-text framework.",
     ["bert", "t5"]),

    ("Compare GPT-3's in-context learning with T5's task formulation and fine-tuning approach.",
     ["gpt3", "t5"]),

    ("Compare DPR's single-vector passage representations with ColBERT's token-level representations.",
     ["dpr", "colbert"]),

    ("How do REALM and DPR differ in their retrieval training objectives?",
     ["realm", "dpr"]),

    ("Contrast the original RAG approach with Self-RAG's adaptive retrieval and reflection mechanism.",
     ["rag", "self_rag"]),

    ("Compare the trainable components introduced by Prefix-Tuning and LoRA.",
     ["prefix_tuning", "lora"]),

    ("How do AdapterHub's adapter modules differ from LoRA's low-rank weight updates?",
     ["adapterhub", "lora"]),

    ("Compare the rank allocation strategies of AdaLoRA and standard LoRA.",
     ["adalora", "lora"]),

    ("Compare QLoRA's quantized fine-tuning approach with GPTQ's post-training quantization approach.",
     ["qlora", "gptq"]),

    ("Contrast QLoRA's NormalFloat representation with AWQ's activation-aware weight scaling.",
     ["qlora", "awq"]),

    ("Compare how AWQ and GPTQ use calibration information to reduce quantization error.",
     ["awq", "gptq"])
]


HARD_NEGATIVE = [

    "What exact training throughput did RoFormer achieve on an NVIDIA RTX 5090?",

    "What accuracy did the original FlashAttention paper report on ImageNet using a Raspberry Pi 5?",

    "What was the total electricity cost in Indian rupees for training GPT-3?",

    "What BLEU score did T5 achieve on a Sanskrit-to-Odia translation benchmark?",

    "What was the exact latency of DPR on an Apple M5 processor?",

    "What clinical diagnostic accuracy did Self-RAG achieve for pancreatic cancer?",

    "What accuracy did AdaLoRA achieve when fine-tuning GPT-5.6?",

    "What benchmark results did the original AdapterHub paper report for adapters trained on Llama 4?",

    "What was the measured GPTQ inference throughput on an NVIDIA RTX 6090?",

    "What battery consumption in milliamp-hours did the AWQ paper report for an iPhone 17?"
]


OUT_OF_DOMAIN = [

    "How do I repair a leaking kitchen tap?",

    "What are the rules for applying for an Indian passport?",

    "How do plants absorb water through their roots?",

    "How is a traditional chocolate mousse prepared?",

    "What causes ocean tides?"
]


def main():

    records = []

    def add_question(question, category, sources, answerable):

        records.append({
            "id": f"I{len(records) + 1:03d}",
            "question": question,
            "category": category,
            "expected_sources": [
                f"{source}.pdf" for source in sources
            ],
            "answerable": answerable,
            "expected_evidence": [],
            "reference_answer": None,
            "label_status": "provisional"
        })

    for question, source in SINGLE_DOCUMENT:

        add_question(
            question,
            "single_document",
            [source],
            True
        )

    for question, sources in MULTI_DOCUMENT:

        add_question(
            question,
            "multi_document",
            sources,
            True
        )

    for question in HARD_NEGATIVE:

        add_question(
            question,
            "hard_negative",
            [],
            False
        )

    for question in OUT_OF_DOMAIN:

        add_question(
            question,
            "out_of_domain",
            [],
            False
        )

    available_papers = {
        path.name
        for path in PAPERS_DIR.glob("*.pdf")
    }

    expected_papers = {
        source
        for record in records
        for source in record["expected_sources"]
    }

    missing_papers = expected_papers - available_papers

    assert not missing_papers, missing_papers

    assert len(records) == 60

    assert len({
        r["id"] for r in records
    }) == len(records)

    assert len({
        r["question"].strip().casefold()
        for r in records
    }) == len(records)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if OUTPUT_FILE.exists():

        raise FileExistsError(
            "Dataset already exists. "
            "Refusing to overwrite existing labels."
        )

    OUTPUT_FILE.write_text(
        json.dumps(
            records,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n--- INDEPENDENT EVALUATION DATASET ---")

    print("Total questions:", len(records))

    print(
        "Answerable:",
        sum(r["answerable"] for r in records)
    )

    print(
        "Unanswerable:",
        sum(not r["answerable"] for r in records)
    )

    print("\nCategory distribution:")

    for category, count in Counter(
        r["category"] for r in records
    ).items():

        print(f"{category}: {count}")

    print(
        "\nUnique expected papers:",
        len(expected_papers)
    )

    print("Missing papers:", len(missing_papers))

    print("Duplicate questions: 0")

    print("Label status: PROVISIONAL")

    print("Gemini API requests: 0")

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":

    main()
