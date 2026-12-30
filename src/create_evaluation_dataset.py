import json
from pathlib import Path

questions = {
    "transformer.pdf": [
        "What is the purpose of multi-head attention?",
        "Why does the Transformer use positional encoding?",
        "How does scaled dot-product attention work?"
    ],
    "bert.pdf": [
        "What is masked language modeling in BERT?",
        "What is the purpose of next sentence prediction in BERT?",
        "How does BERT learn bidirectional representations?"
    ],
    "rag.pdf": [
        "How does RAG combine parametric and non-parametric memory?",
        "What is the difference between RAG-Sequence and RAG-Token?",
        "How does RAG improve knowledge-intensive NLP tasks?"
    ],
    "lora.pdf": [
        "How does LoRA reduce trainable parameters?",
        "Why does LoRA introduce no additional inference latency?",
        "How does the rank of LoRA affect the number of trainable parameters?"
    ],
    "qlora.pdf": [
        "What is the purpose of 4-bit NormalFloat in QLoRA?",
        "How does double quantization reduce memory consumption in QLoRA?",
        "Why does QLoRA use paged optimizers?"
    ]
}

dataset = []

def add_question(question, category, sources, answerable):
    dataset.append({
        "id": f"Q{len(dataset) + 1:02d}",
        "question": question,
        "category": category,
        "expected_sources": sources,
        "answerable": answerable
    })

for source, items in questions.items():
    for question in items:
        add_question(question, "single_document", [source], True)

comparisons = [
    ("How does QLoRA differ from LoRA?",
     ["lora.pdf", "qlora.pdf"]),
    ("Compare the original Transformer architecture with BERT's encoder architecture.",
     ["transformer.pdf", "bert.pdf"]),
    ("Compare the memory efficiency techniques used by LoRA and QLoRA.",
     ["lora.pdf", "qlora.pdf"]),
    ("How do RAG and LoRA differ in adapting pretrained language models to downstream tasks?",
     ["rag.pdf", "lora.pdf"])
]

for question, sources in comparisons:
    add_question(question, "multi_document", sources, True)

unanswerable = [
    "What is the recipe for chocolate cake?",
    "What is the current price of Bitcoin?",
    "What are the symptoms of dengue fever?",
    "What is the capital of Australia?",
    "How do I prepare vegetable biryani?"
]

for question in unanswerable:
    add_question(question, "out_of_domain", [], False)

output = Path("data/evaluation/questions.json")
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(dataset, indent=2),
    encoding="utf-8"
)

print("Dataset created successfully.")
print("Total questions:", len(dataset))
print("Saved to:", output.resolve())
print("File exists:", output.exists())
