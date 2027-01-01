# ScholarAI 2.0

**Evidence-aware research assistant for machine learning papers**

ScholarAI is a retrieval-augmented generation (RAG) system that helps readers investigate technical papers, compare research methods, and inspect the evidence behind generated answers. It combines semantic and lexical retrieval with cross-encoder reranking and a bounded LangGraph workflow that assesses evidence sufficiency, attempts corrective retrieval when necessary, and abstains when evidence remains insufficient.

The evaluated collection contains **20 research papers and 3,200 validated text chunks**. The Streamlit workspace exposes generated answers, passage-level references, retrieval diagnostics, actual execution traces, claim-level NLI assessments, and saved benchmark results.

> **Key result:** On a 40-question frozen holdout, source-conditioned corrective RAG increased multi-document Evidence Recall@10 from **36.11% to 64.58%** (+28.47 percentage points) relative to a controlled global retrieval baseline. It also increased abstention on answerable questions and required more time and API calls. Better retrieval is not the same as higher answer accuracy.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Benchmark results](#benchmark-results)
- [Installation](#installation)
- [Usage](#usage)
- [Repository layout](#repository-layout)
- [Evaluation and reproducibility](#evaluation-and-reproducibility)
- [Limitations](#limitations)

## Features

- **Hybrid retrieval:** BGE sentence embeddings and a FAISS inner-product index, plus BM25 lexical retrieval with reciprocal rank fusion.
- **Cross-encoder reranking:** Reranks candidates using MS MARCO MiniLM relevance scores; the global retrieval path supports source-aware adaptive selection.
- **Source-conditioned retrieval:** Detects explicitly named papers in comparison queries, searches their local passages with focused queries, and selects evidence across the named sources.
- **Corrective RAG:** A LangGraph state machine assesses the retrieved context against the question, identifies missing requirements, runs a bounded corrective retrieval step, reassesses evidence, and either answers or abstains.
- **Inspectable references:** Passage identifiers link to corpus filenames, PDF pages and extracted chunk text.
- **Advisory verification:** Citation IDs are validated and extracted answer claims receive NLI-based support classifications. Neither check establishes factual correctness on its own.
- **Research workspace:** Streamlit provides the corrective and global baseline modes, evidence and execution details, claim verification, a corpus browser, answer export, and the benchmark dashboard.

## Architecture

### Offline corpus and index preparation

```mermaid
flowchart LR
    P["20 research PDFs"] --> E["Page-aware extraction<br/>PyMuPDF + pymupdf4llm"]
    E --> C["Preprocess + split<br/>LangChain text splitters"]
    C --> V["Token validation<br/>3,200 chunks"]
    V --> B["BGE embeddings"]
    B --> F["FAISS index"]
    V --> S["BM25 corpus"]
    V --> M["Source/page/chunk metadata"]
    F --> R["Hybrid retrieval"]
    S --> R
    M --> R
```

### Online corrective RAG workflow

```mermaid
flowchart TD
    U["Research question"] --> R["Retrieve"]
    R --> H["Global dense + BM25 search<br/>RRF + cross-encoder"]
    H --> D{"2+ explicitly named<br/>papers eligible?"}
    D -->|Yes| SC["Source-conditioned retrieval<br/>focused queries + per-paper reranking"]
    D -->|No| G["Global adaptive selection"]
    SC --> K["Select at most 10 passages"]
    G --> K
    K --> RG{"Original global<br/>relevance gate passes?"}
    RG -->|No| X["Abstain"]
    RG -->|Yes| A["Assess evidence requirements<br/>Gemini + validated quotes"]
    A --> Q{"All essential requirements<br/>supported?"}
    Q -->|Yes| AN["Generate grounded answer<br/>Gemini Flash-Lite"]
    Q -->|"No; retry available"| CR["Correct once: search missing facets<br/>protect selected evidence"]
    CR --> A
    Q -->|"No; retry exhausted"| X
    A -->|"Invalid assessment"| X
    AN --> CV["Validate citation IDs"]
    CV --> N["Advisory NLI claim verification"]
    N --> OUT["Answer + references + diagnostics"]
    X --> OUT
```

The compiled LangGraph has five application nodes: `retrieve`, `assess`, `correct`, `answer` and `abstain`. Retrieval gating and selection occur within the retrieval logic; generation and post-generation checks occur in the answer pipeline. The controller runs at most one corrective pass, with up to three focused corrective searches. It checks evidence quotes against the provided context, not against benchmark labels.

The global comparison mode bypasses source-conditioned retrieval and the corrective graph, but reuses the same underlying models, relevance gate, top-10 retrieval budget and 12,000-character context budget. It uses the original standard answer prompt, while the corrective mode uses the refined atomic-claim prompt. Thus, the final evaluation is an end-to-end system comparison, not an isolated ablation of any single component.

### Technology stack

| Layer | Tools / models |
| --- | --- |
| PDF ingestion | PyMuPDF, pymupdf4llm |
| Chunking | LangChain text splitters, BGE tokenizer |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dimensions) |
| Dense retrieval | FAISS IndexFlatIP |
| Sparse retrieval | BM25 |
| Fusion | Reciprocal rank fusion (RRF) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Orchestration | LangGraph |
| Generation | Google GenAI SDK, `gemini-3.5-flash-lite` |
| Claim support | `cross-encoder/nli-MiniLM2-L6-H768` |
| UI | Streamlit |
| Runtime | Python, PyTorch, NumPy, Pandas |

## Benchmark results

### Evaluation protocol

The benchmark was divided conservatively into three roles:

| Dataset | Count | Role |
| --- | ---: | --- |
| Reviewed development questions | 60 (58 after excluding two confirmed overlaps) | Development, tuning and failure analysis |
| Previously exposed regression questions | 24 | Historical/regression comparisons; not an unbiased final test |
| Fresh frozen holdout | 40 | Paired final evaluation only |

The final holdout included 16 single-document, 12 multi-document, 8 hard-negative and 4 out-of-domain questions (28 answerable, 12 unanswerable). It was AI-assisted, screened against historical question sets for lexical/semantic overlap, checked against the extracted corpus and frozen before the final optimization stage. A separate system freeze records code and data hashes, environment versions and configuration. The evaluation ran **80/80 system-question pairs** in alternating mode order.

### Frozen holdout comparison

| Metric | Global baseline | Corrective RAG |
| --- | ---: | ---: |
| Annotated evidence Recall@10 | 54.76% | **68.75%** |
| Multi-document Evidence Recall@10 | 36.11% | **64.58%** |
| Single-document Evidence Recall@10 | 68.75% | **71.88%** |
| Document Recall@10 | 97.02% | **100.00%** |
| Generation context evidence recall | **54.76%** | 53.57% |
| Answerable question coverage | **71.43% (20/28)** | 57.14% (16/28) |
| Unanswerable abstention | 100% (12/12) | 100% (12/12) |
| Answerability decision accuracy | **80.00%** | 70.00% |
| Citation ID validity | 100% | 100% |
| Micro NLI-estimated claim support | 6.94% (5/72) | 5.08% (3/59) |
| Mean end-to-end latency | **2.12 s** | 4.18 s |
| API attempts | **31** | 66 |
| Known total tokens | **84,101** | 198,012 |

**Interpretation:** Final retrieval increased by 13.99 percentage points (25.54% relative); multi-document retrieval increased by 28.47 percentage points (approximately 78.85% relative). The corrective mode is more conservative and computationally expensive. It does not improve negative abstention over this particular baseline, which already abstained on all 12 negatives.

Evidence recall is the mean fraction of annotated relevant chunk IDs retrieved per answerable question; alternative supporting passages can be valid but are not credited by exact-ID recall. Document recall measures expected source coverage. Answerable coverage and answerability decision accuracy do not evaluate factual correctness. Citation validity measures whether extracted references resolve to passages. Latency covers retrieval, controller, answer generation and verification; model initialization, warm-up and inter-run throttling are excluded from the final benchmark timing.

The table compares the controlled v1-style baseline against the frozen v2 system, **not** the original v1.0 release on a different test set.

The public, summary-only [benchmark results](docs/benchmark_summary.json) preserve the measured metrics and the evaluation's stated limitations without publishing held-out questions, answers or full extracted passages.

### Separate AI-assisted answer review

A qualitative post-evaluation review checked generated answers against reference answers and the cited extracted passages. It identified both false negatives from the technical NLI model and real generation failures, including misaligned numerical table columns.

| Review outcome (28 answerable questions) | Global baseline | Corrective RAG |
| --- | ---: | ---: |
| Fully correct | 11 | 12 |
| Partially correct | 6 | 3 |
| Incorrect | 1 | 1 |
| Abstained (including semantic refusals) | 10 | 12 |
| Fully correct among automatically detected non-abstained answers | 11/20 (55%) | 12/16 (75%) |
| Fully correct across all answerable questions | 11/28 (39.29%) | 12/28 (42.86%) |

Both modes canonically abstained on the 12 benchmark-labeled negatives. Two baseline outputs were classified as semantic refusals in this review even though the automatic citation validator did not classify them as abstentions, explaining the coverage/abstention discrepancy.

These judgments come from one AI-assisted reviewer rather than independent human annotators. Borderline full-versus-partial labels are subjective. The conditional 75% is not overall answer accuracy or a claim of independently validated hallucination reduction. Original benchmark metrics were preserved unchanged.

## Installation

The project was developed on Windows with Python 3.10 and CUDA-capable NVIDIA hardware. CPU inference is supported by model device selection but may be substantially slower. The following setup is a reconstruction of the development environment; a clean-machine installation and reproduction of the original PDF corpus have not been independently verified.

### 1. Clone and prepare an environment

```powershell
git clone https://github.com/preranadas03/ScholarAI.git
cd ScholarAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a PyTorch build compatible with your operating system and GPU, if applicable, using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). The original run used a CUDA build and CPU FAISS. After installing PyTorch:

```powershell
python -m pip install -r requirements-v2.txt
python -m pip check
```

If developing in an existing working virtual environment, retain its compatible PyTorch build and do not reinstall unnecessarily.

### 2. Configure Gemini

Create a local `.env` file in the repository root:

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Use a Gemini model available to your account. Changing the model changes the configuration and makes results non-equivalent to the recorded run. Never commit the key or upload `.env`. Retrieval and NLI inference run locally, but submitted questions and retrieved passages are sent to Gemini for evidence assessment and answer generation. Usage is subject to provider quotas and pricing.

### 3. Prepare local corpus artifacts

If you already have the original validated chunks, embeddings, FAISS index and embedding manifest, retain them rather than rebuild.

For a new checkout, the corpus scripts retrieve the configured arXiv papers, extract text, validate chunks and construct the local artifacts:

```powershell
python -m src.expand_corpus
python -m src.ingestion
python -m src.token_chunking
python -m src.generate_embeddings
python -m src.vector_index
```

Run this sequence in a fresh working copy only if you intend to build a new corpus. Unversioned arXiv PDF URLs, PDF extraction/library versions, model revisions and file line endings can change the resulting text or hashes. Rebuilding is not guaranteed to recreate the original frozen 3,200-chunk corpus byte-for-byte; do not overwrite existing evaluated artifacts in an attempt to reproduce the frozen run.

The runtime requires these local files:

- `data/processed/validated_chunks.json`
- `data/processed/embeddings.npy`
- `data/processed/embedding_manifest.json`
- `data/processed/research_index.faiss`

The index loader validates hashes, chunk order, vector shape and FAISS consistency. Source papers and model weights are kept outside version control. Consult source licenses and arXiv metadata for individual paper rights.

## Usage

### Streamlit workspace

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://localhost:8501`. The first question initializes the local model resources; subsequent questions reuse them.

- **Research assistant:** choose **Corrective RAG** or **Global baseline**, submit a question and inspect answers, evidence, workflow and claim verification.
- **Benchmark results:** display the saved final comparison without issuing API calls.
- **Research corpus:** browse existing indexed text by paper and PDF page without issuing API calls.

To display the published benchmark summary in a new checkout that has no private comparison report, copy it to the filename expected by the dashboard:

```powershell
New-Item -ItemType Directory -Force data/evaluation | Out-Null
if (-not (Test-Path data/evaluation/v2_fresh_holdout_comparison.json)) {
    Copy-Item docs/benchmark_summary.json data/evaluation/v2_fresh_holdout_comparison.json
}
```

This is a summary for display, **not** a resumable evaluation checkpoint. Never overwrite an original record-level comparison report with it. The optional local answer review is displayed only when its input fingerprint matches the private report. The summary is also embedded in the README for readers without a Gemini API key or local model installation.

### Command-line research assistant

```powershell
python -m src.corrective_rag --help
python -m src.corrective_rag --top-k 10
```

The CLI and Streamlit modes use the same corrective backend. The benchmark uses the fixed top-10 setting.

## Repository layout

Key implementation files (historical experiments and audit utilities may also be retained):

```text
ScholarAI/
├── app.py                         # Streamlit workspace
├── README.md
├── requirements-v2.txt            # Application dependencies
├── docs/
│   └── benchmark_summary.json      # Public metrics, no held-out questions
├── src/
│   ├── expand_corpus.py            # Paper collection
│   ├── document_loader.py         # Page-aware PDF extraction
│   ├── ingestion.py               # Preprocessing and chunking
│   ├── token_chunking.py           # Token validation / splitting
│   ├── generate_embeddings.py
│   ├── vector_index.py
│   ├── semantic_search.py
│   ├── sparse_search.py
│   ├── hybrid_search.py
│   ├── reranked_search.py
│   ├── adaptive_search.py
│   ├── document_scoped_search.py   # Earlier retrieval approach
│   ├── source_conditioned_search.py
│   ├── context_builder.py
│   ├── rag_pipeline.py
│   ├── corrective_rag.py           # Conditional LangGraph workflow
│   ├── citation_validator.py
│   ├── claim_verifier.py
│   ├── evaluate_corrective_dev.py
│   └── evaluate_fresh_holdout.py
└── data/                          # Local artifacts (not a public full-text dataset)
    ├── papers/
    ├── processed/
    └── evaluation/
```

## Evaluation and reproducibility

The original evaluated commit, code/data hashes, environment versions and paired schedule are recorded in the private `data/evaluation/v2_system_freeze_manifest.json`. The public summary includes its SHA256 fingerprint and that of the original comparison report.

The final comparison requires the original frozen corpus, index artifacts, fresh holdout dataset and freeze manifest, completed refined development report, exact relevant code and compatible environment. The freeze manifest includes the Git commit. A later presentation-only commit or dependency change can therefore prevent resume verification; this is intentional to avoid mixing different evaluated systems. A fresh clone with newly rebuilt data is not an exact replay of the frozen experiment.

The evaluator was run locally with the following protocol:

```powershell
python -m src.evaluate_fresh_holdout --freeze-only
python -m src.evaluate_fresh_holdout
# Only after an interrupted run with matching frozen configuration:
python -m src.evaluate_fresh_holdout --resume
```

The first command creates the system freeze without Gemini API requests; subsequent commands persist each completed mode/question result. Do not execute the benchmark just to populate the UI, regenerate the original holdout, or tune parameters using final evaluation results. The public summary is enough to inspect the recorded metrics.

## Limitations

- The corpus is limited to 20 selected machine learning papers; coverage is not general-purpose research search.
- Multi-document evidence recall improved, but selective abstention reduces answer coverage and doubles average end-to-end latency in the recorded sample.
- PDF extraction can flatten mathematical notation and table structure. Correct retrieval/citations do not prevent incorrect numerical reasoning.
- Generic NLI classifiers can underestimate support for technical equations, tables and multi-passage reasoning, including false negatives and false conflict predictions. NLI is advisory only.
- Benchmarks were constructed and screened using developer/AI-assisted review. The fresh holdout is not an externally administered blind test and has limited sample size. Shared source papers and concepts may create dependencies.
- The benchmark measures annotated exact-chunk retrieval; labels need not enumerate every valid passage. Neither citation validity nor answerability decision accuracy is factual answer accuracy.
- Gemini usage depends on external availability, quotas and model behavior; generated outputs can vary.
- The Streamlit app is a local research prototype, not a multi-user production service. The graph is bounded by design and may abstain even when sufficient evidence exists.

## Author

Prerana Priyadarsini Das · AI/ML and Generative AI portfolio project.
