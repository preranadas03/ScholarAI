# ScholarAI

**An evidence-aware retrieval-augmented research assistant for machine learning literature.**

ScholarAI indexes a curated corpus of machine learning research papers and uses a hybrid retrieval pipeline to answer technical questions with source references. It combines document-aware retrieval, abstention, citation validation and claim-level semantic verification so users can inspect both the answer and its supporting evidence.

The goal is not to guarantee correctness, but to make the retrieval and generation process measurable, inspectable and transparent about uncertainty.

## Features

- Research questions over 20 papers covering Transformers, retrieval-augmented generation, fine-tuning and model efficiency.
- FAISS dense retrieval and BM25 sparse retrieval, combined using reciprocal rank fusion.
- Cross-encoder reranking, adaptive retrieval and document-scoped search for explicit two-paper comparisons.
- Relevance gating before generation and abstention when supplied evidence is insufficient.
- Page-level citations and inspectable source passages.
- Claim extraction, NLI-based evidence assessment and explicit reliability warnings.
- A Streamlit research workspace, session history, searchable paper library, downloadable research reports and evaluation dashboard.
- Offline retrieval experiments and baseline-versus-enhanced holdout comparisons.

## Architecture

```mermaid
flowchart TD
    P[Research PDFs] --> X[Markdown extraction and preprocessing]
    X --> C[Character chunking and token validation]
    C --> E[BGE embeddings]
    E --> F[FAISS vector index]
    C --> B[BM25 sparse index]
    Q[Research question] --> D[Adaptive or document-scoped retrieval]
    F --> D
    B --> D
    D --> H[Hybrid fusion and cross-encoder reranking]
    H --> G{Relevance gate}
    G -->|Rejected| A[Abstain before generation]
    G -->|Accepted| R[Rank balancing and bounded context]
    R --> M[Gemini grounded generation]
    M --> V[Citation ID validation]
    V --> N[Claim extraction and NLI verification]
    N --> U[Answer, evidence and reliability assessment]
    A --> U
    U --> S[Streamlit interface and metrics]
```

The diagram describes the main execution path. If generation abstains or no usable context is available, semantic verification is skipped.

| Layer | Implementation |
|---|---|
| Document extraction | PyMuPDF and pymupdf4llm |
| Chunking | 800-character chunks, 150-character overlap; token validation and oversized-chunk correction |
| Dense embedding | `BAAI/bge-small-en-v1.5` |
| Dense vector index | FAISS inner-product search over normalized embeddings |
| Sparse retrieval | BM25 |
| Reranking | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Generation | Gemini API; evaluated with `gemini-3.5-flash-lite` |
| Semantic verification | `cross-encoder/nli-MiniLM2-L6-H768` |
| Interface | Streamlit |

The evaluated application uses top-k 10, relevance threshold −2.0, adaptive rank balancing and document-scoped retrieval. The relevance threshold is a cross-encoder logit threshold, not a calibrated probability.

## Corpus

| Item | Count |
|---|---:|
| Research papers | 20 |
| PDF pages | 462 |
| Validated chunks | 3,200 |

The source manifest records filenames, arXiv identifiers and page counts. The repository intentionally excludes the original PDFs, extracted corpus, generated embeddings, and FAISS index. The provided ingestion scripts rebuild these locally from the papers.

## Evaluation results

### Development retrieval benchmark

58 development questions were included, of which 44 were labeled answerable. The evidence labels were AI-assisted and pending human review. At top-k 10:

| Retrieval strategy | Evidence recall | Document recall | Mean retrieval latency |
|---|---:|---:|---:|
| Dense | 34.43% | 94.32% | 23 ms |
| Sparse | 32.69% | 93.18% | 16 ms |
| Hybrid | 37.99% | 94.32% | 41 ms |
| Cross-encoder reranked | 40.83% | 89.77% | 223 ms |
| Adaptive | 39.81% | 97.73% | 346 ms |

No Gemini API requests were made during this retrieval benchmark. These development results are not the final holdout results.

### End-to-end holdout

The enhanced configuration was evaluated on 24 held-out questions: 8 single-paper, 8 multi-paper, 4 hard-negative and 4 out-of-domain. The labels are AI-annotated or negative-screened and **pending human review**.

- Answered **13 of 16** answerable questions (81.25% non-abstention).
- Abstained on **8 of 8** unanswerable questions (100% on this small holdout).
- 5 unanswerable questions rejected before generation; 3 abstained during generation.
- 100% citation-reference validity among non-abstained answers.
- Semantic verification performed on 13 answers; estimated claim support **13.85%** over extracted claims.

#### Matched multi-document comparison

The baseline and enhanced runs share the same eight multi-document questions, corpus hash, generation model and top-k. The baseline uses the existing adaptive pipeline with document-scoped retrieval disabled; it is not the original dense-only system.

| Metric | Baseline | Enhanced |
|---|---:|---:|
| Answerable non-abstention | 87.50% | 100.00% |
| Context evidence recall | 26.04% | 33.33% |
| Complete document coverage | 100.00% | 100.00% |
| Valid citation references | 100.00% | 100.00% |
| Estimated claim support | 19.15% | 12.77% |
| Mean retrieval latency | 342 ms | 278 ms |
| Mean end-to-end latency | 4.17 s | 5.59 s |

The enhanced system improved context evidence recall and answer coverage on the matched sample, but increased total latency and reduced estimated claim support. This is a trade-off, not an across-the-board improvement.

**Interpretation:** Evidence recall measures coverage of annotated evidence IDs; citation validity checks reference existence. Neither assesses factual correctness. NLI support is an automated estimate for extracted claims, not answer accuracy. The holdout is small and has not been independently human-validated.

The public metrics snapshots in `data/evaluation_public/` retain the measured outcomes and configuration hashes without redistributing source passages, generated answers or raw claim-verification traces. They are not replacement inputs for the raw evaluation scripts.

## Run locally

### 1. Create an environment

The tested development environment was Windows, Python 3.10, 16 GB RAM, Intel Core i5-13420H and an NVIDIA RTX 2050 (4 GB). The installed PyTorch build was 2.14.1+cu126. The code can select CPU when CUDA is not available, but performance and installation can differ by platform. A fresh installation on another machine has not yet been fully tested.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

For a CUDA-enabled installation, select a compatible PyTorch build for your OS and hardware using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). The requirements file pins the base PyTorch version; the platform-specific build is not forced. If needed, install the matching PyTorch build before the remaining requirements.

### 2. Configure Gemini

```powershell
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` to your own key in the local `.env` file. The default model is the one used for the measured evaluation; model availability and quota may depend on your API account. A different model makes the original evaluation results non-equivalent. Never commit your API key.

### 3. Build the research index

From the repository root, run the following in order:

```powershell
python -m src.expand_corpus
python -m src.ingestion
python -m src.token_chunking
python -m src.generate_embeddings
python -m src.vector_index
```

These steps download the papers, preprocess and validate text chunks, generate dense embeddings and create the FAISS index. Model weights and paper downloads require network access. Allow each step to finish successfully before continuing. This setup does not use the Gemini API.

Rebuilding can produce different corpus hashes if PDF versions, extraction behavior or dependencies differ. The app discloses when the saved evaluation does not match the current corpus.

### 4. Start the application

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the address shown in the terminal. The research workspace uses the Gemini API only when a query reaches generation. The paper library and saved evaluation dashboard do not call Gemini.

If Streamlit generates watcher-related optional Transformers vision-module warnings, the provided config disables file watching. Restart the application after source changes. ScholarAI does not require torchvision for its text-based pipeline.

## Testing

Run these offline unit tests without contacting the Gemini API:

```powershell
python -m unittest src.answer_reliability_test src.claim_extractor_test src.rank_balancing_test
python -m src.citation_validator
```

The first command exercises 51 existing unit tests covering reliability-state handling, claim extraction and rank balancing.

The repository also includes research and evaluation scripts. Some integration tests require local index artifacts and model weights; tests with the live pipeline can call Gemini.

### Re-run the final holdout (optional)

This is not required to launch ScholarAI. Running live evaluations may consume API quota or incur usage charges. The baseline script evaluates only the eight matched multi-document questions:

```powershell
python -m src.evaluate_final_holdout --mode baseline --limit 8 --run
python -m src.evaluate_final_holdout --mode enhanced --limit 24 --run
python scripts/export_public_evaluation.py
```

The evaluation runner saves incremental progress and rejects incompatible corpus or dataset hashes. Use a separate copy of the original result files if you want to preserve an older evaluation run. The export script makes a metrics-only public version without modifying raw results.

## Repository guide

```text
ScholarAI/
├── app.py                        # Streamlit interface
├── .streamlit/config.toml         # Theme and local watcher settings
├── .env.example                  # Safe configuration template
├── requirements.txt
├── scripts/
│   └── export_public_evaluation.py
├── src/
│   ├── expand_corpus.py
│   ├── ingestion.py
│   ├── token_chunking.py
│   ├── generate_embeddings.py
│   ├── vector_index.py
│   ├── rag_pipeline.py
│   ├── document_scoped_search.py
│   ├── claim_verifier.py
│   └── ...                       # Models, retrieval, verification, tests and experiments
└── data/
    ├── corpus_manifest.json
    ├── evaluation/               # Selected evaluation question datasets
    └── evaluation_public/        # Metrics-only results
```

## Known limitations

- The corpus is deliberately small and restricted to its 20 indexed papers.
- Broad topic fragments can cause unnecessary abstention even when the corpus contains relevant papers. A complete research question is generally more effective.
- Domain-overlapping examples inside research papers can pass the relevance gate, even when they cannot answer the user's question.
- Evidence extraction, especially from equations and page layouts, is imperfect.
- NLI can miss correctly supported claims or flag a potential conflict even when a passage directly supports the claim. It is not a calibrated factual-correctness classifier.
- The limited holdout and AI-assisted labels do not establish performance on general research questions.
- Search history is session-local and is not used as conversational memory.
- The local app assumes one Gemini configuration and is not hardened as a multi-user public service.

## Sources and data handling

The corpus references the original research publications via arXiv. Rights in those publications, pretrained models and third-party libraries remain with their respective owners. This repository shares the source code, evaluation questions and derived metrics; raw PDF contents, evidence exports, generated artifacts and API secrets are kept local. Consult each model and paper's terms before redistributing material.
