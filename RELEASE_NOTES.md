# ScholarAI 2.0 — Evidence-aware corrective RAG

## What's new
- Source-conditioned multi-document retrieval using hybrid dense/sparse candidates and cross-encoder reranking.
- Bounded LangGraph workflow: retrieve, assess, correct once, reassess, then answer or abstain.
- Inspectable citation references and advisory claim-level NLI verification.
- Streamlit workspace with global baseline and corrective modes, evidence, workflow, corpus browsing and benchmark dashboard.
- Conservative benchmark assignment, frozen 40-question holdout and resumable 80-run paired evaluation.

## Measured results (controlled global baseline vs corrective RAG)
- Overall Evidence Recall@10: 54.76% → 68.75%.
- Multi-document Evidence Recall@10: 36.11% → 64.58%.
- Document Recall@10: 97.02% → 100%.
- Unanswerable abstention: 12/12 in both modes.
- Answerable coverage: 71.43% → 57.14%; average latency: 2.12 s → 4.18 s.
- Citation ID validity: 100% in both modes; this does not establish factual correctness.

The AI-assisted frozen holdout is not an independently administered blind test. Corrective RAG improves retrieval but remains conservative; NLI estimates are advisory and can be unreliable for technical claims. See the README and public summary for the full protocol, trade-offs and limitations.
