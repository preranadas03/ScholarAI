"""ScholarAI 2.0 — local research assistant.

Place at the repository root and run: python -m streamlit run app.py
Uses the frozen backend without modifying it. Questions are independent,
not a conversational memory. Only a submitted question invokes Gemini.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"
EVAL = DATA / "evaluation"
CORPUS = DATA / "processed" / "validated_chunks.json"
REPORT = EVAL / "v2_fresh_holdout_comparison.json"
REVIEW = EVAL / "v2_fresh_holdout_answer_review.json"
FREEZE = EVAL / "v2_system_freeze_manifest.json"
TOP_K = 10
MODES = {
    "Corrective RAG": "corrective_v2",
    "Global baseline": "global_baseline",
}
EXAMPLES = (
    ("LoRA", "How does low-rank adaptation reduce the number of trainable parameters?"),
    ("Retrieval", "How does dense passage retrieval represent questions and passages?"),
    ("Comparison", "Compare how LoRA and QLoRA reduce fine-tuning memory requirements."),
)
STATUS_LABELS = {
    "INSUFFICIENT_INFORMATION": "Insufficient evidence",
    "CITATION_ISSUES": "Citation issues",
    "POTENTIAL_EVIDENCE_CONFLICT": "Potential evidence conflict",
    "INCOMPLETE_GENERATION": "Potentially incomplete answer",
    "VERIFICATION_UNAVAILABLE": "Verification unavailable",
    "VERIFICATION_DISABLED": "Verification disabled",
    "VERIFICATION_INCONCLUSIVE": "Verification inconclusive",
    "EVIDENCE_SUPPORTED": "Extracted claims supported",
    "PARTIALLY_SUPPORTED": "Some claims supported",
}

CSS = """
<style>
.block-container {max-width: 1310px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {font-size:1.35rem;}
[data-testid="stMetric"] {border:1px solid rgba(120,140,145,.24); border-radius:12px;
padding: .75rem .95rem; min-height: 98px;}
[data-testid="stMetricLabel"] {font-size:.82rem; opacity:.9;}
[data-testid="stMetricValue"] {font-size:1.65rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;}
.stTabs [data-baseweb="tab"] {font-weight:600;}
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {
background:#16786d; border-color:#16786d; color:white; font-weight:650;}
.stButton button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
background:#10675e; border-color:#10675e;}
.scholar-header {display:flex; align-items:center; gap:.83rem; margin:.1rem 0 .35rem;}
.scholar-mark {width:44px;height:44px;background:#16786d;border-radius:12px;display:grid;place-items:center;
font:700 1.3rem Georgia,serif;color:#fff;flex:none;letter-spacing:-.04em;}
.scholar-title {font-size:2rem;font-weight:720;letter-spacing:-.055em;line-height:1.15;}
.scholar-kicker {font-size:.76rem;letter-spacing:.06em;text-transform:uppercase;color:#438b80;
font-weight:700;}
.scholar-section {font-size:1.16rem;font-weight:640;letter-spacing:-.02em;margin:.3rem 0 .2rem;}
</style>
"""

@dataclass
class Engine:
    graph: object
    lock: object


@st.cache_resource(show_spinner=False)
def get_engine():
    # Delay imports and GPU model initialization until an actual query.
    from src.corrective_rag import CorrectiveRAG
    return Engine(CorrectiveRAG(), threading.RLock())


@st.cache_data(show_spinner=False)
def load_json(path_str, modified_ns):
    # modified_ns invalidates the cache after the file changes.
    with open(path_str, "r", encoding="utf-8-sig") as file:
        return json.load(file)


def read_json_if_present(path):
    if not path.is_file():
        return None
    try:
        return load_json(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError, TypeError):
        return None


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def corpus_summary(chunks):
    if not isinstance(chunks, list):
        return Counter(), {}
    counts = Counter()
    pages = {}
    for chunk in chunks:
        source = chunk.get("source", "Unknown")
        counts[source] += 1
        pages.setdefault(source, set()).add(chunk.get("page"))
    return counts, pages


def percent(value):
    return "—" if value is None else f"{value * 100:.2f}%"


def number(value):
    return "—" if value is None else f"{value:,}"


def seconds(value):
    return "—" if value is None else f"{value / 1000:.2f} s"


def readable_status(value):
    return STATUS_LABELS.get(value, str(value or "Unknown").replace("_", " ").title())


def baseline_answer(graph, query):
    """Same controlled global baseline protocol as evaluate_fresh_holdout.py."""
    from src.adaptive_search import AdaptiveSearch
    start = time.perf_counter()
    raw = dict(AdaptiveSearch.search(graph.pipeline.search_engine, query, top_k=TOP_K))
    raw["selection_locked"] = True
    initial = [item["chunk_id"] for item in raw["results"]]
    result = graph.pipeline.answer(
        query, top_k=TOP_K, retrieval_override=raw, atomic_claims=False
    )
    result["graph_diagnostics"] = {
        "trace": ["global_retrieve", "baseline_answer_or_abstain"],
        "corrections": 0, "correction_queries": [], "assessments": [],
        "initial_chunk_ids": initial,
        "final_chunk_ids": [item["chunk_id"] for item in result["retrieval"]["results"]],
        "total_api_attempts": result["api_attempts"],
        "total_token_usage": result["token_usage"],
        "controller_llm_calls": 0, "controller_api_attempts": 0,
        "controller_ms": 0.0,
        "graph_total_ms": (time.perf_counter() - start) * 1000,
    }
    return result


def run_query(question, mode):
    engine = get_engine()
    # Both modes reuse the same dense/BM25/reranker/LLM/NLI resources.
    # Serialize calls for the local instance to avoid concurrent GPU inference.
    with engine.lock:
        if mode == "corrective_v2":
            return engine.graph.answer(question, top_k=TOP_K)
        if mode == "global_baseline":
            return baseline_answer(engine.graph, question)
        raise ValueError("Unknown retrieval mode.")


def export_answer(question, mode_label, response):
    citation = response.get("citation_validation") or {}
    reliability = response.get("reliability") or {}
    diag = response.get("graph_diagnostics") or {}
    lines = [
        "# ScholarAI 2.0 research answer", "", f"Mode: {mode_label}",
        "", "## Question", "", question, "", "## Answer", "", response.get("answer", ""),
        "", "## Cited evidence", ""
    ]
    sources = citation.get("resolved_sources") or []
    if not sources:
        lines.append("No resolved citation references.")
    for src in sources:
        lines.append(
            f"- [{src.get('reference_id', '?')}] {src.get('source', '?')}, "
            f"PDF page {src.get('page', '?')} — {src.get('chunk_id', '?')}"
        )
    lines += [
        "", "## Execution", "",
        f"- Workflow: {' → '.join(diag.get('trace', []))}",
        f"- Automated assessment: {readable_status(reliability.get('status'))}",
        "- NLI and citation checks are advisory; inspect the cited papers.",
    ]
    return "\n".join(lines)


def show_reliability(response):
    reliability = response.get("reliability") or {}
    citation = response.get("citation_validation") or {}
    status = reliability.get("status")
    msg = reliability.get("message") or ""
    if citation.get("abstained"):
        st.warning("**Insufficient evidence** — the system declined to give a full answer.")
        if response.get("abstention_reason"):
            st.caption("Reason: " + str(response["abstention_reason"]).replace("_", " "))
    elif status == "EVIDENCE_SUPPORTED":
        st.info("**Automated check:** extracted claims were classified as supported. Review the citations.")
    elif status:
        st.warning("**" + readable_status(status) + "** — " + msg)
    for warning in reliability.get("warnings") or []:
        st.caption(str(warning))
    st.caption("Citation IDs and NLI predictions are not guarantees of factual correctness.")


def source_card(src, cited=False):
    ref = src.get("reference_id", "?")
    name = src.get("source", "Unknown")
    page = src.get("page", "?")
    label = f"[{ref}] {name} · PDF page {page}"
    if cited:
        label += " — cited"
    with st.expander(label):
        st.caption("Chunk ID: " + str(src.get("chunk_id", "Unknown")))
        st.text(src.get("text", "Passage unavailable."))


def evidence_panel(response):
    citation = response.get("citation_validation") or {}
    context = response.get("evidence_sources") or {}
    cited_ids = set(citation.get("valid_ids") or [])
    st.subheader("Evidence")
    st.caption("The passages below were supplied to the answer generator.")
    if not context:
        st.info("No generation context was sent. Inspect the retrieval results in the workflow tab.")
        return
    cited = [src for ref, src in context.items() if ref in cited_ids]
    uncited = [src for ref, src in context.items() if ref not in cited_ids]
    st.write(f"{len(cited)} cited passages · {len(context)} context passages")
    if not cited:
        st.warning("No valid cited passage IDs in the answer.")
    for source in cited:
        source_card(source, cited=True)
    if uncited:
        st.markdown("**Other context passages**")
        for source in uncited:
            source_card(source)


def workflow_panel(response, mode_label):
    diag = response.get("graph_diagnostics") or {}
    retrieval = response.get("retrieval") or {}
    gate = response.get("relevance_gate") or {}
    st.subheader("Execution trace")
    trace = diag.get("trace") or []
    if trace:
        st.code(" → ".join(trace), language=None)
    else:
        st.caption("No trace available.")
    metrics = st.columns(4)
    metrics[0].metric("Latency", seconds(diag.get("graph_total_ms")))
    metrics[1].metric("Corrections", number(diag.get("corrections", 0)))
    metrics[2].metric("API attempts", number(diag.get("total_api_attempts")))
    metrics[3].metric("Known total tokens", number((diag.get("total_token_usage") or {}).get("total_tokens")))
    st.caption("Live latency may include the initial lazy NLI model load. API attempts include controller and answer generation.")
    st.write("**Retrieval strategy:**", str(retrieval.get("strategy", "Unknown")).replace("_", " "))
    st.write("**Relevance gate:**", "Blocked" if gate.get("blocked") else "Passed" if gate.get("accepted") else "Not accepted")
    top_score = gate.get("top_score")
    if top_score is not None:
        st.caption(f"Top relevance logit: {top_score:.3f} · threshold: {gate.get('threshold')}")
    st.write(f"**Final selected passages:** {len(retrieval.get('results') or [])} · "
             f"**Generation context:** {response.get('context_characters', 0):,} characters")
    initial = diag.get("initial_chunk_ids") or []
    final = diag.get("final_chunk_ids") or []
    if initial or final:
        with st.expander("Initial and final retrieval IDs"):
            st.write("Initial:", initial)
            st.write("Final:", final)
    assessments = diag.get("assessments") or []
    if assessments:
        st.markdown("#### Evidence sufficiency assessments")
        for index, a in enumerate(assessments, start=1):
            with st.expander(f"Assessment {index} — " +
                             ("sufficient" if a.get("sufficient") else "insufficient"),
                             expanded=index == len(assessments)):
                if a.get("error"):
                    st.warning(str(a["error"]))
                for f in a.get("facets") or []:
                    status = str(f.get("status", "unknown")).upper()
                    st.write("**" + status + "** — " + str(f.get("requirement", "")))
                    if f.get("source"):
                        st.caption("Source: " + str(f["source"]))
                    if f.get("search_query"):
                        st.caption("Search query: " + str(f["search_query"]))
                    for e in f.get("evidence") or []:
                        st.caption(str(e.get("chunk_id", "")))
                        quote = e.get("quote") or e.get("text") or e.get("anchor_text")
                        if quote:
                            st.text(str(quote))
    corrections = diag.get("correction_queries") or []
    if corrections:
        st.markdown("#### Corrective searches")
        for n, correction in enumerate(corrections, start=1):
            with st.expander(f"Search {n} · {correction.get('source') or 'global'}"):
                st.write(correction.get("query", ""))
                st.write("Inserted:", correction.get("inserted_chunk_ids", []))
                st.write("Removed:", correction.get("removed_chunk_ids", []))
    elif mode_label == "Global baseline":
        st.caption("The global baseline does not use the LangGraph assessment/correction loop.")
    st.markdown("#### Retrieved passages")
    for i, item in enumerate(retrieval.get("results") or [], start=1):
        with st.expander(f"Rank {i} · {item.get('source', '?')} · PDF page {item.get('page', '?')}"):
            st.caption("Chunk ID: " + str(item.get("chunk_id", "?")))
            st.text(item.get("text", ""))


def verification_panel(response):
    st.subheader("Claim-level verification")
    st.caption("NLI is an advisory model. Unverified does not imply false, and even supported claims require review.")
    v = response.get("semantic_verification") or {}
    if not response.get("verification_performed") or not v:
        reason = response.get("verification_skip_reason")
        st.info("Verification was not performed." + (f" Reason: {reason}." if reason else ""))
        return
    counts = v.get("status_counts") or {}
    cols = st.columns(3)
    cols[0].metric("Extracted claims", number(v.get("total_claims")))
    cols[1].metric("NLI-supported", number(counts.get("SUPPORTED", 0)))
    cols[2].metric("Estimated support", percent(v.get("support_ratio")))
    st.dataframe(
        pd.DataFrame([{"Classification": k.replace("_", " ").title(), "Claims": val}
                      for k, val in counts.items()]),
        hide_index=True, use_container_width=True
    )
    for claim in v.get("claims") or []:
        title = f"{claim.get('claim_id', '?')} · {claim.get('verification_status', 'Unknown')}"
        with st.expander(title):
            st.write(claim.get("text", ""))
            st.caption("Citation IDs: " + (", ".join(claim.get("citation_ids") or []) or "None"))
            pair_rows = []
            for pair in claim.get("verification_results") or []:
                scores = pair.get("scores") or {}
                pair_rows.append({
                    "References": ", ".join(pair.get("reference_ids") or []),
                    "Result": pair.get("verification_status"),
                    "Entailment": percent(scores.get("entailment")),
                    "Contradiction": percent(scores.get("contradiction")),
                    "Neutral": percent(scores.get("neutral")),
                    "Reason": pair.get("reason"),
                })
            if pair_rows:
                st.dataframe(pd.DataFrame(pair_rows), hide_index=True, use_container_width=True)


def ask_page():
    st.header("Research assistant")
    st.caption("Ask research questions about the indexed papers. Each question is evaluated independently.")
    if "question" not in st.session_state:
        st.session_state.question = ""
    st.radio("Retrieval mode", tuple(MODES), horizontal=True, key="scholar_mode",
             help="Corrective RAG uses source-conditioned retrieval and LangGraph; the baseline uses global adaptive retrieval.")
    examples = st.columns(3)
    for col, (label, example) in zip(examples, EXAMPLES):
        col.button(label, key="example_" + label, use_container_width=True,
                   on_click=set_question, args=(example,))
    with st.form("question_form"):
        question = st.text_area(
            "Your research question", key="question", height=110,
            placeholder="What would you like to understand about the papers?",
            max_chars=2500
        )
        submitted = st.form_submit_button("Ask ScholarAI", type="primary", use_container_width=True)
    if submitted:
        query = (question or "").strip()
        if not query:
            st.warning("Please enter a question.")
        else:
            mode_label = st.session_state.scholar_mode
            try:
                with st.spinner("Retrieving, assessing evidence and generating an answer. The first query also loads the models..."):
                    response = run_query(query, MODES[mode_label])
                st.session_state["scholar_last"] = {
                    "question": query, "mode": mode_label, "response": response
                }
            except Exception as error:
                # Display a safe actionable message without exposing credentials or raw API errors.
                if str(getattr(error, "code", "")) == "429":
                    st.error("Gemini quota or rate limit reached. Wait until the quota resets, then submit again.")
                else:
                    st.error(f"Could not complete this question ({type(error).__name__}). "
                             "Check that the project artifacts, .env key, model access and local dependencies are available.")
                if st.session_state.get("scholar_last"):
                    st.caption("The previous successful result is shown below.")
    saved = st.session_state.get("scholar_last")
    if saved is None:
        st.info("Submit a question to see its answer, cited passages, execution trace and claim verification.")
        return
    st.divider()
    response = saved["response"]
    st.markdown("### " + "Answer")
    st.write(saved["question"])
    st.caption(f"{saved['mode']} · {response.get('model', 'Unknown model')} · top-{TOP_K} retrieval")
    answer_tab, workflow_tab, claims_tab = st.tabs(["Answer & evidence", "Workflow", "Claim verification"])
    with answer_tab:
        answer_col, evidence_col = st.columns([1.65, 1.05], gap="large")
        with answer_col:
            with st.container(border=True):
                show_reliability(response)
                st.markdown(response.get("answer", ""), unsafe_allow_html=False)
                st.download_button("Export answer (.md)",
                                   export_answer(saved["question"], saved["mode"], response),
                                   file_name="scholarai_answer.md", mime="text/markdown",
                                   use_container_width=True)
        with evidence_col:
            evidence_panel(response)
    with workflow_tab:
        workflow_panel(response, saved["mode"])
    with claims_tab:
        verification_panel(response)


def set_question(value):
    st.session_state.question = value


def benchmark_page():
    st.header("Benchmark results")
    st.caption("Stored results from the frozen holdout; opening this page never executes the benchmark.")
    report = read_json_if_present(REPORT)
    if not isinstance(report, dict) or not report.get("complete") or report.get("completed_runs") != 80:
        st.warning("Completed 80-run comparison report not available. Place "
                   "data/evaluation/v2_fresh_holdout_comparison.json in the project.")
        return
    if FREEZE.is_file():
        if report.get("system_freeze_sha256") != file_sha(FREEZE):
            st.warning("Report and local system-freeze manifest do not match. Results are not displayed.")
            return
    else:
        st.caption("Local system-freeze manifest is missing; displaying the saved report without rechecking that fingerprint.")
    try:
        both = report["summary"]["by_mode"]
        base = both["global_baseline"]["overall"]
        v2 = both["corrective_v2"]["overall"]
        assert base["questions"] == v2["questions"] == 40
        multi_base = both["global_baseline"]["by_category"]["multi_document"]
        multi_v2 = both["corrective_v2"]["by_category"]["multi_document"]
    except (KeyError, TypeError, AssertionError):
        st.error("Stored report has an unexpected schema.")
        return
    st.markdown("#### Retrieval performance")
    c = st.columns(3)
    for col, title, b, v in [
        (c[0], "Evidence Recall@10", base["final_evidence_recall"], v2["final_evidence_recall"]),
        (c[1], "Multi-document Recall@10", multi_base["final_evidence_recall"], multi_v2["final_evidence_recall"]),
        (c[2], "Document Recall@10", base["mean_final_document_recall"], v2["mean_final_document_recall"]),
    ]:
        col.metric(title, percent(v), f"{(v - b) * 100:+.2f} pp")
    chart_frame = pd.DataFrame({
        "Global baseline": [base["final_evidence_recall"] * 100,
                            multi_base["final_evidence_recall"] * 100,
                            base["mean_final_document_recall"] * 100],
        "Corrective RAG": [v2["final_evidence_recall"] * 100,
                           multi_v2["final_evidence_recall"] * 100,
                           v2["mean_final_document_recall"] * 100],
    }, index=["Overall evidence", "Multi-document evidence", "Document recall"])
    st.bar_chart(chart_frame, stack=False, horizontal=True, use_container_width=True,
                 color=["#8497a8", "#16786d"])
    st.caption("Recall (%) over annotated evidence or expected papers for answerable questions.")
    st.markdown("#### End-to-end trade-offs")
    metrics = [
        ("Answerable coverage", "answerable_coverage", percent),
        ("Unanswerable abstention", "unanswerable_abstention_rate", percent),
        ("Answerability decision accuracy (not factual accuracy)", "answerability_decision_accuracy", percent),
        ("Generation context evidence recall", "generation_context_evidence_recall", percent),
        ("Citation ID validity", "citation_id_validity_rate", percent),
        ("NLI-estimated claim support (micro)", "micro_nli_claim_support", percent),
        ("Mean latency", "mean_graph_latency_ms", seconds),
        ("API attempts", "total_api_attempts", number),
        ("Known total tokens", "known_total_tokens", number),
    ]
    table = pd.DataFrame([{
        "Metric": name, "Global baseline": formatter(base.get(key)),
        "Corrective RAG": formatter(v2.get(key))
    } for name, key, formatter in metrics])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("40 questions per mode (28 answerable and 12 unanswerable). Top-10 retrieval and a common context budget. "
               "Baseline is a controlled v1-style global retrieval comparison, not the historical release.")
    review = read_json_if_present(REVIEW)
    if isinstance(review, dict) and review.get("input_sha256") == file_sha(REPORT):
        try:
            rb = review["summary"]["global_baseline"]
            rv = review["summary"]["corrective_v2"]
            st.markdown("#### Separate answer correctness review")
            st.dataframe(pd.DataFrame([
                {"Metric": "Fully correct / 28 answerable",
                 "Global baseline": f"{rb['label_counts']['fully_correct']}/28",
                 "Corrective RAG": f"{rv['label_counts']['fully_correct']}/28"},
                {"Metric": "Fully correct among automatically detected non-abstained answers",
                 "Global baseline": percent(rb["fully_correct_among_original_non_abstained"]),
                 "Corrective RAG": percent(rv["fully_correct_among_original_non_abstained"])},
            ]), hide_index=True, use_container_width=True)
            st.caption("AI-assisted qualitative review, not independent human adjudication; conditional correctness is not overall accuracy.")
        except (KeyError, TypeError):
            st.caption("Optional review file has an unexpected schema.")
    elif REVIEW.is_file():
        st.caption("Optional review file could not be matched to the saved comparison report.")
    with st.expander("Evaluation limitations"):
        for limitation in report.get("limitations", []):
            st.write("• " + str(limitation))


def corpus_page(chunks, counts, pages):
    st.header("Research corpus")
    if not counts:
        st.warning("The indexed dataset is not available at data/processed/validated_chunks.json.")
        return
    cols = st.columns(3)
    cols[0].metric("Indexed papers", len(counts))
    cols[1].metric("Validated chunks", sum(counts.values()))
    cols[2].metric("Indexed PDF pages", sum(len(p - {None}) for p in pages.values()))
    st.caption("Browse the existing indexed documents. No new indexing or API requests are performed.")
    filter_text = st.text_input("Filter by filename", placeholder="e.g. lora").casefold().strip()
    shown = sorted(n for n in counts if filter_text in n.casefold())
    if not shown:
        st.info("No matching research paper.")
        return
    st.dataframe(pd.DataFrame([
        {"Paper": source, "Indexed chunks": counts[source],
         "Indexed PDF pages": len(pages[source] - {None})}
        for source in shown
    ]), hide_index=True, use_container_width=True)
    paper = st.selectbox("Inspect extracted passages", shown)
    selected = [x for x in chunks if x.get("source") == paper]
    page_list = sorted({x["page"] for x in selected if x.get("page") is not None})
    selected_page = st.selectbox("PDF page", page_list)
    for chunk in selected:
        if chunk.get("page") == selected_page:
            with st.expander(chunk.get("chunk_id", "Passage")):
                st.text(chunk.get("text", ""))


def main():
    st.set_page_config(page_title="ScholarAI | Research workspace", page_icon="📚",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    chunks = read_json_if_present(CORPUS)
    counts, pages = corpus_summary(chunks)
    with st.sidebar:
        st.markdown(
            '<div class="scholar-header"><div class="scholar-mark">S</div>'
            '<div><div style="font-size:1.35rem;font-weight:700;">ScholarAI</div>'
            '<div class="scholar-kicker">Research workspace</div></div></div>',
            unsafe_allow_html=True
        )
        st.divider()
        page = st.radio("Navigate", ("Research assistant", "Benchmark results", "Research corpus"),
                        label_visibility="collapsed", key="scholar_page")
        st.divider()
        st.markdown("**Indexed collection**")
        st.write(f"{len(counts)} research papers · {sum(counts.values()):,} chunks")
        st.caption("Hybrid search · Cross-encoder · LangGraph")
        st.caption("Local retrieval and NLI; submitted questions and retrieved evidence are sent to Gemini.")
        if st.button("Clear last answer", use_container_width=True,
                     disabled="scholar_last" not in st.session_state):
            st.session_state.pop("scholar_last", None)
            st.rerun()
    st.markdown(
        '<div class="scholar-header"><div><div class="scholar-kicker">Research workspace</div>'
        '<div class="scholar-title">ScholarAI 2.0</div></div></div>',
        unsafe_allow_html=True
    )
    if page == "Research assistant":
        ask_page()
    elif page == "Benchmark results":
        benchmark_page()
    else:
        corpus_page(chunks or [], counts, pages)


if __name__ == "__main__":
    main()
