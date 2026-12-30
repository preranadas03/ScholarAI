"""ScholarAI interface. The evaluated retrieval and generation backend is unchanged."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from threading import RLock
from time import perf_counter
from uuid import uuid4

import streamlit as st
from google.genai import errors

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TOP_K = 10
MAX_HISTORY = 25
PREFIX = "scholar_final_"
ADVISORY = "Automated evidence assessment is not a guarantee of factual correctness."

# Human-readable metadata for the original, evaluated 20-paper corpus.
# Unknown papers retain their manifest filename and are not assigned invented titles.
TITLES = {
    "transformer.pdf": ("Attention Is All You Need", "Architectures"),
    "bert.pdf": ("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "Architectures"),
    "rag.pdf": ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "Retrieval & RAG"),
    "lora.pdf": ("LoRA: Low-Rank Adaptation of Large Language Models", "Fine-tuning"),
    "qlora.pdf": ("QLoRA: Efficient Finetuning of Quantized LLMs", "Fine-tuning"),
    "roformer.pdf": ("RoFormer: Enhanced Transformer with Rotary Position Embedding", "Architectures"),
    "flashattention.pdf": ("FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", "Efficiency"),
    "transformer_xl.pdf": ("Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context", "Architectures"),
    "gpt3.pdf": ("Language Models are Few-Shot Learners", "Architectures"),
    "roberta.pdf": ("RoBERTa: A Robustly Optimized BERT Pretraining Approach", "Architectures"),
    "t5.pdf": ("Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", "Architectures"),
    "dpr.pdf": ("Dense Passage Retrieval for Open-Domain Question Answering", "Retrieval & RAG"),
    "colbert.pdf": ("ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT", "Retrieval & RAG"),
    "realm.pdf": ("REALM: Retrieval-Augmented Language Model Pre-Training", "Retrieval & RAG"),
    "self_rag.pdf": ("Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection", "Retrieval & RAG"),
    "adalora.pdf": ("AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning", "Fine-tuning"),
    "prefix_tuning.pdf": ("Prefix-Tuning: Optimizing Continuous Prompts for Generation", "Fine-tuning"),
    "adapterhub.pdf": ("AdapterHub: A Framework for Adapting Transformers", "Fine-tuning"),
    "gptq.pdf": ("GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", "Efficiency"),
    "awq.pdf": ("AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration", "Efficiency"),
}


def key(name):
    return PREFIX + name


def state(name, default=None):
    return st.session_state.get(key(name), default)


def put(name, value):
    st.session_state[key(name)] = value


def init_state():
    for name, value in {
        "history": [], "active_id": None, "saved_draft": "",
        "error": None, "page": "Research",
    }.items():
        if key(name) not in st.session_state:
            put(name, value)


def choose_question(question=""):
    put("saved_draft", question)
    put("question_widget", question)
    put("active_id", None)
    put("error", None)


def restore_result(item_id):
    item = next((x for x in state("history", []) if x["id"] == item_id), None)
    if item:
        put("active_id", item_id)
        put("saved_draft", item["query"])
        put("question_widget", item["query"])
        put("error", None)


def clear_history():
    put("history", [])
    choose_question()


def active_result():
    return next((x for x in state("history", []) if x["id"] == state("active_id")), None)


def store_response(query, response, wall_seconds):
    item = {
        "id": uuid4().hex,
        "query": query,
        "response": response,
        "wall_seconds": wall_seconds,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    put("history", [item, *state("history", [])][:MAX_HISTORY])
    put("active_id", item["id"])
    put("error", None)
    return item


@st.cache_data(show_spinner=False)
def _read_json(path, mtime_ns):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_data(relative_path):
    path = DATA / relative_path
    try:
        return _read_json(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _file_sha256(path, mtime_ns):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def data_hash(relative_path):
    path = DATA / relative_path
    try:
        return _file_sha256(str(path), path.stat().st_mtime_ns)
    except OSError:
        return None


@st.cache_resource(show_spinner=False)
def pipeline_resource():
    # The project uses a single local Gemini configuration. Models are shared
    # within this Streamlit process; the lock serializes inference across tabs.
    from src.rag_pipeline import RAGPipeline
    return RAGPipeline(enable_document_scoped=True), RLock()


def arxiv_url(paper, page=None):
    arxiv_id = str(paper.get("arxiv_id", ""))
    if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", arxiv_id):
        return None
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    if page is not None:
        try:
            number = int(page)
            if number > 0:
                url += f"#page={number}"
        except (TypeError, ValueError):
            pass
    return url


def manifest():
    value = read_data("corpus_manifest.json")
    return value if isinstance(value, dict) else {}


def paper_catalog():
    return {p["filename"]: p for p in manifest().get("papers", []) if p.get("filename")}


def source_url(source, catalog):
    return arxiv_url(catalog.get(source.get("source"), {}), source.get("page"))


def title_for(filename):
    return TITLES.get(filename, (filename, "Other"))[0]


def pct(value):
    return "Not available" if value is None else f"{value:.1%}"


def ms(value):
    return "Not available" if value is None else f"{value:,.0f} ms"


def pretty(value):
    return str(value or "Not available").replace("_", " ").capitalize()


def get_error_message(exc):
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        if code == 429:
            return "Gemini rate limit or quota reached. Wait before attempting another search."
        if code in (401, 403):
            return "Gemini rejected access. Check the API key and project permissions in your local .env."
        return f"Gemini request failed (status {code or 'unknown'}). Try again when the service is available."
    if isinstance(exc, FileNotFoundError):
        return "A local model or index file is missing. Check data/processed and your model cache."
    return f"Search could not complete ({type(exc).__name__}). Check your terminal, local index and Gemini configuration."


def submit_question(question):
    query = question.strip()
    if not query:
        put("active_id", None)
        put("error", "Enter a research question before searching.")
        return False
    put("saved_draft", query)
    put("active_id", None)
    put("error", None)
    started = perf_counter()
    try:
        with st.spinner("Searching research passages and checking the generated answer…"):
            pipeline, lock = pipeline_resource()
            with lock:
                response = pipeline.answer(query, top_k=TOP_K)
        store_response(query, response, perf_counter() - started)
    except Exception as exc:
        # Do not echo exception content: SDK exceptions can include request secrets.
        put("error", get_error_message(exc))
    return True


def apply_css():
    st.markdown("""
<style>
.block-container {max-width: 1220px; padding-top: 2.5rem; padding-bottom: 4rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,148,174,.22);}
[data-testid="stMetric"] {border: 1px solid rgba(128,148,174,.26); border-radius: 13px; padding: 1rem;}
[data-testid="stMetricValue"] {font-weight: 650; letter-spacing: -.025em;}
[data-testid="stForm"] {border-radius: 14px; border-color: rgba(128,148,174,.3);}
[data-testid="stExpander"] {border-radius: 10px;}
[data-testid="stTabs"] [role="tablist"] {gap: 1rem;}
[data-testid="stText"], [data-testid="stText"] pre {white-space: pre-wrap !important; overflow-wrap: anywhere; line-height: 1.65;}
[data-testid="stSidebar"] button {text-align: left;}
</style>
""", unsafe_allow_html=True)


def sidebar():
    with st.sidebar:
        st.title("ScholarAI")
        st.caption("Evidence-based research")
        page = st.radio("Navigation", ["Research", "Paper library", "Evaluation"],
                        key=key("page"), label_visibility="collapsed")
        st.divider()
        if page == "Research":
            st.button("New question", type="primary", use_container_width=True,
                      on_click=choose_question, key=key("new"))
            history = state("history", [])
            st.markdown("**Recent searches**")
            if history:
                with st.container(height=280, border=False):
                    for item in history:
                        query = item["query"]
                        label = query if len(query) <= 44 else query[:43] + "…"
                        st.button(label, key=key("history_" + item["id"]),
                                  on_click=restore_result, args=(item["id"],),
                                  help=query,
                                  type="primary" if item["id"] == state("active_id") else "secondary",
                                  use_container_width=True)
                st.button("Clear history", on_click=clear_history, key=key("clear"),
                          use_container_width=True)
            else:
                st.caption("Your completed searches will appear here.")
            st.caption(f"Last {MAX_HISTORY} searches in this session only.")
            st.divider()
        st.markdown("**Search configuration**")
        st.caption("Document-scoped retrieval")
        st.caption("Relevance gate · claim verification")
        st.caption(f"Top-k {TOP_K} · evaluated backend")
    return page


def reliability_panel(response):
    assessment = response.get("reliability") or {}
    citation = response.get("citation_validation") or {}
    status = assessment.get("status") or "VERIFICATION_INCONCLUSIVE"
    label = pretty(status)
    message = assessment.get("message", "No automated evidence assessment was available.")
    headline = f"**{label}** — {message}"
    if status == "EVIDENCE_SUPPORTED":
        st.success(headline)
    elif status == "INSUFFICIENT_INFORMATION":
        st.info(headline)
    else:
        st.warning(headline)

    # The headline already conveys its primary warning. Preserve other warnings.
    represented = {
        "POTENTIAL_EVIDENCE_CONFLICT": {"Potentially contradictory evidence detected."},
        "INCOMPLETE_GENERATION": {"The generated answer may be incomplete."},
        "CITATION_ISSUES": {"Missing or invalid citation references detected.", "Claim-level citation issues detected."},
        "VERIFICATION_UNAVAILABLE": {"Automatic semantic verification could not be completed."},
    }.get(status, set())
    for warning in dict.fromkeys(assessment.get("warnings", [])):
        if warning not in represented:
            st.caption(warning)
    if citation.get("abstained"):
        explanation = {
            "relevance_gate": "The relevance gate rejected this query before Gemini generation.",
            "llm": "Gemini examined the retrieved passages and abstained.",
            "empty_context": "No usable evidence was available before generation.",
        }.get(response.get("abstention_stage"), "Answering was skipped because evidence was insufficient.")
        st.caption(explanation)
    st.caption(ADVISORY)


def evidence_sources(response):
    supplied = response.get("evidence_sources") or {}
    citation = response.get("citation_validation") or {}
    resolved = citation.get("resolved_sources") or []
    cited_ids = {x.get("reference_id") for x in resolved}
    sources = {str(k): v for k, v in supplied.items()}
    for src in resolved:
        if src.get("reference_id"):
            sources.setdefault(src["reference_id"], src)
    return sources, cited_ids


def source_sort(ref):
    match = re.fullmatch(r"S(\d+)", ref)
    return (0, int(match.group(1))) if match else (1, ref)


def answer_panel(item, catalog):
    response = item["response"]
    citation = response.get("citation_validation") or {}
    st.markdown(response.get("answer", "No answer available."), unsafe_allow_html=False)
    resolved = citation.get("resolved_sources") or []
    if resolved:
        with st.expander("Open cited papers", expanded=False):
            for src in resolved:
                link = source_url(src, catalog)
                source_label = f"{src.get('reference_id', '?')} · {src.get('source', '?')} · PDF page {src.get('page', '?')}"
                if link:
                    st.markdown(f"[{source_label}]({link})")
                else:
                    st.text(source_label)
            st.caption("Use Evidence to inspect the exact supplied passages.")
    invalid = citation.get("invalid_ids") or []
    if invalid:
        st.caption("Unresolved references: " + ", ".join(map(str, invalid)))
    st.download_button("Download research report", data=make_report(item, catalog),
                       file_name="scholarai_report.md", mime="text/markdown",
                       key=key("download_" + item["id"]))


def evidence_panel(item, catalog):
    response = item["response"]
    sources, cited_ids = evidence_sources(response)
    citation = response.get("citation_validation") or {}
    st.subheader("Research evidence")
    st.caption("Cited passages are references used in the generated answer. Other passages were supplied to the model but not cited.")
    st.write(f"**{len(cited_ids)} cited passages · {len(sources)} supplied passages**")
    if citation.get("invalid_ids"):
        st.warning("Unresolved citation IDs: " + ", ".join(map(str, citation["invalid_ids"])))
    if not sources:
        st.info("No passages were supplied to the generator. See Performance for the retrieval and abstention diagnostics.")
        return
    options = ["Cited passages", "All supplied passages", "Uncited passages"]
    scope = st.radio("Show", options, horizontal=True, key=key("scope_" + item["id"]),
                     index=0 if cited_ids else 1)
    visible = [ref for ref in sorted(sources, key=source_sort)
               if scope == "All supplied passages" or
               (scope == "Cited passages" and ref in cited_ids) or
               (scope == "Uncited passages" and ref not in cited_ids)]
    if not visible:
        st.info("No passages match this filter.")
        return
    ref = st.selectbox("Inspect reference", visible,
                       format_func=lambda r: f"{r} · {sources[r].get('source', '?')} · page {sources[r].get('page', '?')}",
                       key=key("ref_" + item["id"] + "_" + scope.replace(" ", "_")))
    src = sources[ref]
    with st.container(border=True):
        st.markdown(f"**{ref} · {title_for(src.get('source', 'Unknown'))}**")
        st.caption(f"{src.get('source', '?')} · PDF page {src.get('page', '?')} · {'Cited' if ref in cited_ids else 'Not cited'}")
        link = source_url(src, catalog)
        if link:
            st.link_button("Open paper at PDF page", link)
        st.text(src.get("text", "Passage not available."))
        st.caption(f"Chunk ID: {src.get('chunk_id', 'Not available')}")
    st.caption("A valid reference ID identifies a supplied passage; it does not establish factual or semantic support.")


def claim_panel(item):
    response = item["response"]
    report = response.get("semantic_verification")
    if not report:
        reason = response.get("verification_skip_reason")
        if (response.get("citation_validation") or {}).get("abstained"):
            reason = "abstained"
        st.info("Semantic verification was not performed: " + pretty(reason) + ".")
        failure = response.get("verification_error")
        if failure:
            st.caption(failure.get("message", "Verification failed. Review the evidence manually."))
        return
    claims = report.get("claims") or []
    counts = report.get("status_counts") or {}
    total = report.get("total_claims", len(claims))
    supported = counts.get("SUPPORTED", 0)
    a, b, c = st.columns(3)
    a.metric("Extracted claims", total)
    b.metric("Supported claims", supported)
    c.metric("Estimated claim support", pct(report.get("support_ratio")))
    st.caption("This is the verifier's estimate over extracted claims, not answer accuracy. An unverified claim is not necessarily false.")
    if not claims:
        st.info("No claims were extracted.")
        return
    st.write(" · ".join(f"{pretty(status)}: {count}" for status, count in counts.items() if count))
    statuses = sorted({x.get("verification_status", "UNKNOWN") for x in claims})
    selected = st.selectbox("Filter claims", ["All", *statuses],
                            format_func=pretty, key=key("claim_filter_" + item["id"]))
    for claim in claims:
        status = claim.get("verification_status", "UNKNOWN")
        if selected != "All" and status != selected:
            continue
        with st.expander(f"{claim.get('claim_id', '?')} · {pretty(status)}"):
            st.write(claim.get("text", ""))
            refs = claim.get("citation_ids", [])
            st.caption("Citation IDs: " + (", ".join(refs) or "None"))
            if claim.get("invalid_citation_ids"):
                st.warning("Invalid citation IDs: " + ", ".join(claim["invalid_citation_ids"]))
            rows = []
            for pair in claim.get("verification_results", []):
                scores = pair.get("scores") or {}
                rows.append({
                    "References": ", ".join(pair.get("reference_ids", [])),
                    "Assessment": pretty(pair.get("verification_status")),
                    "Entailment": pct(scores.get("entailment")),
                    "Neutral": pct(scores.get("neutral")),
                    "Contradiction": pct(scores.get("contradiction")),
                })
            if rows:
                st.dataframe(rows, hide_index=True, use_container_width=True)
                st.caption("NLI scores are model outputs, not calibrated probabilities of factual correctness.")


def performance_panel(item):
    response = item["response"]
    timings = response.get("timings") or {}
    retrieval = response.get("retrieval") or {}
    usage = response.get("token_usage") or {}
    tokens = usage.get("total_tokens")
    llm = response.get("llm_called")
    if llm is False and tokens is None:
        tokens = 0
    a, b, c = st.columns(3)
    a.metric("Pipeline latency", f"{timings['total_ms'] / 1000:.2f} s" if "total_ms" in timings else "N/A")
    b.metric("Retrieval latency", ms(timings.get("retrieval_ms")))
    c.metric("Total tokens", f"{tokens:,}" if tokens is not None else "N/A")
    st.caption(f"Observed search time: {item['wall_seconds']:.2f} s (includes model initialization or queueing, if any). Pipeline latency starts inside the backend.")
    st.write(f"**Retrieval strategy:** {pretty(retrieval.get('strategy') or response.get('strategy'))}")
    st.write(f"**Generation model:** {response.get('model', 'Not available')}")
    st.write(f"**Gemini called:** {'Yes' if llm else 'No' if llm is False else 'Unknown'}")
    if response.get("abstention_stage"):
        st.write(f"**Abstention stage:** {pretty(response['abstention_stage'])}")
    rows = [{"Stage": pretty(name.removesuffix("_ms")), "Milliseconds": round(value, 2)}
            for name, value in timings.items()
            if name != "total_ms" and isinstance(value, (int, float))]
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    with st.expander("Retrieval and API diagnostics"):
        gate = response.get("relevance_gate") or {}
        balancing = retrieval.get("rank_balancing")
        st.json({
            "relevance_gate": gate,
            "rank_balancing": balancing,
            "retrieved_chunks": len(retrieval.get("results", [])),
            "candidate_count": retrieval.get("candidate_count"),
            "api_attempts": response.get("api_attempts"),
            "retry_count": response.get("retry_count"),
            "token_usage": usage,
            "finish_reason": response.get("finish_reason"),
            "citation_status": (response.get("citation_validation") or {}).get("status"),
            "verification_performed": response.get("verification_performed"),
        })


def make_report(item, catalog):
    response = item["response"]
    assessment = response.get("reliability") or {}
    citation = response.get("citation_validation") or {}
    report = response.get("semantic_verification") or {}
    lines = [
        "# ScholarAI research report", "", f"Generated: {item['created_at']}", "",
        "## Question", "", item["query"], "",
        "## Evidence assessment", "", pretty(assessment.get("status")), "",
        assessment.get("message", ""), ADVISORY, "",
    ]
    lines.extend(f"- {warning}" for warning in assessment.get("warnings", []))
    lines += ["", "## Answer", "", response.get("answer", ""), "", "## Cited passages", ""]
    for src in citation.get("resolved_sources", []):
        lines += [
            f"### {src.get('reference_id')} — {src.get('source')} (PDF page {src.get('page')})",
            f"Chunk: {src.get('chunk_id')}", "",
        ]
        link = source_url(src, catalog)
        if link:
            lines.append(f"Paper: {link}")
        lines.extend("> " + line for line in str(src.get("text", "")).splitlines())
        lines.append("")
    if not citation.get("resolved_sources"):
        lines.append("No references cited.")
    lines += ["", "## Claim verification", "",
              f"Estimated support: {pct(report.get('support_ratio'))}", ""]
    for claim in report.get("claims", []):
        lines.append(f"- {claim.get('claim_id')} ({pretty(claim.get('verification_status'))}): {claim.get('text', '')}")
    if not report:
        lines.append("Not performed.")
    lines += ["", "## Diagnostics", "",
              f"- Model: {response.get('model', 'Unknown')}",
              f"- LLM called: {response.get('llm_called', 'Unknown')}",
              f"- Abstention stage: {response.get('abstention_stage') or 'None'}",
              f"- Citation status: {citation.get('status', 'Unknown')}",
              f"- Observed search time: {item['wall_seconds']:.2f} seconds"]
    return "\n".join(lines)


def research_page():
    st.title("Research workspace")
    st.write("Ask a complete question about the indexed papers and inspect the evidence behind the answer.")
    summary = manifest().get("summary", {})
    if summary.get("successful_papers") is not None:
        st.caption(f"{summary['successful_papers']} indexed papers · {summary.get('total_pages', '?')} PDF pages")
    presets = [
        ("Explain RAG", "What is retrieval-augmented generation?"),
        ("LoRA", "How does LoRA reduce the number of trainable parameters?"),
        ("Compare papers", "Compare RAG and REALM in how they maintain the document index during training."),
        ("Abstention test", "What is a cat?"),
    ]
    for col, (label, query) in zip(st.columns(4), presets):
        col.button(label, key=key("preset_" + label), on_click=choose_question,
                   args=(query,), use_container_width=True)
    if key("question_widget") not in st.session_state:
        put("question_widget", state("saved_draft", ""))
    with st.form(key("query_form")):
        question = st.text_area("Research question", key=key("question_widget"),
                                placeholder="Ask about an architecture, method, finding or comparison…",
                                height=105, max_chars=3000)
        submitted = st.form_submit_button("Search papers", type="primary", use_container_width=True)
    if submitted:
        if submit_question(question):
            # A fresh run updates the sidebar immediately. No generation on rerun.
            st.rerun()

    if state("error"):
        st.error(state("error"))
    item = active_result()
    if not item:
        if not state("error"):
            st.info("Choose an example or enter a question. A search only runs when you click Search papers.")
        return

    response = item["response"]
    citation = response.get("citation_validation") or {}
    st.divider()
    st.caption("Last selected search result")
    st.subheader(item["query"])
    reliability_panel(response)
    resolved = citation.get("resolved_sources") or []
    a, b, c = st.columns(3)
    a.metric("Cited papers", len({src.get("source") for src in resolved}))
    b.metric("Pipeline time", f"{response['timings']['total_ms'] / 1000:.2f} s"
             if "total_ms" in (response.get("timings") or {}) else "N/A")
    c.metric("Gemini called", "Yes" if response.get("llm_called") else "No" if response.get("llm_called") is False else "Unknown")
    catalog = paper_catalog()
    answer, evidence, claims, performance = st.tabs(["Answer", "Evidence", "Claim verification", "Performance"])
    with answer:
        answer_panel(item, catalog)
    with evidence:
        evidence_panel(item, catalog)
    with claims:
        claim_panel(item)
    with performance:
        performance_panel(item)


def library_page():
    st.title("Paper library")
    catalog = paper_catalog()
    if not catalog:
        st.warning("Restore data/corpus_manifest.json to display the indexed library.")
        return
    summary = manifest().get("summary", {})
    chunks = read_data("processed/validated_chunks.json")
    counts = Counter(c.get("source") for c in chunks) if isinstance(chunks, list) else {}
    a, b, c = st.columns(3)
    a.metric("Indexed papers", len(catalog))
    b.metric("PDF pages", summary.get("total_pages", "N/A"))
    c.metric("Validated chunks", len(chunks) if isinstance(chunks, list) else "N/A")
    left, right = st.columns([2, 1])
    search = left.text_input("Search papers", placeholder="Title, filename, arXiv ID…").strip().casefold()
    topics = sorted({TITLES.get(f, (f, "Other"))[1] for f in catalog})
    topic = right.selectbox("Topic", ["All topics", *topics])
    filtered = []
    for name, paper in catalog.items():
        title, category = TITLES.get(name, (name, "Other"))
        if topic != "All topics" and topic != category:
            continue
        if search not in f"{name} {title} {category} {paper.get('arxiv_id', '')}".casefold():
            continue
        filtered.append((name, paper, title, category))
    st.caption(f"{len(filtered)} of {len(catalog)} papers")
    for name, paper, title, category in sorted(filtered, key=lambda x: x[2].casefold()):
        with st.container(border=True):
            content, actions = st.columns([5, 1.3])
            content.markdown(f"**{title}**")
            content.caption(f"{category} · {name} · {paper.get('pages', '?')} PDF pages"
                            + (f" · {counts[name]} chunks" if name in counts else ""))
            url = arxiv_url(paper)
            if url:
                with actions:
                    st.link_button("Open paper", url, use_container_width=True)
    if not filtered:
        st.info("No paper matches the current filters.")


def evaluation_page():
    st.title("Evaluation dashboard")
    st.write("Measured results from the saved final holdout. Viewing this page does not call Gemini.")
    baseline = read_data("evaluation/final_holdout_baseline_results.json")
    enhanced = read_data("evaluation/final_holdout_enhanced_results.json")
    public_mode = not (isinstance(baseline, dict) and isinstance(enhanced, dict))
    if public_mode:
        baseline = read_data("evaluation_public/final_holdout_baseline_results.json")
        enhanced = read_data("evaluation_public/final_holdout_enhanced_results.json")
    if not isinstance(baseline, dict) or not isinstance(enhanced, dict):
        st.warning("No matched local or public holdout results were found.")
        return
    if public_mode:
        st.caption("Public metrics-only snapshot. Generated answers and raw passages are not included.")
    summary = enhanced.get("summary", {})
    config = enhanced.get("config", {})
    current_matches = (
        config.get("dataset_sha256") == data_hash("evaluation/final_holdout.json")
        and config.get("corpus_sha256") == data_hash("processed/validated_chunks.json")
        and config.get("dataset_sha256") is not None
        and config.get("corpus_sha256") is not None
        and config.get("top_k") == TOP_K
    )
    if not current_matches:
        st.warning("The saved evaluation could not be matched to the current dataset, corpus and top-k. Results below describe the archived experiment, not necessarily the current runtime.")
    records = enhanced.get("records", [])
    neg = [r for r in records if r.get("answerable") is False]
    pos = [r for r in records if r.get("answerable") is True]
    a, b, c = st.columns(3)
    a.metric("Completed holdout", len(records))
    b.metric("Unanswerable abstention", pct(summary.get("negative_abstention_rate")))
    c.metric("Answerable non-abstention", pct(summary.get("answerable_non_abstention_rate")))
    no_answer = sum(bool(r.get("abstained")) for r in neg)
    answered = sum(not bool(r.get("abstained")) for r in pos)
    st.caption(f"Abstained on {no_answer}/{len(neg)} unanswerable questions; answered {answered}/{len(pos)} answerable questions.")
    early = sum(r.get("abstention_stage") == "relevance_gate" for r in neg)
    late = sum(r.get("abstention_stage") == "llm" for r in neg)
    st.write(f"**Early rejection:** {early} · **Generation-time abstention:** {late}")
    st.caption("Early rejection avoids generation. Generation-time abstention still uses the LLM.")

    st.divider()
    st.subheader("Matched multi-document comparison")
    bcfg = baseline.get("config", {})
    same_config = all(bcfg.get(k) is not None and bcfg.get(k) == config.get(k)
                      for k in ("dataset_sha256", "corpus_sha256", "top_k"))
    same_config = same_config and baseline.get("model") is not None and baseline.get("model") == enhanced.get("model")
    b_ids = {r.get("id") for r in baseline.get("records", []) if r.get("category") == "multi_document"}
    e_ids = {r.get("id") for r in records if r.get("category") == "multi_document"}
    if same_config and b_ids and b_ids == e_ids:
        bsum = baseline.get("summary_by_category", {}).get("multi_document", {})
        esum = enhanced.get("summary_by_category", {}).get("multi_document", {})
        rows = []
        for label, name, formatter in [
            ("Answerable non-abstention", "answerable_non_abstention_rate", pct),
            ("Context evidence recall", "context_evidence_recall", pct),
            ("Complete document coverage", "complete_document_coverage", pct),
            ("Valid citation reference rate", "valid_citation_rate_non_abstained", pct),
            ("Estimated claim support", "claim_support_ratio", pct),
            ("Mean retrieval latency", "average_retrieval_ms", ms),
            ("Mean end-to-end latency", "average_end_to_end_ms", ms),
        ]:
            rows.append({"Metric": label, "Baseline": formatter(bsum.get(name)),
                         "Enhanced": formatter(esum.get(name))})
        st.caption(f"Same {len(b_ids)} questions, corpus, generation model and top-k. Baseline disables document-scoped retrieval.")
        comparison = []
        for label, metric in [("Answer rate", "answerable_non_abstention_rate"),
                              ("Evidence recall", "context_evidence_recall"),
                              ("Document coverage", "complete_document_coverage"),
                              ("Claim support", "claim_support_ratio")]:
            bval, eval_ = bsum.get(metric), esum.get(metric)
            if bval is not None and eval_ is not None:
                comparison.append({"Metric": label, "Baseline": bval * 100,
                                   "Enhanced": eval_ * 100})
        if comparison:
            st.caption("Matched comparison · percentages")
            left, right = st.columns(2)
            for column, method in [(left, "Baseline"), (right, "Enhanced")]:
                with column:
                    st.markdown(f"**{method}**")
                    for row in comparison:
                        value = row[method]
                        st.progress(max(0.0, min(1.0, value / 100)),
                                    text=f"{row['Metric']} · {value:.1f}%")
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Evidence recall measures annotated passage coverage. Citation ID validity and semantic claim support are not factual accuracy; the automated support metric does not establish that an answer is incorrect.")
    else:
        st.warning("The baseline and enhanced runs could not be confirmed as matched. Comparison omitted.")

    st.divider()
    st.subheader("Holdout records")
    categories = sorted({r.get("category", "Other") for r in records})
    category = st.selectbox("Question category", ["All categories", *categories],
                            format_func=pretty, key=key("eval_category"))
    visible = [r for r in records if category == "All categories" or r.get("category") == category]
    if visible:
        st.dataframe([{
            "ID": r.get("id"),
            "Question": r.get("question"),
            "Category": pretty(r.get("category")),
            "Answerable": r.get("answerable"),
            "Abstained": r.get("abstained"),
            "Stage": pretty(r.get("abstention_stage")),
            "Context evidence recall": pct(r.get("context_evidence_recall")),
            "Estimated claim support": pct(r.get("support_ratio")),
        } for r in visible], hide_index=True, use_container_width=True)
        selected = st.selectbox("Inspect a saved result", list(range(len(visible))),
                                format_func=lambda i: f"{visible[i].get('id')} · {visible[i].get('question')}",
                                key=key("eval_record_" + category))
        result = visible[selected]
        with st.expander("Saved result details", expanded=False):
            if public_mode:
                st.write("Generated answer and source passages are retained in the local evaluation, not the public export.")
            else:
                st.write(result.get("generated_answer", "Answer unavailable."))
            assessment = result.get("reliability") or {}
            st.caption(pretty(assessment.get("status")) + (" — " + assessment["message"] if assessment.get("message") else ""))
    else:
        st.info("No completed records match this category.")
    st.download_button("Download public metrics JSON" if public_mode else "Download local evaluation JSON (includes excerpts)", json.dumps(enhanced, indent=2, ensure_ascii=False),
                       file_name="final_holdout_enhanced_results.json", mime="application/json",
                       key=key("eval_download"))


def main():
    st.set_page_config(page_title="ScholarAI", page_icon="📚", layout="wide")
    init_state()
    apply_css()
    page = sidebar()
    if page == "Research":
        research_page()
    elif page == "Paper library":
        library_page()
    else:
        evaluation_page()


if __name__ == "__main__":
    main()
