"""Frozen, paired final evaluation of ScholarAI's global and corrective RAG.

Run from project root:
    python -m src.evaluate_fresh_holdout --freeze-only
    python -m src.evaluate_fresh_holdout
    python -m src.evaluate_fresh_holdout --resume

Never tune on these results. Gold labels are used exclusively for scoring.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.adaptive_search import AdaptiveSearch
from src.claim_verifier import ClaimVerifier
from src.context_builder import MAX_CONTEXT_CHARS
from src.corrective_rag import (
    CorrectiveRAG, MAX_CORRECTIONS, MAX_FACETS, MAX_CORRECTION_QUERIES,
    MAX_CANDIDATES_PER_FACET, LOCAL_DEPTH
)
from src.embedding_model import MODEL_NAME as EMBEDDING_MODEL, DEVICE
from src.reranker_model import MODEL_NAME as RERANKER_MODEL
from src.nli_model import (
    MODEL_NAME as NLI_MODEL, DEFAULT_ENTAILMENT_THRESHOLD,
    DEFAULT_CONTRADICTION_THRESHOLD
)
from src.relevance_gate import DEFAULT_THRESHOLD
from src.evaluate_corrective_dev import row_for, summary_for, recall, average

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "evaluation"
DATASET = EVAL / "fresh_holdout_frozen.json"
DATA_FREEZE = EVAL / "fresh_holdout_freeze_manifest.json"
PILOT = EVAL / "v2_corrective_dev_pilot_refined.json"
SYSTEM_FREEZE = EVAL / "v2_system_freeze_manifest.json"
RESULT = EVAL / "v2_fresh_holdout_comparison.json"
CORPUS = ROOT / "data" / "processed" / "validated_chunks.json"

# Independently recorded from the original freeze manifest.
EXPECTED_DATASET = "465cc9e89c1d17789db194b5176dea64184b62a76627c51ede9ca0da7c884d9e"
EXPECTED_CORPUS = "ccb4e5137cde298dc2771103e34103f29e018b291773cf84e1bc8c9904ffd297"
COUNTS = {
    "single_document": 16, "multi_document": 12,
    "hard_negative": 8, "out_of_domain": 4
}
TOP_K = 10
MODES = ("global_baseline", "corrective_v2")

SOURCE_FILES = (
    "adaptive_search.py", "document_scoped_search.py",
    "source_conditioned_search.py", "source_aware.py", "mmr.py",
    "reranked_search.py", "reranker_model.py", "hybrid_search.py",
    "sparse_search.py", "semantic_search.py", "embedding_model.py",
    "vector_index.py", "rag_pipeline.py", "context_builder.py",
    "prompt_builder.py", "llm_client.py", "relevance_gate.py",
    "rank_balancing.py", "citation_validator.py", "claim_verifier.py",
    "claim_extractor.py", "nli_model.py", "answer_reliability.py",
    "corrective_rag.py", "evaluate_corrective_dev.py",
    "evaluate_fresh_holdout.py"
)
ARTIFACT_FILES = (
    "data/processed/validated_chunks.json",
    "data/processed/embedding_manifest.json",
    "data/processed/embeddings.npy",
    "data/processed/research_index.faiss",
    "data/evaluation/fresh_holdout_frozen.json",
    "data/evaluation/fresh_holdout_freeze_manifest.json",
    "data/evaluation/v2_corrective_dev_pilot_refined.json"
)
PACKAGES = (
    "torch", "numpy", "faiss-cpu", "faiss-gpu",
    "sentence-transformers", "transformers", "google-genai",
    "langgraph", "langchain-core", "python-dotenv", "rank-bm25"
)

LIMITATIONS = [
    "Controlled v1-style global baseline, not a reproduction of the original release.",
    "Both modes lock top-10 retrieval and share the same context character budget, relevance gate, LLM and verifier. The baseline uses the standard answer prompt; v2 uses the refined atomic-claim prompt, source-conditioned retrieval and bounded corrective graph.",
    "The 40-question holdout is AI-assisted and developer-constructed, not independently administered; exact and semantic screening does not guarantee independence.",
    "Recall measures overlap with annotated chunk IDs. Alternative supporting passages can be valid.",
    "Answerability decision accuracy is not answer correctness. Manual/AI-assisted correctness and citation entailment review remains pending.",
    "NLI support is advisory and is calculated over extracted claims of successfully verified, non-abstained answers. The sets of answered questions and extracted claims may differ between systems.",
    "Latency excludes initialization, warm-up and inter-run throttling; includes retrieval, controller, generation, verification and successful-call retries.",
    "Token and API attempt totals cover completed runs only; interrupted/failed calls may incur additional usage. Provider model revisions and generation randomness are not fully controlled.",
    "This is a paired descriptive comparison on a small sample, not a statistical claim of superiority."
]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    # Hash binary bytes (including line endings) rather than reserialized JSON.
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dataset_and_corpus():
    freeze = read_json(DATA_FREEZE)
    require(freeze["status"] == "frozen_for_evaluation", "Dataset not frozen.")
    require(freeze["evaluation_policy"]["use_for_final_evaluation"] is True and
            freeze["evaluation_policy"]["use_for_parameter_tuning"] is False,
            "Holdout evaluation policy mismatch.")
    require(sha256(DATASET) == freeze["dataset_sha256"].lower() == EXPECTED_DATASET,
            "Frozen holdout SHA256 mismatch. Stop; do not regenerate it.")
    require(sha256(CORPUS) == freeze["corpus_sha256"].lower() == EXPECTED_CORPUS,
            "Frozen corpus SHA256 mismatch. Stop.")
    questions = read_json(DATASET)
    if isinstance(questions, dict):
        questions = questions["questions"]
    require(isinstance(questions, list) and len(questions) == 40 and
            freeze["question_count"] == 40, "Expected exactly 40 questions.")
    ids = [q["id"] for q in questions]
    require(len(set(ids)) == 40 and set(ids) == set(freeze["selected_ids"]),
            "Question IDs do not match freeze manifest.")
    require(dict(Counter(q["category"] for q in questions)) == COUNTS ==
            freeze["category_distribution"], "Category distribution mismatch.")
    chunks = read_json(CORPUS)
    source_by_id = {c["chunk_id"]: c["source"] for c in chunks}
    corpus_sources = set(source_by_id.values())
    require(len(chunks) == len(source_by_id) == 3200 and len(corpus_sources) == 20,
            "Expected 3200 unique chunks from 20 papers.")
    for q in questions:
        require(type(q["answerable"]) is bool, "Invalid answerability label.")
        positive = q["category"] in ("single_document", "multi_document")
        require(q["answerable"] == positive, "Answerability/category mismatch.")
        require(isinstance(q["question"], str) and bool(q["question"].strip()),
                "Empty question.")
        require(isinstance(q["reference_answer"], str) and bool(q["reference_answer"].strip()),
                "Missing reference answer.")
        gold_ids = q["expected_evidence"]
        gold_sources = q["expected_sources"]
        require(isinstance(gold_ids, list) and isinstance(gold_sources, list),
                "Invalid evidence or source annotation.")
        require(set(gold_ids).issubset(source_by_id) and set(gold_sources).issubset(corpus_sources),
                "Annotation references an unknown corpus chunk or source.")
        if positive:
            require(bool(gold_ids) and bool(gold_sources), "Missing positive evidence.")
            require({source_by_id[c] for c in gold_ids}.issubset(set(gold_sources)),
                    "Evidence references a paper outside expected sources.")
    require(sum(q["answerable"] for q in questions) == freeze["answerable_count"] == 28 and
            sum(not q["answerable"] for q in questions) == freeze["unanswerable_count"] == 12,
            "Answerability counts mismatch.")
    return sorted(questions, key=lambda q: q["id"]), source_by_id


def package_versions():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def verify_refined_pilot():
    pilot = read_json(PILOT)
    manifest = pilot["manifest"]
    require(pilot["complete"] and manifest["dataset_role"] == "development" and
            manifest["revision"] == "refined" and len(pilot["records"]) == 12,
            "The completed refined development pilot is required.")
    require(manifest["top_k"] == TOP_K and manifest["max_corrections"] == MAX_CORRECTIONS,
            "Final settings differ from refined pilot.")
    for rel, expected in manifest["source_hashes"].items():
        require(sha256(ROOT / rel) == expected,
                f"Code changed since refined pilot: {rel}. Stop and investigate.")


def get_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def configuration(questions):
    verify_refined_pilot()
    require(MAX_CORRECTIONS == 1 and MAX_CONTEXT_CHARS == 12000 and
            DEFAULT_THRESHOLD == -2.0, "Unexpected configuration change.")
    ids = [q["id"] for q in questions]
    # Alternate mode order within the same question for a balanced run order.
    schedule = [[qid, mode] for i, qid in enumerate(ids)
                for mode in (MODES if i % 2 == 0 else MODES[::-1])]
    files = ["src/" + f for f in SOURCE_FILES] + list(ARTIFACT_FILES)
    return {
        "protocol_version": 1,
        "dataset_role": "fresh_holdout",
        "dataset_sha256": EXPECTED_DATASET,
        "corpus_sha256": EXPECTED_CORPUS,
        "question_ids": ids,
        "category_counts": COUNTS,
        "schedule": schedule,
        "commit": get_commit(),
        "file_hashes": {rel: sha256(ROOT / rel) for rel in files},
        "package_versions": package_versions(),
        "python": platform.python_version(),
        "device": DEVICE,
        "models": {
            "embedding": EMBEDDING_MODEL,
            "reranker": RERANKER_MODEL,
            "nli": NLI_MODEL,
            "generation": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        },
        "settings": {
            "top_k": TOP_K,
            "context_characters": MAX_CONTEXT_CHARS,
            "relevance_gate": True,
            "relevance_threshold": DEFAULT_THRESHOLD,
            "rank_balancing_extra_chunks": False,
            "semantic_verification": True,
            "nli_entailment_threshold": DEFAULT_ENTAILMENT_THRESHOLD,
            "nli_contradiction_threshold": DEFAULT_CONTRADICTION_THRESHOLD,
            "max_corrections": MAX_CORRECTIONS,
            "max_facets": MAX_FACETS,
            "max_correction_queries": MAX_CORRECTION_QUERIES,
            "max_candidates_per_facet": MAX_CANDIDATES_PER_FACET,
            "local_depth": LOCAL_DEPTH,
            "baseline_atomic_claims": False,
            "corrective_atomic_claims": True,
            "baseline": "AdaptiveSearch.search, global retrieval, standard answer prompt",
            "corrective": "SourceConditionedSearch + refined LangGraph workflow"
        },
        "holdout_tuning_allowed": False
    }


def baseline_answer(graph, query):
    start = time.perf_counter()
    # Explicit parent implementation: no source-conditioned dispatch.
    # Share the same underlying dense/sparse/reranker/NLI models.
    raw = AdaptiveSearch.search(graph.pipeline.search_engine, query, top_k=TOP_K)
    raw = dict(raw)
    raw["selection_locked"] = True
    initial = [c["chunk_id"] for c in raw["results"]]
    answer = graph.pipeline.answer(query, top_k=TOP_K, retrieval_override=raw,
                                   atomic_claims=False)
    answer["graph_diagnostics"] = {
        "trace": ["global_retrieve", "baseline_answer_or_abstain"],
        "corrections": 0,
        "correction_queries": [],
        "assessments": [],
        "initial_chunk_ids": initial,
        "final_chunk_ids": [c["chunk_id"] for c in answer["retrieval"]["results"]],
        "total_api_attempts": answer["api_attempts"],
        "total_token_usage": answer["token_usage"],
        "controller_llm_calls": 0,
        "controller_api_attempts": 0,
        "controller_ms": 0.0,
        "graph_total_ms": (time.perf_counter() - start) * 1000
    }
    return answer


def score(question, response, mode, source_by_id):
    record = row_for(question, response)
    expected_sources = question["expected_sources"] if question["answerable"] else []
    context = response["evidence_sources"]
    final = record["final_chunk_ids"]
    initial = record["initial_chunk_ids"]
    require(len(initial) <= TOP_K and len(final) <= TOP_K and
            len(set(final)) == len(final), "Unexpected retrieval budget or duplicate chunks.")
    require(len(context) <= TOP_K and response["context_characters"] <= MAX_CONTEXT_CHARS,
            "Context budget exceeded.")
    require(set(final).issubset(source_by_id), "Unknown retrieved chunk.")
    record.update({
        "mode": mode,
        "initial_document_recall": recall(expected_sources, [source_by_id[c] for c in initial]),
        "final_document_recall": recall(expected_sources, [source_by_id[c] for c in final]),
        "generation_context_document_recall": recall(expected_sources, [s["source"] for s in context.values()]),
        "retrieved_count": len(final),
        "context_chunk_count": len(context),
        "context_characters": response["context_characters"],
        "retrieval_strategy": response["retrieval"]["strategy"],
        "relevance_gate": response["relevance_gate"],
        "semantic_verification": response["semantic_verification"],
        "finish_reason": response.get("finish_reason"),
        "generation_model": response["model"]
    })
    return record


def summarize(records):
    per_mode = {}
    for mode in MODES:
        rows = [r for r in records if r["mode"] == mode]
        result = summary_for(rows)
        groupings = [(result["overall"], rows)]
        groupings += [(result["by_category"][cat], [r for r in rows if r["category"] == cat])
                      for cat in COUNTS]
        for metrics, entries in groupings:
            for key in ("initial_document_recall", "final_document_recall",
                        "generation_context_document_recall",
                        "retrieved_count", "context_chunk_count", "context_characters"):
                metrics["mean_" + key] = average(r[key] for r in entries)
        per_mode[mode] = result
    # Report paired deltas on completed pairs only (never compare unmatched groups).
    pairs = {}
    for r in records:
        pairs.setdefault(r["id"], {})[r["mode"]] = r
    paired = [p for p in pairs.values() if all(m in p for m in MODES)]
    paired_positive = [p for p in paired if p[MODES[0]]["answerable"]]
    paired_negative = [p for p in paired if not p[MODES[0]]["answerable"]]
    def change(items, key):
        return average(
            p[MODES[1]][key] - p[MODES[0]][key] for p in items
            if p[MODES[1]][key] is not None and p[MODES[0]][key] is not None
        )
    def covered(r):
        return int(not r["abstained"] and not r["assessment_error"])
    def rejected(r):
        return int(r["abstained"] and not r["assessment_error"])
    return {
        "by_mode": per_mode,
        "paired_comparison": {
            "completed_pairs": len(paired),
            "answerable_pairs": len(paired_positive),
            "unanswerable_pairs": len(paired_negative),
            "v2_minus_baseline_evidence_recall": change(paired_positive, "final_evidence_recall"),
            "v2_minus_baseline_document_recall": change(paired_positive, "final_document_recall"),
            "v2_minus_baseline_context_evidence_recall": change(paired_positive, "generation_context_evidence_recall"),
            "v2_minus_baseline_answerable_coverage": average(
                covered(p[MODES[1]]) - covered(p[MODES[0]]) for p in paired_positive),
            "v2_minus_baseline_unanswerable_abstention": average(
                rejected(p[MODES[1]]) - rejected(p[MODES[0]]) for p in paired_negative),
            "v2_minus_baseline_latency_ms": change(paired, "graph_total_ms")
        }
    }


def checkpoint(config, records, interruptions):
    save_json(RESULT, {
        "system_freeze_sha256": sha256(SYSTEM_FREEZE),
        "complete": len(records) == len(config["schedule"]),
        "completed_runs": len(records),
        "expected_runs": len(config["schedule"]),
        "updated_at": now(),
        "interruptions": interruptions,
        "summary": summarize(records),
        "records": records,
        "limitations": LIMITATIONS
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mutually_exclusive = parser.add_mutually_exclusive_group()
    mutually_exclusive.add_argument("--freeze-only", action="store_true")
    mutually_exclusive.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-seconds", type=float, default=15.0)
    args = parser.parse_args()
    if not 0 <= args.pause_seconds <= 3600:
        parser.error("--pause-seconds must be between 0 and 3600.")

    questions, source_by_id = dataset_and_corpus()
    config = configuration(questions)
    if not SYSTEM_FREEZE.exists():
        require(args.freeze_only, "Run --freeze-only first to lock the system.")
        require(not RESULT.exists(), "Results already exist without a freeze. Stop.")
        save_json(SYSTEM_FREEZE, {"frozen_at": now(), "configuration": config})
    else:
        saved_freeze = read_json(SYSTEM_FREEZE)
        require(saved_freeze["configuration"] == config,
                "Frozen configuration, code, data, Git commit or packages changed. Stop.")
    print("Frozen holdout and corpus hash checks passed.")
    print("System freeze:", SYSTEM_FREEZE.relative_to(ROOT))
    print("System freeze SHA256:", sha256(SYSTEM_FREEZE))
    print("40 questions: 28 answerable, 12 unanswerable. 80 paired runs.")
    if args.freeze_only:
        print("Configuration frozen. Gemini API requests: 0.")
        return

    records, interruptions = [], []
    if RESULT.exists():
        require(args.resume, "Results already exist. Use --resume, not a fresh run.")
        previous = read_json(RESULT)
        require(previous["system_freeze_sha256"] == sha256(SYSTEM_FREEZE),
                "Checkpoint freeze hash mismatch.")
        records = previous["records"]
        interruptions = previous.get("interruptions", [])
        observed = [[r["id"], r["mode"]] for r in records]
        require(observed == config["schedule"][:len(observed)], "Checkpoint schedule mismatch.")
        if previous["complete"]:
            require(len(records) == 80, "Inconsistent complete checkpoint.")
            print("Final comparison already complete. No further API requests.")
            print(json.dumps(previous["summary"], indent=2))
            return
    elif args.resume:
        raise FileNotFoundError("No result checkpoint exists.")
    else:
        checkpoint(config, records, interruptions)

    # The warm-up is deliberately unrelated to any holdout question.
    graph = CorrectiveRAG()
    try:
        require(graph.pipeline.llm.model_name == config["models"]["generation"],
                "Loaded Gemini model differs from freeze.")
        require(graph.pipeline.relevance_gate.threshold == DEFAULT_THRESHOLD and
                graph.pipeline.enable_relevance_gate and graph.pipeline.enable_semantic_verification and
                graph.pipeline.enable_source_conditioned, "Loaded pipeline configuration mismatch.")
        print("\nWarming up shared retrieval and NLI models (0 Gemini requests)...")
        AdaptiveSearch.search(graph.pipeline.search_engine, "Research paper retrieval warmup", top_k=TOP_K)
        graph.pipeline.claim_verifier = ClaimVerifier()
        graph.pipeline.claim_verifier.nli.verify_pairs([
            ("The sample text contains a word.", "The sample text contains a word.")
        ])
        print("Maximum logical requests: 160 for the full comparison; retries may add attempts.")
        print(f"Already completed: {len(records)}/80")
        lookup = {q["id"]: q for q in questions}
        for qid, mode in config["schedule"][len(records):]:
            if records and args.pause_seconds:
                print(f"Waiting {args.pause_seconds:g}s before next run...", flush=True)
                time.sleep(args.pause_seconds)
            # Only the natural-language question enters either system.
            question = lookup[qid]
            query = question["question"]
            print(f"Running {qid} | {mode}", flush=True)
            response = (baseline_answer(graph, query) if mode == MODES[0]
                        else graph.answer(query, top_k=TOP_K))
            require(response["model"] == config["models"]["generation"], "Generation model mismatch.")
            record = score(question, response, mode, source_by_id)
            records.append(record)
            checkpoint(config, records, interruptions)
            print(f"Saved {len(records)}/80 | abstained={record['abstained']} | "
                  f"API attempts={record['total_api_attempts']}", flush=True)
    except KeyboardInterrupt:
        interruptions.append({"time": now(), "completed_runs": len(records), "type": "KeyboardInterrupt"})
        checkpoint(config, records, interruptions)
        print("Interrupted. Continue using --resume.")
        return
    except Exception as error:
        # Do not turn API failures into abstentions or count a partial question.
        interruptions.append({"time": now(), "completed_runs": len(records),
                              "type": type(error).__name__})
        checkpoint(config, records, interruptions)
        print("Run interrupted. Completed results remain saved; inspect the error and use --resume.")
        raise
    finally:
        graph.close()

    print("\n--- FINAL FROZEN HOLDOUT COMPARISON ---")
    print(json.dumps(summarize(records), indent=2))
    print(f"Completed {len(records)}/80 runs across 40 questions.")
    print("Report:", RESULT.relative_to(ROOT))
    print("Do not tune on these results. Answer correctness review remains pending.")


if __name__ == "__main__":
    main()
