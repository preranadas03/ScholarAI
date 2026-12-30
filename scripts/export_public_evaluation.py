"""Export the final holdout metrics without generated answers or raw passages.

Run from the repository root:
    python scripts/export_public_evaluation.py

Original evaluation files are never modified. No API requests are made.
"""

from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = ROOT / "data" / "evaluation"
PUBLIC = ROOT / "data" / "evaluation_public"
NAMES = {
    "baseline": "final_holdout_baseline_results.json",
    "enhanced": "final_holdout_enhanced_results.json",
}
SUMMARY_FIELDS = (
    "completed_questions", "answerable_questions", "unanswerable_questions",
    "answerable_non_abstention_rate", "negative_abstention_rate",
    "retrieval_evidence_recall", "context_evidence_recall", "document_recall",
    "complete_document_coverage", "valid_citation_rate_non_abstained",
    "claim_support_ratio", "verified_answers", "llm_called_questions",
    "api_attempts_completed_responses", "average_retrieval_ms",
    "average_end_to_end_ms", "recorded_total_tokens",
)
COUNT_STATUSES = ("SUPPORTED", "UNVERIFIED", "CONFLICTING", "MIXED_EVIDENCE", "UNCITED", "INVALID_CITATIONS")
RECORD_LABELS = ("id", "question", "category", "strategy", "abstention_stage", "citation_status", "label_status")
RECORD_NUMBERS = (
    "answerable", "abstained", "gate_accepted", "retrieval_evidence_recall",
    "context_evidence_recall", "document_recall", "complete_document_coverage",
    "verification_performed", "support_ratio", "llm_called", "api_attempts", "manual_correctness_score",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def numeric(value):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    raise ValueError(f"Unexpected metric type: {type(value).__name__}")


def label(value):
    if value is None or isinstance(value, str):
        return value
    raise ValueError("Unexpected label type")


def numeric_fields(obj, fields):
    return {k: numeric(obj[k]) for k in fields if k in obj}


def status_counts(obj):
    return numeric_fields(obj or {}, COUNT_STATUSES)


def public_summary(summary):
    out = numeric_fields(summary, SUMMARY_FIELDS)
    out["claim_status_counts"] = status_counts(summary.get("claim_status_counts"))
    return out


def public_record(record, question_by_id):
    qid = record["id"]
    if qid not in question_by_id or question_by_id[qid]["question"] != record["question"]:
        raise ValueError("Record does not match the local holdout question")
    result = {k: label(record[k]) for k in RECORD_LABELS if k in record}
    result.update(numeric_fields(record, RECORD_NUMBERS))
    result["claim_status_counts"] = status_counts(record.get("claim_status_counts"))
    result["reliability"] = {"status": label((record.get("reliability") or {}).get("status"))}
    result["token_usage"] = numeric_fields(
        record.get("token_usage") or {},
        ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens"),
    )
    result["timings"] = {
        k: numeric(v) for k, v in (record.get("timings") or {}).items()
        if re.fullmatch(r"[a-z_]+_ms", k)
    }
    return result


def export_report(report, question_by_id):
    cfg = report["config"]
    config = {k: label(cfg[k]) for k in ("mode", "dataset_sha256", "corpus_sha256")}
    config["top_k"] = numeric(cfg["top_k"])
    records = [public_record(r, question_by_id) for r in report["records"]]
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate question IDs")
    if report["summary"]["completed_questions"] != len(records):
        raise ValueError("Summary and record count differ")
    return {
        "publication": {
            "format": "scholarai-public-metrics-v1",
            "note": "Metrics-only export; generated answers, cited passages, claim text, "
                    "raw verification pairs and API error details remain local.",
        },
        "config": config,
        "model": label(report["model"]),
        "records": records,
        "summary": public_summary(report["summary"]),
        "summary_by_category": {
            name: public_summary(summary)
            for name, summary in report["summary_by_category"].items()
        },
        "api_error_count": len(report.get("api_errors", [])),
    }



def export_development_benchmark():
    path = PRIVATE / "expanded_retrieval_benchmark.json"
    if not path.exists():
        return
    raw = read_json(path)
    metric_fields = (
        "questions", "answerable_questions", "average_latency_ms",
        "average_returned_chunks", "document_recall", "evidence_recall",
        "document_coverage", "evidence_coverage", "evidence_hit", "evidence_mrr",
    )
    engines = {}
    for name, engine in raw["engines"].items():
        engines[name] = {
            "initialization_seconds": numeric(engine.get("initialization_seconds")),
            "summary": {
                str(k): {
                    category: numeric_fields(summary, metric_fields)
                    for category, summary in groups.items()
                }
                for k, groups in engine["summary"].items()
            },
        }
    result = {
        "publication": {"format": "scholarai-public-retrieval-metrics-v1",
                        "note": "Development retrieval benchmark summary; no generated answers or raw evidence."},
        "corpus_version": label(raw.get("corpus_version")),
        "corpus_chunks": numeric(raw.get("corpus_chunks")),
        "evaluation_questions": numeric(raw.get("evaluation_questions")),
        "label_status": label(raw.get("label_status")),
        "k_values": [numeric(k) for k in raw.get("k_values", [])],
        "gemini_api_requests": numeric(raw.get("gemini_api_requests")),
        "complete": numeric(raw.get("complete")),
        "engines": engines,
    }
    output = PUBLIC / "development_retrieval_summary.json"
    write_json(output, result)
    print(f"Public development benchmark -> {output.relative_to(ROOT)}")


def main():
    questions = read_json(PRIVATE / "final_holdout.json")
    question_by_id = {q["id"]: q for q in questions}
    baseline, enhanced = (read_json(PRIVATE / name) for name in NAMES.values())
    for k in ("dataset_sha256", "corpus_sha256", "top_k"):
        if not baseline["config"][k] == enhanced["config"][k]:
            raise ValueError(f"Incompatible baseline and enhanced configuration: {k}")
    if baseline["model"] != enhanced["model"]:
        raise ValueError("Incompatible generation models")
    baseline_ids = {r["id"] for r in baseline["records"]}
    enhanced_multi_ids = {r["id"] for r in enhanced["records"] if r["category"] == "multi_document"}
    if not baseline_ids or baseline_ids != enhanced_multi_ids:
        raise ValueError("Matched comparison is incomplete")
    exports = {
        "baseline": export_report(baseline, question_by_id),
        "enhanced": export_report(enhanced, question_by_id),
    }
    for mode, report in exports.items():
        path = PUBLIC / NAMES[mode]
        write_json(path, report)
        print(f"Public {mode}: {len(report['records'])} records -> {path.relative_to(ROOT)}")
    export_development_benchmark()
    print("Original evaluations were not modified. No model or API calls were made.")


if __name__ == "__main__":
    main()
