"""Validate ScholarAI provisional candidates without retrieval or model calls.

Run at project root:
  python src/validate_fresh_holdout_candidates.py
  python src/validate_fresh_holdout_candidates.py --selection selected_ids.json

Selection file, if supplied, must be a JSON list of exactly 40 candidate IDs.
This utility checks structure, anchor identity, keyword-screen reproducibility,
exact/lexical overlap and selection targets. It cannot certify semantic
novelty, reference-answer correctness, absence of evidence or human review.
Python 3.10+, standard library only. Does not modify candidate or corpus files.
"""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import sys

HISTORY = (
    "questions.json", "abstention_questions.json", "independent_questions.json",
    "annotated_questions.json", "final_holdout.json",
)
TARGET = {"single_document": 16, "multi_document": 12,
          "hard_negative": 8, "out_of_domain": 4}
POOL_TARGET = {"single_document": 20, "multi_document": 15,
               "hard_negative": 10, "out_of_domain": 5}
ABSTENTION = "The provided research papers do not contain sufficient information to answer this question."


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def compact(text):
    return " ".join(text.split())


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(a, b):
    a, b = normalized(a), normalized(b)
    aa, bb = set(a.split()), set(b.split())
    return max(SequenceMatcher(None, a, b).ratio(),
               len(aa & bb) / max(1, len(aa | bb)))


def require_list(value, description):
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a JSON list")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--history-dir", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--lexical-threshold", type=float, default=0.60,
                        help="Review flag only; not a semantic duplicate threshold.")
    args = parser.parse_args()
    root = args.root.resolve()
    eval_dir = root / "data/evaluation"
    qpath = args.questions or eval_dir / "fresh_holdout_candidates.json"
    cpath = args.chunks or root / "data/processed/validated_chunks.json"
    mpath = args.manifest or root / "data/corpus_manifest.json"
    history_dir = args.history_dir or eval_dir
    report_path = args.report or eval_dir / "fresh_holdout_candidate_validation_report.json"
    if not 0 <= args.lexical_threshold <= 1:
        parser.error("--lexical-threshold must be between 0 and 1")
    try:
        candidates = require_list(read(qpath), "Candidates")
        chunks = require_list(read(cpath), "Corpus chunks")
        manifest = read(mpath)
        files = [history_dir / name for name in HISTORY]
        optional = history_dir / "reviewed_questions.json"
        if optional.exists():
            files.append(optional)
        history = {}
        for path in files:
            for item in require_list(read(path), str(path)):
                key = (item["id"], item["question"])
                history.setdefault(key, []).append(path.name)
        fingerprints = {p.name: sha_file(p) for p in [qpath, cpath, mpath, *files]}
        source_names = {p["filename"] for p in manifest["papers"]}
        by_chunk = {c["chunk_id"]: c for c in chunks}
        compact_chunks = {c["chunk_id"]: compact(c["text"]) for c in chunks}
        historical_norm = {}
        for key, datasets in history.items():
            historical_norm.setdefault(normalized(key[1]), []).append(key[0])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    errors, warnings, exact_pairs, lexical_pairs, internal_pairs = [], [], [], [], []
    candidate_map, seen_questions = {}, {}
    counts = Counter()
    coverage = Counter()
    total_anchors = 0
    negatives_checked = 0
    if len(by_chunk) != len(chunks):
        errors.append("Duplicate corpus chunk IDs")
    if source_names != {x["source"] for x in chunks}:
        errors.append("Corpus chunk sources differ from corpus manifest")
    for row in candidates:
        if not isinstance(row, dict):
            errors.append("Non-object candidate record")
            continue
        cid = row.get("id")
        if not isinstance(cid, str) or not re.fullmatch(r"C\d{3}", cid):
            errors.append(f"Invalid candidate ID: {cid!r}")
            continue

        def err(msg):
            errors.append(f"{cid}: {msg}")

        if cid in candidate_map:
            err("Duplicate candidate ID")
        candidate_map[cid] = row
        question = row.get("question")
        if not isinstance(question, str) or not normalized(question):
            err("Missing question")
            continue
        qnorm = normalized(question)
        if qnorm in seen_questions:
            err(f"Internal exact duplicate of {seen_questions[qnorm]}")
        seen_questions[qnorm] = cid
        if qnorm in historical_norm:
            exact_pairs.append({"candidate_id": cid, "historical_ids": historical_norm[qnorm]})
            err("Exact normalized historical question match")
        ranked = sorted(history, key=lambda h: score(question, h[1]), reverse=True)
        for key in ranked:
            similarity = score(question, key[1])
            if similarity >= args.lexical_threshold:
                lexical_pairs.append({"candidate_id": cid, "history_id": key[0],
                    "history_datasets": history[key], "similarity": round(similarity, 4),
                    "historical_question": key[1]})

        cat = row.get("category")
        if cat not in TARGET:
            err(f"Unknown category: {cat}")
            continue
        counts[cat] += 1
        answerable = cat in ("single_document", "multi_document")
        if row.get("answerable") is not answerable:
            err("Answerability/category mismatch")
        required_status = "ai_annotated_pending_review" if answerable else "negative_screened_pending_review"
        if row.get("label_status") != required_status:
            err("Candidate must remain provisional, pending review")
        if row.get("development_overlap") is not False:
            err("Confirmed or invalid development overlap flag")
        if row.get("candidate_selection") not in ("suggested_primary", "reserve"):
            err("Missing/invalid provisional selection designation")
        if not isinstance(row.get("annotation_notes"), str) or not row["annotation_notes"].strip():
            err("Missing annotation notes")
        if not isinstance(row.get("reference_answer"), str) or not row["reference_answer"].strip():
            err("Missing reference answer")
        sources, evidence, anchors = (row.get(k) for k in
            ("expected_sources", "expected_evidence", "evidence_anchors"))
        if not all(isinstance(v, list) for v in (sources, evidence, anchors)):
            err("Sources, evidence and anchors must be lists")
            continue
        if not all(isinstance(x, str) for x in sources + evidence):
            err("Source/evidence IDs must be strings")
            continue
        if len(set(sources)) != len(sources) or len(set(evidence)) != len(evidence):
            err("Duplicate source or evidence references")
        if not set(sources) <= source_names:
            err("Unknown expected source")
        if answerable:
            if not evidence or not anchors:
                err("Answerable question lacks positive evidence/anchors")
            if cat == "single_document" and len(sources) != 1:
                err("Single-document question must have exactly one source")
            if cat == "multi_document" and len(sources) < 2:
                err("Multi-document question must have at least two sources")
            actual_sources = set()
            anchor_ids = []
            for anchor in anchors:
                if not isinstance(anchor, dict):
                    err("Non-object evidence anchor")
                    continue
                aid = anchor.get("chunk_id")
                anchor_ids.append(aid)
                if not isinstance(aid, str) or aid not in by_chunk:
                    err(f"Unknown anchor chunk {aid}")
                    continue
                c = by_chunk[aid]
                actual_sources.add(c["source"])
                if anchor.get("source") != c["source"] or anchor.get("page") != c["page"]:
                    err(f"Source/page mismatch: {aid}")
                if anchor.get("chunk_text_sha256") != sha_text(c["text"]):
                    err(f"Chunk text fingerprint mismatch: {aid}")
                quote = anchor.get("anchor_text")
                if not isinstance(quote, str) or not quote.strip() or compact(quote) not in compact_chunks[aid]:
                    err(f"Anchor excerpt not present: {aid}")
                total_anchors += 1
            if anchor_ids != evidence:
                err("Anchor IDs must match expected_evidence in order")
            if actual_sources != set(sources):
                err("Evidence does not cover exactly the expected sources")
            coverage.update(sources)
        else:
            if sources or evidence or anchors:
                err("Unanswerable candidate must have no positive references")
            if row.get("reference_answer") != ABSTENTION:
                err("Unanswerable candidate must use standard abstention answer")
            screen = row.get("negative_screening")
            if not isinstance(screen, dict) or not isinstance(screen.get("probes"), list) or not screen["probes"]:
                err("Missing negative screening record")
                continue
            target = screen.get("target_source")
            if cat == "hard_negative" and target not in source_names:
                err("Hard negative missing valid target paper")
            for probe in screen["probes"]:
                if not isinstance(probe, dict) or not isinstance(probe.get("term"), str) or not probe["term"].strip():
                    err("Invalid negative-screen probe")
                    continue
                pattern = re.compile(r"(?<!\w)" + re.escape(probe["term"]) + r"(?!\w)", re.I)
                matches = [i for i, text in compact_chunks.items() if pattern.search(text)]
                if matches != probe.get("matching_chunk_ids"):
                    err(f"Screening results changed for {probe['term']!r}")
            negatives_checked += 1

    ids = list(candidate_map)
    for i, a in enumerate(ids):
        qa = candidate_map[a].get("question")
        if not isinstance(qa, str):
            continue
        for b in ids[i + 1:]:
            qb = candidate_map[b].get("question")
            if isinstance(qb, str):
                similarity = score(qa, qb)
                if similarity >= args.lexical_threshold:
                    internal_pairs.append({"id_a": a, "id_b": b, "similarity": round(similarity, 4)})
    if counts != Counter(POOL_TARGET):
        errors.append(f"Candidate pool category distribution must equal {POOL_TARGET}")
    try:
        selected_ids = (require_list(read(args.selection), "Selection") if args.selection else
            [r["id"] for r in candidates if isinstance(r, dict) and r.get("candidate_selection") == "suggested_primary"])
        if not all(isinstance(i, str) for i in selected_ids):
            raise ValueError("Selection IDs must be strings")
        if len(selected_ids) != len(set(selected_ids)) or not set(selected_ids) <= set(candidate_map):
            raise ValueError("Selection contains duplicates or unknown IDs")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"Invalid selection: {exc}")
        selected_ids = []
    selected = [candidate_map[i] for i in selected_ids]
    selected_counts = Counter(r.get("category") for r in selected)
    selected_sources = {s for r in selected for s in r.get("expected_sources", []) if isinstance(s, str)}
    triples = [r["id"] for r in selected if r.get("category") == "multi_document" and
               len(set(r.get("expected_sources", []))) >= 3]
    if selected_counts != Counter(TARGET):
        errors.append(f"Selection must meet category targets {TARGET}")
    if selected_sources != source_names:
        errors.append(f"Selection missing or has unknown papers: {sorted(source_names ^ selected_sources)}")
    if len(triples) < 2:
        errors.append("Selection must include at least two multi-document questions with three or more papers")
    if not optional.exists():
        warnings.append("reviewed_questions.json absent; historical IDs screened using annotated/independent lineage. Re-run on current local project.")
    if lexical_pairs or internal_pairs:
        warnings.append("Lexical similarity flags require review; they are not semantic-duplicate findings.")
    report = {
        "validation_passed": not errors, "status": "provisional_not_frozen",
        "candidate_count": len(candidates), "category_distribution": dict(counts),
        "corpus_chunks": len(chunks), "corpus_papers": len(source_names),
        "historical_files": [p.name for p in files], "unique_historical_id_question_pairs": len(history),
        "historical_normalized_exact_matches": exact_pairs, "lexical_threshold": args.lexical_threshold,
        "historical_lexical_flags": lexical_pairs, "internal_lexical_flags": internal_pairs,
        "positive_evidence_anchors_checked": total_anchors, "negative_records_checked": negatives_checked,
        "candidate_source_coverage": dict(sorted(coverage.items())),
        "selection_kind": "user_supplied" if args.selection else "suggested_not_accepted",
        "selected_ids": selected_ids, "selected_category_distribution": dict(selected_counts),
        "selected_source_coverage": sorted(selected_sources), "selected_three_or_more_document_ids": triples,
        "sha256": fingerprints, "errors": errors, "warnings": warnings,
        "limitations": [
            "No ScholarAI retrieval, answer generation, network calls or embedding-model calls.",
            "Exact and lexical overlap checks are not a semantic contamination audit.",
            "Anchor matching proves provenance against the extracted text, not factual correctness or sufficiency.",
            "Term search cannot prove absence; verify negatives and extraction quality against original PDFs.",
            "All annotations AI-assisted and pending review; suggested selection does not constitute independent validation or a blind holdout."
        ]
    }
    if report_path.resolve() in {p.resolve() for p in [qpath, cpath, mpath, *files]} or (
        args.selection and report_path.resolve() == args.selection.resolve()):
        print("Refusing to overwrite an input file", file=sys.stderr)
        return 2
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=" * 72)
    print("SCHOLARAI 2.0 - PROVISIONAL FRESH HOLDOUT CANDIDATE VALIDATION")
    print("=" * 72)
    print(f"Candidates: {len(candidates)} | Anchors checked: {total_anchors} | Negatives checked: {negatives_checked}")
    print(f"Corpus: {len(chunks)} chunks, {len(source_names)} papers")
    print(f"Historical records (unique ID/text): {len(history)} | Exact matches: {len(exact_pairs)}")
    print(f"Lexical flags: {len(lexical_pairs)} historical, {len(internal_pairs)} internal")
    print(f"Pool: {dict(counts)}")
    print(f"Suggested/selected: {len(selected_ids)} | {dict(selected_counts)}")
    print(f"Selection paper coverage: {len(selected_sources)}/{len(source_names)}")
    print(f"Three-plus-paper candidates in selection: {triples}")
    print(f"Structural validation passed: {not errors}")
    for msg in errors:
        print("ERROR:", msg)
    for msg in warnings:
        print("WARNING:", msg)
    print(f"Report: {report_path}")
    print("Provisional only. No semantic validation, retrieval or answer generation performed.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
