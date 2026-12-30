import json
import re
import time

import numpy as np
import torch

from pathlib import Path
from statistics import mean

from src.reranked_search import RerankedSearch
from src.hybrid_search import reciprocal_rank_fusion
from src.reranker_model import BATCH_SIZE


BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "data" / "evaluation"

QUESTIONS_FILE = EVAL_DIR / "annotated_questions.json"
BASELINE_FILE = EVAL_DIR / "reranking_depth_experiment.json"
OUTPUT_FILE = EVAL_DIR / "document_scoped_experiment.json"

DEPTH_PER_SOURCE = 10
TOP_PER_SOURCE = 5


def detect_sources(query, available_sources):

    matches = []

    for source in available_sources:

        stem = Path(source).stem

        stem = re.sub(
            r"(?<=[A-Za-z])(?=\d)", " ", stem
        )

        parts = re.split(r"[-_\s]+", stem)

        pattern = (
            r"(?<!\w)"
            + r"[-_\s]*".join(
                re.escape(part) for part in parts
            )
            + r"(?!\w)"
        )

        for match in re.finditer(
            pattern, query, re.IGNORECASE
        ):
            matches.append(
                (match.start(), match.end(), source)
            )

    # Prefer longer names to avoid overlapping matches,
    # such as Transformer inside Transformer-XL.
    matches.sort(
        key=lambda item: -(item[1] - item[0])
    )

    accepted = []

    for start, end, source in matches:

        if any(
            start < old_end and end > old_start
            for old_start, old_end, _ in accepted
        ):
            continue

        accepted.append((start, end, source))

    return list(dict.fromkeys(
        source for _, _, source in sorted(accepted)
    ))


def is_comparison(query):

    return bool(re.search(
        r"\b(compar\w*|contrast\w*|differ\w*|"
        r"extend\w*|versus|vs)\b",
        query,
        re.IGNORECASE
    ))


def scoped_search(engine, query, sources):

    corpus_size = len(engine.hybrid.dense.chunks)

    # Obtain complete rankings for source filtering.
    dense = engine.hybrid.dense.search(
        query, top_k=corpus_size
    )["results"]

    sparse = engine.hybrid.sparse.search(
        query, top_k=corpus_size
    )["results"]

    all_candidates = []
    hybrid_selected = []
    reranked_selected = []

    for source in sources:

        dense_local = [
            c for c in dense if c["source"] == source
        ][:DEPTH_PER_SOURCE]

        sparse_local = [
            c for c in sparse if c["source"] == source
        ][:DEPTH_PER_SOURCE]

        candidates = reciprocal_rank_fusion(
            dense_local,
            sparse_local
        )

        all_candidates.extend(candidates)

        hybrid_selected.extend(
            candidates[:TOP_PER_SOURCE]
        )

        if not candidates:
            continue

        pairs, _, _ = engine.prepare_pairs(
            query, candidates
        )

        scores = engine.reranker.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            activation_fn=torch.nn.Identity()
        )

        scores = np.asarray(scores).reshape(-1)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: (
                -float(item[1]),
                item[0]["rank"]
            )
        )

        reranked_selected.extend(
            candidate
            for candidate, _ in ranked[:TOP_PER_SOURCE]
        )

    return {
        "candidates": all_candidates,
        "hybrid_results": hybrid_selected,
        "reranked_results": reranked_selected
    }


def main():

    questions = json.loads(
        QUESTIONS_FILE.read_text(encoding="utf-8-sig")
    )

    questions = [
        q for q in questions
        if not q["development_overlap"]
    ]

    baseline_report = json.loads(
        BASELINE_FILE.read_text(encoding="utf-8-sig")
    )

    baseline = {
        r["id"]: r
        for r in baseline_report["experiments"]["20"]["records"]
    }

    engine = RerankedSearch()

    available_sources = sorted({
        c["source"]
        for c in engine.hybrid.dense.chunks
    })

    records = []

    print("\n--- DOCUMENT-SCOPED RETRIEVAL ---")

    for question in questions:

        query = question["question"]

        # Routing uses only the query and corpus filenames.
        sources = detect_sources(
            query, available_sources
        )

        if len(sources) != 2 or not is_comparison(query):
            continue

        start = time.perf_counter()

        response = scoped_search(
            engine, query, sources
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        expected = set(question["expected_evidence"])

        def recall(passages):

            if not expected:
                return None

            ids = {
                c["chunk_id"] for c in passages
            }

            return len(expected & ids) / len(expected)

        record = {
            "id": question["id"],
            "question": query,
            "category": question["category"],
            "answerable": question["answerable"],
            "detected_sources": sources,

            "candidate_count": len(
                response["candidates"]
            ),

            "baseline_recall": baseline[
                question["id"]
            ]["adaptive_recall"],

            "scoped_pool_recall": recall(
                response["candidates"]
            ),

            "scoped_hybrid_recall": recall(
                response["hybrid_results"]
            ),

            "scoped_reranked_recall": recall(
                response["reranked_results"]
            ),

            "latency_ms": latency,

            "reranked_ids": [
                c["chunk_id"]
                for c in response["reranked_results"]
            ]
        }

        records.append(record)

        print(
            f"\n{question['id']} | {sources}"
        )

        print(
            f"Baseline: {record['baseline_recall']} | "
            f"Scoped pool: {record['scoped_pool_recall']} | "
            f"Scoped final: {record['scoped_reranked_recall']}"
        )

    print("\n--- FINAL COMPARISON ---")

    multi = [
        r for r in records
        if r["category"] == "multi_document"
        and r["answerable"]
    ]

    summary = {}

    print("Total routed questions:", len(records))
    print("Routed multi-document questions:", len(multi))

    if multi:

        for metric in [
            "baseline_recall",
            "scoped_pool_recall",
            "scoped_hybrid_recall",
            "scoped_reranked_recall",
            "latency_ms",
            "candidate_count"
        ]:

            summary[metric] = mean(
                r[metric] for r in multi
            )

            print(
                f"{metric}: {summary[metric]:.4f}"
            )

    OUTPUT_FILE.write_text(
        json.dumps({
            "summary": summary,
            "records": records,
            "gemini_api_requests": 0
        }, indent=2),
        encoding="utf-8"
    )

    print("\nGemini API requests: 0")
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
