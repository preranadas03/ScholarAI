import json
import re
import time

from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from src.document_scoped_search import DocumentScopedSearch
from src.hybrid_search import reciprocal_rank_fusion
from src.reranker_model import BATCH_SIZE


# ============================================================
# CONFIGURATION
# ============================================================

EVAL_DIR = Path("data/evaluation")

TOP_K = 10
LOCAL_DEPTH = 20
RRF_CONSTANT = 60

OUTPUT = EVAL_DIR / "v2_rank_fusion_experiment.json"

METHODS = [
    "scoped_original",
    "focused_hybrid",
    "focused_reranked",
    "focused_fusion",
    "dual_query_fusion"
]

STOPWORDS = set(
    "compare contrast how do does did the a an and with "
    "from in of on for to is are used use versus vs "
    "differ difference terms what which between introduced"
    .split()
)


# ============================================================
# QUERY DECOMPOSITION
# ============================================================

def source_pattern(source):

    stem = Path(source).stem

    stem = re.sub(
        r"(?<=[A-Za-z])(?=\d)", " ", stem
    )

    parts = re.split(r"[-_\s]+", stem)

    return (
        r"(?<!\w)"
        + r"[-_\s]*".join(map(re.escape, parts))
        + r"(?!\w)"
    )


def focused_query(query, target, sources):

    ordered = sorted(
        sources,
        key=lambda s: -len(Path(s).stem)
    )

    pattern = re.compile(
        "|".join(source_pattern(s) for s in ordered),
        re.IGNORECASE
    )

    matches = list(pattern.finditer(query))

    def content(text):

        text = pattern.sub(" ", text)

        text = re.sub(
            r"['\u2019]s\b",
            " ",
            text
        )

        words = re.findall(r"\b[\w-]+\b", text)

        return [
            word for word in words
            if word.casefold() not in STOPWORDS
        ]

    chosen = query

    if len(sources) == 2 and len(matches) == 2:

        a, b = matches

        between = query[a.end():b.start()]

        separators = re.finditer(
            r"\b(?:with|versus|vs|and|from)\b",
            between,
            re.IGNORECASE
        )

        for separator in separators:

            left = query[
                :a.end() + separator.start()
            ]

            right = query[
                a.end() + separator.end():
            ]

            if (
                len(content(left)) >= 2
                and len(content(right)) >= 2
            ):

                target_on_left = bool(
                    re.fullmatch(
                        source_pattern(target),
                        a.group(),
                        re.IGNORECASE
                    )
                )

                chosen = (
                    left if target_on_left else right
                )

                break

    label = next(
        (
            match.group()
            for match in matches
            if re.fullmatch(
                source_pattern(target),
                match.group(),
                re.IGNORECASE
            )
        ),
        Path(target).stem
    )

    return " ".join([label, *content(chosen)])


# ============================================================
# RANK FUSION
# ============================================================

def fuse_rankings(*rankings):

    scores = defaultdict(float)
    candidates = {}

    for ranking in rankings:

        seen = set()

        for rank, item in enumerate(
            ranking, start=1
        ):

            chunk_id = item["chunk_id"]

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            candidates[chunk_id] = item

            scores[chunk_id] += (
                1.0 / (RRF_CONSTANT + rank)
            )

    ordered_ids = sorted(
        scores,
        key=lambda cid: (
            -scores[cid],
            cid
        )
    )

    return [
        candidates[cid]
        for cid in ordered_ids
    ]


# ============================================================
# BALANCED MULTI-DOCUMENT SELECTION
# ============================================================

def round_robin(groups, sources):

    queues = {
        source: groups[source].copy()
        for source in sources
    }

    selected = []
    seen = set()

    while len(selected) < TOP_K:

        added = False

        for source in sources:

            while queues[source]:

                item = queues[source].pop(0)

                chunk_id = item["chunk_id"]

                if chunk_id in seen:
                    continue

                selected.append(item)

                seen.add(chunk_id)

                added = True

                break

            if len(selected) >= TOP_K:
                break

        if not added:
            break

    return selected


# ============================================================
# DOCUMENT-SCOPED RETRIEVAL
# ============================================================

def scoped_search(engine, query, sources, focused):

    start = time.perf_counter()

    hybrid = engine.reranked_search.hybrid

    corpus_size = len(hybrid.dense.chunks)

    hybrid_groups = {}
    ranked_groups = {}
    subqueries = {}

    cache = {}

    for source in sources:

        search_query = (
            focused_query(query, source, sources)
            if focused
            else query
        )

        subqueries[source] = search_query

        # Reuse rankings for identical search queries.
        if search_query not in cache:

            cache[search_query] = (
                hybrid.dense.search(
                    search_query,
                    top_k=corpus_size
                )["results"],
                hybrid.sparse.search(
                    search_query,
                    top_k=corpus_size
                )["results"]
            )

        dense, sparse = cache[search_query]

        dense_local = [
            c for c in dense
            if c["source"] == source
        ][:LOCAL_DEPTH]

        sparse_local = [
            c for c in sparse
            if c["source"] == source
        ][:LOCAL_DEPTH]

        candidates = reciprocal_rank_fusion(
            dense_local,
            sparse_local
        )

        hybrid_groups[source] = candidates.copy()

        if not candidates:

            ranked_groups[source] = []

            continue

        # Prepare cross-encoder query-passage pairs.
        pairs, _, _ = (
            engine.reranked_search.prepare_pairs(
                search_query,
                candidates
            )
        )

        scores = engine.reranked_search.reranker.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            activation_fn=torch.nn.Identity()
        )

        scores = np.asarray(scores).reshape(-1)

        if (
            len(scores) != len(candidates)
            or not np.isfinite(scores).all()
        ):
            raise ValueError(
                "Invalid reranker scores."
            )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: (
                -float(item[1]),
                item[0]["rank"]
            )
        )

        ranked_groups[source] = [
            candidate
            for candidate, _ in ranked
        ]

    pool = [
        candidate
        for source in sources
        for candidate in hybrid_groups[source]
    ]

    return {
        "pool": pool,

        "selected": round_robin(
            ranked_groups,
            sources
        ),

        "hybrid_groups": hybrid_groups,

        "ranked_groups": ranked_groups,

        "subqueries": subqueries,

        "latency_ms": (
            time.perf_counter() - start
        ) * 1000
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_groups(
    question,
    groups,
    sources,
    subqueries
):

    pool = [
        candidate
        for source in sources
        for candidate in groups[source]
    ]

    selected = round_robin(
        groups,
        sources
    )

    expected = set(
        question["expected_evidence"]
    )

    expected_sources = set(
        question["expected_sources"]
    )

    if not expected or not expected_sources:

        raise ValueError(
            f"Invalid annotations: {question['id']}"
        )

    pool_ids = {
        chunk["chunk_id"]
        for chunk in pool
    }

    selected_ids = {
        chunk["chunk_id"]
        for chunk in selected
    }

    retrieved_sources = {
        chunk["source"]
        for chunk in selected
    }

    return {
        "pool_recall": (
            len(expected & pool_ids)
            / len(expected)
        ),

        "evidence_recall": (
            len(expected & selected_ids)
            / len(expected)
        ),

        "document_recall": (
            len(
                expected_sources
                & retrieved_sources
            )
            / len(expected_sources)
        ),

        "candidate_count": len(pool_ids),

        "retrieved_count": len(selected_ids),

        "subqueries": subqueries,

        "selected_chunk_ids": [
            chunk["chunk_id"]
            for chunk in selected
        ],

        "missing_evidence": sorted(
            expected - selected_ids
        )
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    if OUTPUT.exists():

        raise FileExistsError(
            f"Experiment report already exists: {OUTPUT}"
        )

    questions = json.loads(
        (EVAL_DIR / "reviewed_questions.json")
        .read_text(encoding="utf-8-sig")
    )

    questions = [
        q for q in questions
        if q["answerable"]
        and not q["development_overlap"]
        and q["category"] == "multi_document"
    ]

    if len(questions) != 15:

        raise ValueError(
            f"Expected 15 development questions, "
            f"found {len(questions)}"
        )

    # Load the original global retrieval baseline.
    baseline = json.loads(
        (
            EVAL_DIR
            / "v2_development_candidate_baseline.json"
        ).read_text(encoding="utf-8-sig")
    )

    baseline_map = {
        record["id"]: record
        for record in baseline["records"]
    }

    print("\n--- RANK FUSION EXPERIMENT ---")

    print("Dataset: Development")
    print("Questions:", len(questions))
    print("Top K:", TOP_K)
    print("Local depth:", LOCAL_DEPTH)
    print("RRF constant:", RRF_CONSTANT)
    print("Gemini API requests: 0")

    engine = DocumentScopedSearch()

    records = []

    for question in questions:

        query = question["question"]

        # Routing depends only on the question text
        # and available corpus filenames.
        sources = engine.detect_sources(query)

        if not 2 <= len(sources) <= TOP_K:

            raise ValueError(
                f"Unexpected routing failure: "
                f"{question['id']}"
            )

        # ====================================================
        # ORIGINAL QUERY RETRIEVAL
        # ====================================================

        original = scoped_search(
            engine,
            query,
            sources,
            focused=False
        )

        # ====================================================
        # FOCUSED QUERY RETRIEVAL
        # ====================================================

        focused = scoped_search(
            engine,
            query,
            sources,
            focused=True
        )

        original_groups = original["ranked_groups"]

        hybrid_groups = focused["hybrid_groups"]

        focused_groups = focused["ranked_groups"]

        # ====================================================
        # HYBRID + CROSS-ENCODER RANK FUSION
        # ====================================================

        fused_groups = {
            source: fuse_rankings(
                hybrid_groups[source],
                focused_groups[source]
            )
            for source in sources
        }

        # ====================================================
        # ORIGINAL + FOCUSED QUERY RANK FUSION
        # ====================================================

        dual_groups = {
            source: fuse_rankings(
                original_groups[source],
                focused_groups[source]
            )
            for source in sources
        }

        variants = {
            "scoped_original": original_groups,
            "focused_hybrid": hybrid_groups,
            "focused_reranked": focused_groups,
            "focused_fusion": fused_groups,
            "dual_query_fusion": dual_groups
        }

        record = {

            "id": question["id"],

            "question": query,

            "detected_sources": sources,

            "baseline_pool_recall": (
                baseline_map[
                    question["id"]
                ]["pool_recall"]
            ),

            "baseline_evidence_recall": (
                baseline_map[
                    question["id"]
                ]["adaptive_recall"]
            ),

            "shared_search_ms": {

                "original": original["latency_ms"],

                "focused": focused["latency_ms"]
            }
        }

        # ====================================================
        # EVALUATE ALL VARIANTS
        # ====================================================

        for method, groups in variants.items():

            if method == "scoped_original":

                subqueries = original["subqueries"]

            elif method == "dual_query_fusion":

                subqueries = {
                    source: [
                        original["subqueries"][source],
                        focused["subqueries"][source]
                    ]
                    for source in sources
                }

            else:

                subqueries = focused["subqueries"]

            record[method] = evaluate_groups(
                question,
                groups,
                sources,
                subqueries
            )

        records.append(record)

        print(
            f"{question['id']} | "

            f"Baseline: "
            f"{record['baseline_evidence_recall']:.3f} | "

            f"Original: "
            f"{record['scoped_original']['evidence_recall']:.3f} | "

            f"Hybrid: "
            f"{record['focused_hybrid']['evidence_recall']:.3f} | "

            f"Reranked: "
            f"{record['focused_reranked']['evidence_recall']:.3f} | "

            f"Fusion: "
            f"{record['focused_fusion']['evidence_recall']:.3f} | "

            f"Dual: "
            f"{record['dual_query_fusion']['evidence_recall']:.3f}"
        )

    # ========================================================
    # AGGREGATE METRICS
    # ========================================================

    summary = {

        "questions": len(records),

        "scoped_questions": len(records),

        "baseline_pool_recall": mean(
            r["baseline_pool_recall"]
            for r in records
        ),

        "baseline_evidence_recall": mean(
            r["baseline_evidence_recall"]
            for r in records
        ),

        "mean_shared_search_ms": {

            "original": mean(
                r["shared_search_ms"]["original"]
                for r in records
            ),

            "focused": mean(
                r["shared_search_ms"]["focused"]
                for r in records
            )
        }
    }

    for method in METHODS:

        summary[method] = {

            metric: mean(
                r[method][metric]
                for r in records
            )

            for metric in [
                "pool_recall",
                "evidence_recall",
                "document_recall",
                "candidate_count",
                "retrieved_count"
            ]
        }

        summary[method][
            "zero_evidence_questions"
        ] = sum(
            r[method]["evidence_recall"] == 0
            for r in records
        )

    # ========================================================
    # SAVE REPORT
    # ========================================================

    report = {

        "dataset_role": "development",

        "top_k": TOP_K,

        "local_depth": LOCAL_DEPTH,

        "rrf_constant": RRF_CONSTANT,

        "gemini_api_requests": 0,

        "summary": summary,

        "records": records
    }

    OUTPUT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n--- FINAL SUMMARY ---")

    print(json.dumps(summary, indent=2))

    print("\nReport saved:", OUTPUT)


if __name__ == "__main__":

    main()