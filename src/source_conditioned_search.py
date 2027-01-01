import json
import re
import time

from pathlib import Path
from statistics import mean

import numpy as np
import torch

from src.adaptive_search import AdaptiveSearch
from src.document_scoped_search import DocumentScopedSearch
from src.hybrid_search import reciprocal_rank_fusion
from src.reranker_model import BATCH_SIZE


DEFAULT_TOP_K = 10
LOCAL_DEPTH = 20

EVAL_DIR = Path("data/evaluation")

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
            r"['\u2019]s\b", " ", text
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
# SOURCE-CONDITIONED SEARCH ENGINE
# ============================================================

class SourceConditionedSearch(DocumentScopedSearch):

    @staticmethod
    def balanced_selection(groups, sources):

        queues = {
            source: groups[source].copy()
            for source in sources
        }

        ranked = []
        seen = set()

        while True:

            added = False

            for source in sources:

                while queues[source]:

                    item = dict(
                        queues[source].pop(0)
                    )

                    chunk_id = item["chunk_id"]

                    if chunk_id in seen:
                        continue

                    item["rank"] = len(ranked) + 1

                    ranked.append(item)
                    seen.add(chunk_id)

                    added = True

                    break

            if not added:
                break

        return ranked

    def search(self, query, top_k=DEFAULT_TOP_K):

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty."
            )

        if not isinstance(top_k, int) or top_k < 1:

            raise ValueError(
                "top_k must be positive."
            )

        start = time.perf_counter()

        sources = self.detect_sources(query)

        # Preserve original retrieval behaviour.
        baseline = AdaptiveSearch.search(
            self,
            query,
            top_k=top_k
        )

        if not 2 <= len(sources) <= top_k:

            return baseline

        if baseline["top_relevance_logit"] is None:

            return baseline

        hybrid = self.reranked_search.hybrid

        corpus_size = len(hybrid.dense.chunks)

        groups = {}
        subqueries = {}
        cache = {}

        hybrid_time = baseline["hybrid_time_ms"]

        preparation_time = baseline[
            "preparation_time_ms"
        ]

        rerank_time = baseline["reranking_time_ms"]

        truncated_count = baseline["truncated_count"]

        candidate_offset = 0

        for source in sources:

            search_query = focused_query(
                query,
                source,
                sources
            )

            subqueries[source] = search_query

            hybrid_start = time.perf_counter()

            # Retrieve candidates for this source.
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
                item for item in dense
                if item["source"] == source
            ][:LOCAL_DEPTH]

            sparse_local = [
                item for item in sparse
                if item["source"] == source
            ][:LOCAL_DEPTH]

            candidates = reciprocal_rank_fusion(
                dense_local,
                sparse_local
            )

            hybrid_time += (
                time.perf_counter() - hybrid_start
            ) * 1000

            if not candidates:

                output = dict(baseline)

                output["scope_fallback_reason"] = (
                    f"no_candidates_for_{source}"
                )

                output["total_time_ms"] = (
                    time.perf_counter() - start
                ) * 1000

                return output

            # Cross-encoder preparation.
            prep_start = time.perf_counter()

            pairs, token_counts, truncated = (
                self.reranked_search.prepare_pairs(
                    search_query,
                    candidates
                )
            )

            preparation_time += (
                time.perf_counter() - prep_start
            ) * 1000

            truncated_count += truncated

            # Local reranking.
            rerank_start = time.perf_counter()

            scores = self.reranked_search.reranker.predict(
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

            rerank_time += (
                time.perf_counter() - rerank_start
            ) * 1000

            ranked = []

            for candidate, score, tokens in zip(
                candidates,
                scores,
                token_counts
            ):

                item = dict(candidate)

                item["local_hybrid_rank"] = item["rank"]

                item["hybrid_rank"] = (
                    candidate_offset + item["rank"]
                )

                item["reranker_score"] = float(score)

                item["score"] = float(score)

                item["pair_token_count"] = tokens

                item["focused_query"] = search_query

                item["retrieval_strategy"] = (
                    "source_conditioned"
                )

                ranked.append(item)

            candidate_offset += len(candidates)

            ranked.sort(
                key=lambda item: (
                    -item["reranker_score"],
                    item["local_hybrid_rank"]
                )
            )

            for local_rank, item in enumerate(
                ranked, start=1
            ):

                item["local_reranker_rank"] = local_rank

            groups[source] = ranked

        # Balance results across the detected papers.
        selection_start = time.perf_counter()

        all_candidates = self.balanced_selection(
            groups,
            sources
        )

        results = [
            dict(item)
            for item in all_candidates[:top_k]
        ]

        unique_sources = sorted({
            item["source"] for item in results
        })

        selection_time = (
            baseline["selection_time_ms"]
            + (
                time.perf_counter() - selection_start
            ) * 1000
        )

        return {

            "query": query,

            "results": results,

            "all_candidates": all_candidates,

            "strategy": "source_conditioned",

            "comparison_query": True,

            "detected_sources": sources,

            "subqueries": subqueries,

            "candidate_count": len(all_candidates),

            "unique_sources": unique_sources,

            "number_of_sources": len(unique_sources),

            # Keep the original-question relevance score.
            # Focused-query logits are not used for the gate.
            "top_relevance_logit": (
                baseline["top_relevance_logit"]
            ),

            "gate_score_basis": "original_global_query",

            "gate_candidate_count": (
                baseline["candidate_count"]
            ),

            "truncated_count": truncated_count,

            "hybrid_time_ms": hybrid_time,

            "preparation_time_ms": preparation_time,

            "reranking_time_ms": rerank_time,

            "selection_time_ms": selection_time,

            "total_time_ms": (
                time.perf_counter() - start
            ) * 1000
        }


# ============================================================
# INTEGRATION EVALUATION
# ============================================================

def smoke_test():

    from src.context_builder import (
        build_context
    )

    from src.relevance_gate import (
        RelevanceGate
    )

    from src.rank_balancing import (
        apply_rank_balancing
    )

    questions = json.loads(
        (EVAL_DIR / "reviewed_questions.json")
        .read_text(encoding="utf-8-sig")
    )

    questions = [
        q for q in questions
        if not q["development_overlap"]
    ]

    previous = json.loads(
        (
            EVAL_DIR
            / "v2_rank_fusion_experiment.json"
        ).read_text(encoding="utf-8-sig")
    )

    previous_map = {
        record["id"]: record
        for record in previous["records"]
    }

    engine = SourceConditionedSearch()

    gate = RelevanceGate()

    records = []

    reproduced = 0
    compared = 0

    print("\n--- SOURCE-CONDITIONED INTEGRATION ---")

    print("Development questions:", len(questions))
    print("Gemini API requests: 0")

    for question in questions:

        retrieval = engine.search(
            question["question"],
            top_k=DEFAULT_TOP_K
        )

        ids = [
            chunk["chunk_id"]
            for chunk in retrieval["results"]
        ]

        assert len(ids) == len(set(ids))

        assert len(ids) <= DEFAULT_TOP_K

        gate_result = gate.evaluate(retrieval)

        balanced = apply_rank_balancing(retrieval)

        if retrieval["strategy"] == "source_conditioned":

            assert not balanced[
                "rank_balancing"
            ]["applied"]

            assert set(
                retrieval["detected_sources"]
            ) == set(
                retrieval["unique_sources"]
            )

        # Examine context independently of the gate.
        context = build_context(
            balanced["results"]
        )

        context_ids = {
            chunk["chunk_id"]
            for chunk in context["sources"].values()
        }

        expected = set(
            question["expected_evidence"]
        )

        recall = None
        context_recall = None

        if question["answerable"]:

            recall = (
                len(expected & set(ids))
                / len(expected)
            )

            context_recall = (
                len(expected & context_ids)
                / len(expected)
            )

        # A blocked query sends no evidence to the LLM.
        gated_context_recall = (
            context_recall
            if gate_result["accepted"]
            else 0.0
        ) if question["answerable"] else None

        if question["id"] in previous_map:

            compared += 1

            previous_ids = previous_map[
                question["id"]
            ]["focused_reranked"][
                "selected_chunk_ids"
            ]

            reproduced += (
                ids == previous_ids
            )

        records.append({
            "id": question["id"],
            "category": question["category"],
            "answerable": question["answerable"],
            "strategy": retrieval["strategy"],
            "evidence_recall": recall,
            "context_recall": context_recall,
            "gated_context_recall": gated_context_recall,
            "gate_accepted": gate_result["accepted"]
        })

        print(
            f"{question['id']} | "
            f"{retrieval['strategy']} | "
            f"Gate accepted: "
            f"{gate_result['accepted']} | PASS"
        )

    summary = {

        "questions": len(records),

        "reproduced_rankings": reproduced,

        "compared_rankings": compared,

        "source_conditioned_questions": sum(
            record["strategy"] == "source_conditioned"
            for record in records
        ),

        "answerable_gate_accepted": sum(
            record["gate_accepted"]
            for record in records
            if record["answerable"]
        ),

        "answerable_questions": sum(
            record["answerable"]
            for record in records
        ),

        "unanswerable_gate_rejected": sum(
            not record["gate_accepted"]
            for record in records
            if not record["answerable"]
        ),

        "unanswerable_questions": sum(
            not record["answerable"]
            for record in records
        )
    }

    for category in [
        "single_document",
        "multi_document"
    ]:

        subset = [
            record for record in records
            if record["answerable"]
            and record["category"] == category
        ]

        summary[category] = {

            "questions": len(subset),

            "evidence_recall": mean(
                record["evidence_recall"]
                for record in subset
            ),

            "context_recall": mean(
                record["context_recall"]
                for record in subset
            ),

            "gated_context_recall": mean(
                record["gated_context_recall"]
                for record in subset
            )
        }

    print("\n--- INTEGRATION SUMMARY ---")

    print(json.dumps(summary, indent=2))

    print("\nGemini API requests: 0")


if __name__ == "__main__":

    smoke_test()