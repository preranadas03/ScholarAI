import re
import time
from pathlib import Path

import numpy as np
import torch

from src.adaptive_search import AdaptiveSearch
from src.hybrid_search import reciprocal_rank_fusion
from src.reranker_model import BATCH_SIZE


class DocumentScopedSearch(AdaptiveSearch):

    def detect_sources(self, query):

        sources = {
            c["source"]
            for c in self.reranked_search.hybrid.dense.chunks
        }

        matches = []

        for source in sources:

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
                matches.append((
                    match.start(),
                    match.end(),
                    source
                ))

        matches.sort(
            key=lambda x: (-(x[1] - x[0]), x[0], x[2])
        )

        accepted = []

        for start, end, source in matches:

            if any(
                start < b and end > a
                for a, b, _ in accepted
            ):
                continue

            accepted.append((start, end, source))

        return list(dict.fromkeys(
            source
            for _, _, source in sorted(accepted)
        ))

    def search(self, query, top_k=5):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be positive.")

        sources = self.detect_sources(query)

        comparison = bool(re.search(
            r"\b(compar\w*|contrast\w*|differ\w*|"
            r"extend\w*|versus|vs)\b",
            query,
            re.IGNORECASE
        ))

        # Preserve existing behaviour for other queries.
        if (
            len(sources) != 2
            or not comparison
            or not 2 <= top_k <= 10
        ):
            return super().search(query, top_k)

        start = time.perf_counter()
        hybrid = self.reranked_search.hybrid

        corpus_size = len(hybrid.dense.chunks)

        dense = hybrid.dense.search(
            query, top_k=corpus_size
        )["results"]

        sparse = hybrid.sparse.search(
            query, top_k=corpus_size
        )["results"]

        candidates = []

        for source in sources:

            dense_local = [
                c for c in dense
                if c["source"] == source
            ][:10]

            sparse_local = [
                c for c in sparse
                if c["source"] == source
            ][:10]

            local = reciprocal_rank_fusion(
                dense_local, sparse_local
            )

            if not local:
                return super().search(query, top_k)

            candidates.extend(local)

        hybrid_time = (
            time.perf_counter() - start
        ) * 1000

        preparation_start = time.perf_counter()

        pairs, token_counts, truncated_count = (
            self.reranked_search.prepare_pairs(
                query, candidates
            )
        )

        preparation_time = (
            time.perf_counter() - preparation_start
        ) * 1000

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
            raise ValueError("Invalid reranker scores.")

        rerank_time = (
            time.perf_counter() - rerank_start
        ) * 1000

        selection_start = time.perf_counter()

        ranked = []

        for rank, (candidate, score, tokens) in enumerate(
            zip(candidates, scores, token_counts),
            start=1
        ):

            item = dict(candidate)

            item["local_hybrid_rank"] = item["rank"]
            item["hybrid_rank"] = rank
            item["reranker_score"] = float(score)
            item["score"] = float(score)
            item["pair_token_count"] = tokens

            ranked.append(item)

        ranked.sort(
            key=lambda c: (
                -c["reranker_score"],
                c["hybrid_rank"]
            )
        )

        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank

        grouped = {
            source: [
                c for c in ranked
                if c["source"] == source
            ]
            for source in sources
        }

        # Alternate documents so that both appear
        # early in the context.
        results = []

        while len(results) < top_k:

            added = False

            for source in sources:

                if (
                    grouped[source]
                    and len(results) < top_k
                ):

                    item = dict(grouped[source].pop(0))

                    item["rank"] = len(results) + 1

                    item["retrieval_strategy"] = (
                        "document_scoped"
                    )

                    results.append(item)
                    added = True

            if not added:
                break

        unique_sources = sorted({
            c["source"] for c in results
        })

        selection_time = (
            time.perf_counter() - selection_start
        ) * 1000

        return {
            "query": query,
            "results": results,
            "all_candidates": ranked,
            "strategy": "document_scoped",
            "comparison_query": True,
            "detected_sources": sources,
            "candidate_count": len(ranked),
            "unique_sources": unique_sources,
            "number_of_sources": len(unique_sources),

            "top_relevance_logit": max(
                c["reranker_score"] for c in ranked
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


def smoke_test():

    from src.context_builder import build_context
    from src.relevance_gate import RelevanceGate
    from src.rank_balancing import apply_rank_balancing

    engine = DocumentScopedSearch()
    gate = RelevanceGate()

    tests = [
        (
            "Compare BERT and RoBERTa pretraining.",
            5, True
        ),
        (
            "Compare LoRA and AdaLoRA rank allocation.",
            10, True
        ),
        (
            "How does FlashAttention reduce memory usage?",
            5, False
        ),
        (
            "What causes ocean tides?",
            5, False
        )
    ]

    for query, k, scoped_expected in tests:

        result = engine.search(query, top_k=k)

        ids = [
            c["chunk_id"] for c in result["results"]
        ]

        assert len(ids) == len(set(ids))
        assert len(ids) <= k

        assert (
            result["strategy"] == "document_scoped"
        ) == scoped_expected

        decision = gate.evaluate(result)
        balanced = apply_rank_balancing(result)

        context = build_context(balanced["results"])

        context_sources = {
            c["source"]
            for c in context["sources"].values()
        }

        if scoped_expected:

            assert result["number_of_sources"] == 2
            assert len(context_sources) == 2
            assert not balanced["rank_balancing"]["applied"]

        print("\nQuery:", query)
        print("Strategy:", result["strategy"])
        print("Requested K:", k)
        print("Retrieved chunks:", len(ids))
        print("Context papers:", sorted(context_sources))
        print("Gate accepted:", decision["accepted"])
        print("PASS")

    print("\nAll integration smoke tests passed.")
    print("Gemini API requests: 0")


if __name__ == "__main__":
    smoke_test()
