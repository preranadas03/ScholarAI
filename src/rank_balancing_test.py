import unittest

from src.rank_balancing import (
    balance_rankings,
    apply_rank_balancing
)


class TestRankBalancing(unittest.TestCase):

    def setUp(self):

        hybrid_ranks = [
            2, 1, 5, 6, 28,
            9, 4, 8, 11, 3,
            12, 13, 14, 15, 16,
            17, 7
        ]

        self.candidates = [
            {
                "chunk_id": f"chunk_{i}",

                "rank": i,

                "hybrid_rank": hybrid_rank,

                "source": "transformer.pdf",

                "page": 4,

                "text": f"Passage {i}",

                "score": float(-i),

                "reranker_score": float(-i)
            }

            for i, hybrid_rank in enumerate(
                hybrid_ranks, 1
            )
        ]

    def make_retrieval(
        self,
        score=-0.6281,
        comparison=False
    ):

        return {
            "results": self.candidates[:5],

            "all_candidates": self.candidates,

            "comparison_query": comparison,

            "top_relevance_logit": score,

            "strategy": (
                "source_aware"
                if comparison
                else "cross_encoder"
            )
        }

    def test_union_recovers_targets(self):

        results = balance_rankings(
            self.candidates
        )

        ids = {
            item["chunk_id"]
            for item in results
        }

        self.assertIn("chunk_7", ids)

        self.assertIn("chunk_17", ids)

        self.assertEqual(len(results), 8)

    def test_no_duplicates(self):

        results = balance_rankings(
            self.candidates
        )

        ids = [
            item["chunk_id"]
            for item in results
        ]

        self.assertEqual(
            len(ids),
            len(set(ids))
        )

    def test_original_evidence_preserved(self):

        results = balance_rankings(
            self.candidates
        )

        self.assertEqual(
            [
                item["chunk_id"]
                for item in results[:5]
            ],
            [
                item["chunk_id"]
                for item in self.candidates[:5]
            ]
        )

    def test_weak_relevance_activates(self):

        output = apply_rank_balancing(
            self.make_retrieval()
        )

        self.assertTrue(
            output["rank_balancing"]["applied"]
        )

        self.assertEqual(
            output["strategy"],
            "rank_balanced"
        )

        self.assertEqual(
            len(output["results"]), 8
        )

    def test_strong_relevance_skips(self):

        output = apply_rank_balancing(
            self.make_retrieval(score=5.0)
        )

        self.assertFalse(
            output["rank_balancing"]["applied"]
        )

        self.assertEqual(
            len(output["results"]), 5
        )

    def test_threshold_boundary(self):

        output = apply_rank_balancing(
            self.make_retrieval(score=0.0)
        )

        self.assertFalse(
            output["rank_balancing"]["applied"]
        )

    def test_comparison_preserved(self):

        output = apply_rank_balancing(
            self.make_retrieval(comparison=True)
        )

        self.assertFalse(
            output["rank_balancing"]["applied"]
        )

        self.assertEqual(
            output["strategy"],
            "source_aware"
        )

    def test_empty_results(self):

        retrieval = self.make_retrieval()

        retrieval["results"] = []

        output = apply_rank_balancing(
            retrieval
        )

        self.assertFalse(
            output["rank_balancing"]["applied"]
        )

    def test_input_not_modified(self):

        retrieval = self.make_retrieval()

        apply_rank_balancing(retrieval)

        self.assertEqual(
            len(retrieval["results"]), 5
        )

        self.assertNotIn(
            "selection_method",
            self.candidates[0]
        )

    def test_invalid_threshold(self):

        with self.assertRaises(ValueError):

            apply_rank_balancing(
                self.make_retrieval(),

                threshold=float("nan")
            )

    def test_custom_threshold(self):

        output = apply_rank_balancing(
            self.make_retrieval(score=1.0),

            threshold=2.0
        )

        self.assertTrue(
            output["rank_balancing"]["applied"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
