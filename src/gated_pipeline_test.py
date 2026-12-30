import unittest

from unittest.mock import Mock, patch

from src.rag_pipeline import RAGPipeline

from src.citation_validator import (
    ABSTENTION_MESSAGE
)


class TestGatedPipeline(unittest.TestCase):

    def setUp(self):

        self.search_patch = patch(
            "src.rag_pipeline.AdaptiveSearch"
        )

        self.llm_patch = patch(
            "src.rag_pipeline.LLMClient"
        )

        self.mock_search = (
            self.search_patch.start()
        )

        self.mock_llm = (
            self.llm_patch.start()
        )

        self.addCleanup(
            self.search_patch.stop
        )

        self.addCleanup(
            self.llm_patch.stop
        )

        self.search_engine = (
            self.mock_search.return_value
        )

        self.llm = (
            self.mock_llm.return_value
        )

        self.llm.model_name = "mock-model"

        self.llm.generate.return_value = {
            "answer": "LoRA uses trainable adapters [S1].",
            "model": "mock-model",
            "generation_time_ms": 10.0,
            "token_usage": {
                "total_tokens": 100
            },
            "finish_reason": "STOP",
            "attempts": 1,
            "retry_count": 0,
            "retry_wait_ms": 0.0
        }

    def make_retrieval(
        self,
        score,
        count=1,
        empty=False
    ):

        results = []

        if not empty:

            results = [{
                "rank": 1,

                "chunk_id": "mock_p1_c0",

                "source": "lora.pdf",

                "page": 1,

                "score": score,

                "reranker_score": score,

                "hybrid_rank": 1,

                "text": (
                    "LoRA freezes pretrained weights "
                    "and trains low-rank adapters."
                )
            }]

        return {
            "top_relevance_logit": score,

            "candidate_count": count,

            "results": results,

            "all_candidates": list(results),

            "comparison_query": False,

            "strategy": "cross_encoder",

            "unique_sources": (
                ["lora.pdf"] if results else []
            ),

            "number_of_sources": (
                1 if results else 0
            ),

            "total_time_ms": 5.0
        }

    def test_low_relevance_skips_llm(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(-11.0)
        )

        pipeline = RAGPipeline()

        with patch(
            "src.rag_pipeline.build_context"
        ) as context_builder:

            response = pipeline.answer(
                "Chocolate cake recipe"
            )

            context_builder.assert_not_called()

        self.llm.generate.assert_not_called()

        self.assertFalse(response["llm_called"])

        self.assertEqual(
            response["answer"],
            ABSTENTION_MESSAGE
        )

        self.assertEqual(
            response["abstention_stage"],
            "relevance_gate"
        )

        self.assertEqual(
            response["api_attempts"],
            0
        )

        self.assertEqual(
            response["token_usage"]["total_tokens"],
            0
        )

    def test_high_relevance_calls_llm(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(5.0)
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "How does LoRA work?"
        )

        self.llm.generate.assert_called_once()

        self.assertTrue(response["llm_called"])

        self.assertTrue(
            response["relevance_gate"]["accepted"]
        )

        self.assertEqual(
            response["citation_validation"]["status"],
            "VALID_REFERENCE_IDS"
        )

    def test_negative_score_above_threshold(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(-0.9881)
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Research question"
        )

        self.assertTrue(response["llm_called"])

        self.llm.generate.assert_called_once()

    def test_disabled_gate(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(-11.0)
        )

        pipeline = RAGPipeline(
            enable_relevance_gate=False
        )

        response = pipeline.answer(
            "Research question"
        )

        self.assertFalse(
            response["relevance_gate"]["accepted"]
        )

        self.assertFalse(
            response["relevance_gate"]["blocked"]
        )

        self.assertTrue(response["llm_called"])

        self.llm.generate.assert_called_once()

    def test_empty_candidate_pool(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(
                None,
                count=0,
                empty=True
            )
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Research question"
        )

        self.llm.generate.assert_not_called()

        self.assertEqual(
            response["relevance_gate"]["reason"],
            "no_candidates"
        )

    def test_custom_threshold(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(-1.0)
        )

        pipeline = RAGPipeline(
            relevance_threshold=0.0
        )

        response = pipeline.answer(
            "Research question"
        )

        self.assertFalse(response["llm_called"])

        self.llm.generate.assert_not_called()

    def test_llm_abstention_after_gate(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(5.8)
        )

        self.llm.generate.return_value[
            "answer"
        ] = ABSTENTION_MESSAGE

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Unsupported benchmark question"
        )

        self.assertTrue(response["llm_called"])

        self.assertEqual(
            response["abstention_stage"],
            "llm"
        )

        self.assertTrue(
            response["citation_validation"]["abstained"]
        )

    def test_empty_context_after_gate(self):

        self.search_engine.search.return_value = (
            self.make_retrieval(
                5.0,
                empty=True
            )
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Research question"
        )

        self.llm.generate.assert_not_called()

        self.assertEqual(
            response["abstention_stage"],
            "empty_context"
        )

        self.assertIn(
            "relevance_gate_ms",
            response["timings"]
        )




    def make_balancing_retrieval(
        self,
        score=-0.6281,
        comparison=False
    ):

        hybrid_ranks = [
            2, 1, 5, 6, 28,
            9, 4, 8, 11, 3,
            12, 13, 14, 15, 16,
            17, 7
        ]

        candidates = []

        for rank, hybrid_rank in enumerate(
            hybrid_ranks, 1
        ):

            logit = score - (rank - 1) * 0.5

            candidates.append({
                "rank": rank,

                "chunk_id": f"mock_chunk_{rank}",

                "source": "transformer.pdf",

                "page": 4,

                "score": logit,

                "reranker_score": logit,

                "hybrid_rank": hybrid_rank,

                "text": (
                    f"Research evidence passage {rank}."
                )
            })

        return {
            "top_relevance_logit": score,

            "candidate_count": len(candidates),

            "results": candidates[:5],

            "all_candidates": candidates,

            "comparison_query": comparison,

            "strategy": (
                "source_aware"
                if comparison
                else "cross_encoder"
            ),

            "unique_sources": ["transformer.pdf"],

            "number_of_sources": 1,

            "total_time_ms": 5.0
        }

    def test_rank_balancing_recovers_evidence(self):

        self.search_engine.search.return_value = (
            self.make_balancing_retrieval()
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Why is attention scaled?"
        )

        retrieval = response["retrieval"]

        diagnostics = retrieval["rank_balancing"]

        self.assertTrue(diagnostics["applied"])

        self.assertEqual(
            retrieval["strategy"],
            "rank_balanced"
        )

        self.assertEqual(
            diagnostics["original_count"], 5
        )

        self.assertEqual(
            diagnostics["final_count"], 8
        )

        self.assertEqual(
            diagnostics["additional_chunks"], 3
        )

        supplied_ids = {
            source["chunk_id"]
            for source in
            response["evidence_sources"].values()
        }

        self.assertIn(
            "mock_chunk_7", supplied_ids
        )

        self.assertIn(
            "mock_chunk_17", supplied_ids
        )

        self.assertEqual(len(supplied_ids), 8)

        self.llm.generate.assert_called_once()

        self.assertIn(
            "rank_balancing_ms",
            response["timings"]
        )

    def test_rejected_query_skips_balancing(self):

        self.search_engine.search.return_value = (
            self.make_balancing_retrieval(
                score=-11.0
            )
        )

        pipeline = RAGPipeline()

        with patch(
            "src.rag_pipeline.apply_rank_balancing"
        ) as balancing:

            response = pipeline.answer(
                "Chocolate cake recipe"
            )

            balancing.assert_not_called()

        self.llm.generate.assert_not_called()

        self.assertEqual(
            response["abstention_stage"],
            "relevance_gate"
        )

        self.assertEqual(
            response["timings"]["rank_balancing_ms"],
            0.0
        )

    def test_strong_relevance_preserves_selection(self):

        self.search_engine.search.return_value = (
            self.make_balancing_retrieval(
                score=5.0
            )
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Research question"
        )

        retrieval = response["retrieval"]

        self.assertFalse(
            retrieval["rank_balancing"]["applied"]
        )

        self.assertEqual(
            retrieval["strategy"],
            "cross_encoder"
        )

        self.assertEqual(
            len(response["evidence_sources"]), 5
        )

        self.llm.generate.assert_called_once()

    def test_comparison_bypasses_rank_balancing(self):

        self.search_engine.search.return_value = (
            self.make_balancing_retrieval(
                comparison=True
            )
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Compare two research methods"
        )

        retrieval = response["retrieval"]

        self.assertFalse(
            retrieval["rank_balancing"]["applied"]
        )

        self.assertEqual(
            retrieval["strategy"],
            "source_aware"
        )

        self.assertEqual(
            retrieval["rank_balancing"]["reason"],
            "preserve_source_aware_selection"
        )

        self.llm.generate.assert_called_once()

    def test_disabled_rank_balancing(self):

        self.search_engine.search.return_value = (
            self.make_balancing_retrieval()
        )

        pipeline = RAGPipeline(
            enable_rank_balancing=False
        )

        response = pipeline.answer(
            "Research question"
        )

        retrieval = response["retrieval"]

        self.assertFalse(
            retrieval["rank_balancing"]["applied"]
        )

        self.assertEqual(
            retrieval["rank_balancing"]["reason"],
            "disabled"
        )

        self.assertEqual(
            len(response["evidence_sources"]), 5
        )

        self.llm.generate.assert_called_once()

    def test_balancing_threshold_boundary(self):

        self.search_engine.search.return_value = (
            self.make_balancing_retrieval(
                score=0.0
            )
        )

        pipeline = RAGPipeline()

        response = pipeline.answer(
            "Research question"
        )

        self.assertFalse(
            response["retrieval"]
            ["rank_balancing"]["applied"]
        )

        self.assertEqual(
            len(response["evidence_sources"]), 5
        )

    def test_custom_balancing_threshold(self):

        self.search_engine.search.return_value = (
            self.make_balancing_retrieval(
                score=1.0
            )
        )

        pipeline = RAGPipeline(
            balancing_threshold=2.0
        )

        response = pipeline.answer(
            "Research question"
        )

        self.assertTrue(
            response["retrieval"]
            ["rank_balancing"]["applied"]
        )

        self.assertEqual(
            len(response["evidence_sources"]), 8
        )

        self.llm.generate.assert_called_once()



# SEMANTIC_VERIFICATION_TEST_ISOLATION

from unittest.mock import patch as verification_patch

from src.rag_pipeline import RAGPipeline as VerificationPipeline


def disabled_verification(
    self,
    answer,
    sources,
    abstained=False
):

    return {
        "verification_enabled": False,
        "verification_performed": False,
        "verification_skip_reason": "disabled",
        "semantic_verification": None,
        "verification_model_load_ms": 0.0,
        "semantic_verification_ms": 0.0
    }


def setUpModule():

    global verification_patcher

    verification_patcher = verification_patch.object(
        VerificationPipeline,
        "verify_answer",
        disabled_verification
    )

    verification_patcher.start()


def tearDownModule():

    verification_patcher.stop()


if __name__ == "__main__":

    unittest.main(verbosity=2)
