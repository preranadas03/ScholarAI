import unittest

from unittest.mock import patch

from src.rag_pipeline import RAGPipeline


class TestFailureHandlingPipeline(unittest.TestCase):

    def setUp(self):

        for name in [
            "AdaptiveSearch",
            "LLMClient",
            "ClaimVerifier",
            "build_context",
            "build_prompt"
        ]:

            patcher = patch(f"src.rag_pipeline.{name}")

            setattr(
                self,
                f"mock_{name}",
                patcher.start()
            )

            self.addCleanup(patcher.stop)

        self.pipeline = RAGPipeline(
            enable_rank_balancing=False
        )

        self.answer = (
            "LoRA freezes pretrained weights [S1]."
        )

        self.sources = {
            "S1": {
                "chunk_id": "mock_lora_1",
                "source": "lora.pdf",
                "page": 1,
                "score": 8.0,
                "text": "LoRA freezes pretrained weights."
            }
        }

        self.pipeline.search_engine.search.return_value = {
            "results": [],
            "candidate_count": 1,
            "top_relevance_logit": 8.0,
            "total_time_ms": 10.0
        }

        self.mock_build_context.return_value = {
            "sources": self.sources,
            "character_count": 100
        }

        self.mock_build_prompt.return_value = {
            "system_instruction": "Use evidence.",
            "user_prompt": "Explain LoRA.",
            "sources": self.sources
        }

        self.pipeline.llm.generate.return_value = {
            "answer": self.answer,
            "model": "mock-model",
            "token_usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "thinking_tokens": 0,
                "total_tokens": 120
            },
            "finish_reason": "STOP",
            "attempts": 1,
            "retry_count": 0,
            "retry_wait_ms": 0.0,
            "generation_time_ms": 50.0
        }

    def assert_answer_preserved(self, response):

        self.assertEqual(
            response["answer"], self.answer
        )

        self.assertEqual(
            response["evidence_sources"],
            self.sources
        )

        self.assertTrue(response["llm_called"])

        self.assertFalse(
            response["verification_performed"]
        )

        self.assertIsNone(
            response["semantic_verification"]
        )

        self.assertEqual(
            response["citation_validation"]["status"],
            "VALID_REFERENCE_IDS"
        )

        self.assertEqual(
            response["token_usage"]["total_tokens"],
            120
        )

        self.pipeline.llm.generate.assert_called_once()

    def test_answer_survives_initialization_failure(self):

        self.mock_ClaimVerifier.side_effect = RuntimeError(
            "Model loading failed"
        )

        response = self.pipeline.answer(
            "How does LoRA work?"
        )

        self.assert_answer_preserved(response)

        self.assertEqual(
            response["verification_error"]["stage"],
            "initialization"
        )

    def test_answer_survives_inference_failure(self):

        self.mock_ClaimVerifier.return_value.verify.side_effect = (
            RuntimeError("Inference failed")
        )

        response = self.pipeline.answer(
            "How does LoRA work?"
        )

        self.assert_answer_preserved(response)

        self.assertEqual(
            response["verification_error"]["stage"],
            "inference"
        )

    def test_successful_answer_has_no_error(self):

        report = {
            "overall_status": "ALL_CLAIMS_SUPPORTED",
            "total_claims": 1,
            "support_ratio": 1.0
        }

        self.mock_ClaimVerifier.return_value.verify.return_value = (
            report
        )

        response = self.pipeline.answer(
            "How does LoRA work?"
        )

        self.assertEqual(response["answer"], self.answer)

        self.assertTrue(
            response["verification_performed"]
        )

        self.assertIsNone(
            response["verification_error"]
        )

        self.assertEqual(
            response["semantic_verification"],
            report
        )

    def test_early_abstention_has_no_error(self):

        self.pipeline.search_engine.search.return_value[
            "top_relevance_logit"
        ] = -10.0

        response = self.pipeline.answer(
            "How do I bake a cake?"
        )

        self.assertFalse(response["llm_called"])

        self.assertIsNone(
            response["verification_error"]
        )

        self.pipeline.llm.generate.assert_not_called()

        self.mock_ClaimVerifier.assert_not_called()

    def test_empty_context_has_no_error(self):

        self.mock_build_context.return_value = {
            "sources": {},
            "character_count": 0
        }

        response = self.pipeline.answer(
            "How does LoRA work?"
        )

        self.assertFalse(response["llm_called"])

        self.assertIsNone(
            response["verification_error"]
        )

        self.pipeline.llm.generate.assert_not_called()

        self.mock_ClaimVerifier.assert_not_called()


if __name__ == "__main__":

    unittest.main(verbosity=2)
