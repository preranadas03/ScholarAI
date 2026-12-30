import unittest

from unittest.mock import patch

from src.rag_pipeline import RAGPipeline
from src.citation_validator import ABSTENTION_MESSAGE


class TestVerificationIntegration(unittest.TestCase):

    def setUp(self):

        for name in ["AdaptiveSearch", "LLMClient", "ClaimVerifier"]:

            patcher = patch(f"src.rag_pipeline.{name}")

            setattr(self, f"mock_{name}", patcher.start())

            self.addCleanup(patcher.stop)

        self.pipeline = RAGPipeline()

        self.report = {
            "overall_status": "ALL_CLAIMS_SUPPORTED",
            "total_claims": 1,
            "support_ratio": 1.0
        }

        self.verifier = self.mock_ClaimVerifier

        self.verifier.return_value.verify.return_value = (
            self.report
        )

        self.answer = "LoRA freezes pretrained weights [S1]."

        self.sources = {
            "S1": {
                "chunk_id": "mock_lora_1",
                "source": "lora.pdf",
                "page": 1,
                "text": "LoRA freezes pretrained weights."
            }
        }

    def verify(self):

        return self.pipeline.verify_answer(
            self.answer,
            self.sources
        )

    def test_lazy_initialization(self):

        self.verifier.assert_not_called()
        self.assertIsNone(self.pipeline.claim_verifier)

    def test_enabled_by_default(self):

        self.assertTrue(
            self.pipeline.enable_semantic_verification
        )

    def test_first_verification_loads_model(self):

        result = self.verify()

        self.verifier.assert_called_once()
        self.assertTrue(result["verification_performed"])
        self.assertIsNotNone(self.pipeline.claim_verifier)

    def test_model_reuse(self):

        self.verify()
        self.verify()

        self.verifier.assert_called_once()

        self.assertEqual(
            self.verifier.return_value.verify.call_count, 2
        )

    def test_disabled_verification(self):

        self.pipeline.enable_semantic_verification = False

        result = self.verify()

        self.verifier.assert_not_called()

        self.assertFalse(result["verification_enabled"])
        self.assertFalse(result["verification_performed"])

        self.assertEqual(
            result["verification_skip_reason"], "disabled"
        )

    def test_abstention_skips_verification(self):

        result = self.pipeline.verify_answer(
            ABSTENTION_MESSAGE, {}, abstained=True
        )

        self.verifier.assert_not_called()

        self.assertFalse(result["verification_performed"])

        self.assertEqual(
            result["verification_skip_reason"], "abstained"
        )

    def test_empty_answer_skips_verification(self):

        result = self.pipeline.verify_answer("   ", {})

        self.verifier.assert_not_called()

        self.assertEqual(
            result["verification_skip_reason"], "empty_answer"
        )

    def test_report_preserved(self):

        result = self.verify()

        self.assertEqual(
            result["semantic_verification"], self.report
        )

    def test_correct_answer_and_sources_forwarded(self):

        self.verify()

        self.verifier.return_value.verify.assert_called_once_with(
            self.answer, self.sources
        )

    def test_cold_start_timing(self):

        result = self.verify()

        self.assertGreaterEqual(
            result["verification_model_load_ms"], 0.0
        )

        self.assertGreaterEqual(
            result["semantic_verification_ms"], 0.0
        )

    def test_warm_model_load_time_is_zero(self):

        self.verify()

        result = self.verify()

        self.assertEqual(
            result["verification_model_load_ms"], 0.0
        )

    def test_skipped_verification_timings(self):

        result = self.pipeline.verify_answer(
            ABSTENTION_MESSAGE, {}, abstained=True
        )

        self.assertEqual(
            result["verification_model_load_ms"], 0.0
        )

        self.assertEqual(
            result["semantic_verification_ms"], 0.0
        )

        self.assertIsNone(result["semantic_verification"])

    def test_model_initialization_failure(self):

        self.verifier.side_effect = RuntimeError(
            "Mock initialization failure"
        )

        result = self.verify()

        self.assertFalse(result["verification_performed"])

        self.assertIsNone(result["semantic_verification"])

        self.assertIsNone(self.pipeline.claim_verifier)

        self.assertEqual(
            result["verification_skip_reason"],
            "verification_failed"
        )

        self.assertEqual(
            result["verification_error"]["stage"],
            "initialization"
        )

        self.assertEqual(
            result["verification_error"]["error_type"],
            "RuntimeError"
        )

    def test_inference_failure_handled(self):

        self.verifier.return_value.verify.side_effect = (
            RuntimeError("Mock inference failure")
        )

        result = self.verify()

        self.assertFalse(result["verification_performed"])

        self.assertIsNone(result["semantic_verification"])

        self.assertEqual(
            result["verification_error"]["stage"],
            "inference"
        )

        self.assertEqual(
            result["verification_skip_reason"],
            "verification_failed"
        )

        self.assertIsNone(self.pipeline.claim_verifier)

    def test_success_has_no_error(self):

        result = self.verify()

        self.assertTrue(result["verification_performed"])

        self.assertIsNone(result["verification_error"])

    def test_disabled_has_no_error(self):

        self.pipeline.enable_semantic_verification = False

        result = self.verify()

        self.assertIsNone(result["verification_error"])

    def test_abstention_has_no_error(self):

        result = self.pipeline.verify_answer(
            ABSTENTION_MESSAGE, {}, abstained=True
        )

        self.assertIsNone(result["verification_error"])

    def test_failure_timings_preserved(self):

        self.verifier.return_value.verify.side_effect = (
            RuntimeError("Mock failure")
        )

        result = self.verify()

        self.assertGreaterEqual(
            result["verification_model_load_ms"], 0.0
        )

        self.assertGreaterEqual(
            result["semantic_verification_ms"], 0.0
        )

    def test_sensitive_error_message_not_exposed(self):

        self.verifier.side_effect = RuntimeError(
            "secret-token-example-123"
        )

        result = self.verify()

        self.assertNotIn(
            "secret-token-example-123",
            str(result)
        )

    def test_recovery_after_inference_failure(self):

        self.verifier.return_value.verify.side_effect = (
            RuntimeError("Temporary failure")
        )

        failed = self.verify()

        self.assertFalse(
            failed["verification_performed"]
        )

        self.verifier.return_value.verify.side_effect = None

        recovered = self.verify()

        self.assertTrue(
            recovered["verification_performed"]
        )

        self.assertIsNone(
            recovered["verification_error"]
        )

        self.assertEqual(
            self.verifier.call_count, 2
        )


    def test_no_additional_llm_calls(self):

        self.verify()

        self.mock_LLMClient.return_value.generate.assert_not_called()

    def test_abstention_after_model_loaded(self):

        self.verify()

        result = self.pipeline.verify_answer(
            ABSTENTION_MESSAGE, {}, abstained=True
        )

        self.verifier.assert_called_once()

        self.verifier.return_value.verify.assert_called_once()

        self.assertFalse(result["verification_performed"])


if __name__ == "__main__":

    unittest.main(verbosity=2)
