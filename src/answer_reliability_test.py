import unittest
from copy import deepcopy

from src.answer_reliability import assess_reliability


class TestAnswerReliability(unittest.TestCase):

    def setUp(self):

        self.response = {
            "citation_validation": {
                "status": "VALID_REFERENCE_IDS",
                "abstained": False
            },
            "semantic_verification": {
                "overall_status": "ALL_CLAIMS_SUPPORTED",
                "total_claims": 2,
                "support_ratio": 1.0
            },
            "verification_enabled": True,
            "verification_performed": True,
            "verification_error": None,
            "llm_called": True,
            "finish_reason": "STOP",
            "abstention_stage": None
        }

    def assess(self):

        return assess_reliability(self.response)

    def assert_status(self, expected):

        self.assertEqual(
            self.assess()["status"], expected
        )

    def test_supported(self):

        self.assert_status("EVIDENCE_SUPPORTED")

    def test_partial_support(self):

        self.response["semantic_verification"].update({
            "overall_status": "PARTIALLY_SUPPORTED",
            "support_ratio": 0.5
        })

        self.assert_status("PARTIALLY_SUPPORTED")

    def test_conflicting_evidence(self):

        self.response["semantic_verification"][
            "overall_status"
        ] = "EVIDENCE_CONFLICTS"

        self.assert_status("POTENTIAL_EVIDENCE_CONFLICT")

    def test_inconclusive(self):

        self.response["semantic_verification"].update({
            "overall_status": "NOT_VERIFIED",
            "support_ratio": 0.0
        })

        self.assert_status("VERIFICATION_INCONCLUSIVE")

    def test_invalid_citations(self):

        self.response["citation_validation"][
            "status"
        ] = "INVALID_CITATIONS"

        self.assert_status("CITATION_ISSUES")

    def test_missing_citations(self):

        self.response["citation_validation"][
            "status"
        ] = "MISSING_CITATIONS"

        self.assert_status("CITATION_ISSUES")

    def test_claim_citation_errors(self):

        self.response["semantic_verification"][
            "overall_status"
        ] = "CITATION_ERRORS"

        self.assert_status("CITATION_ISSUES")

    def test_early_abstention(self):

        self.response.update({
            "citation_validation": {
                "status": "ABSTAINED",
                "abstained": True
            },
            "llm_called": False,
            "finish_reason": None,
            "semantic_verification": None,
            "verification_performed": False,
            "abstention_stage": "relevance_gate"
        })

        self.assert_status("INSUFFICIENT_INFORMATION")

        self.assertEqual(
            self.assess()["abstention_stage"],
            "relevance_gate"
        )

    def test_llm_abstention(self):

        self.response["citation_validation"][
            "abstained"
        ] = True

        self.response["abstention_stage"] = "llm"

        self.assert_status("INSUFFICIENT_INFORMATION")

    def test_verification_failure(self):

        self.response.update({
            "verification_error": {
                "stage": "inference"
            },
            "verification_performed": False,
            "semantic_verification": None
        })

        self.assert_status("VERIFICATION_UNAVAILABLE")

    def test_verification_disabled(self):

        self.response.update({
            "verification_enabled": False,
            "verification_performed": False,
            "semantic_verification": None
        })

        self.assert_status("VERIFICATION_DISABLED")

    def test_incomplete_generation(self):

        self.response["finish_reason"] = "MAX_TOKENS"

        self.assert_status("INCOMPLETE_GENERATION")

    def test_enum_finish_reason(self):

        self.response["finish_reason"] = (
            "FinishReason.STOP"
        )

        self.assert_status("EVIDENCE_SUPPORTED")

    def test_no_claims(self):

        self.response["semantic_verification"].update({
            "overall_status": "NO_CLAIMS",
            "total_claims": 0,
            "support_ratio": None
        })

        self.assert_status("VERIFICATION_INCONCLUSIVE")

    def test_zero_claims_not_supported(self):

        self.response["semantic_verification"][
            "total_claims"
        ] = 0

        self.assert_status("VERIFICATION_INCONCLUSIVE")

    def test_citation_error_priority(self):

        self.response["citation_validation"][
            "status"
        ] = "INVALID_CITATIONS"

        self.response["finish_reason"] = "MAX_TOKENS"

        result = self.assess()

        self.assertEqual(
            result["status"], "CITATION_ISSUES"
        )

        self.assertEqual(len(result["warnings"]), 2)

    def test_input_not_modified(self):

        original = deepcopy(self.response)

        self.assess()

        self.assertEqual(self.response, original)

    def test_missing_diagnostics(self):

        result = assess_reliability({})

        self.assertNotEqual(
            result["status"], "EVIDENCE_SUPPORTED"
        )

    def test_verification_not_performed(self):

        self.response["verification_performed"] = False

        self.assert_status("VERIFICATION_INCONCLUSIVE")

    def test_support_ratio_preserved(self):

        self.assertEqual(
            self.assess()["estimated_support_ratio"],
            1.0
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
