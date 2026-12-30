import unittest

from unittest.mock import Mock

from src.claim_verifier import (
    ClaimVerifier,
    aggregate_claim_status
)

from src.citation_validator import (
    ABSTENTION_MESSAGE
)


class TestClaimVerifier(unittest.TestCase):

    def setUp(self):

        self.nli = Mock()

        self.verifier = ClaimVerifier(
            nli_model=self.nli
        )

        self.sources = {
            "S1": {
                "chunk_id": "mock_lora_1",
                "source": "lora.pdf",
                "page": 1,
                "text": "LoRA freezes pretrained weights."
            },
            "S2": {
                "chunk_id": "mock_qlora_1",
                "source": "qlora.pdf",
                "page": 3,
                "text": "QLoRA uses 4-bit quantization."
            },
            "S3": {
                "chunk_id": "mock_qlora_2",
                "source": "qlora.pdf",
                "page": 4,
                "text": "QLoRA uses paged optimizers."
            }
        }


    def make_pair_result(
        self,
        status,
        skipped=False
    ):

        score_mapping = {
            "SUPPORTED": {
                "entailment": 0.98,
                "neutral": 0.01,
                "contradiction": 0.01
            },
            "CONFLICTING": {
                "entailment": 0.01,
                "neutral": 0.01,
                "contradiction": 0.98
            },
            "UNVERIFIED": {
                "entailment": 0.05,
                "neutral": 0.90,
                "contradiction": 0.05
            }
        }

        scores = score_mapping[status]

        return {
            "verification_status": status,

            "scores": (
                None if skipped else scores
            ),

            "predicted_label": (
                None if skipped
                else max(scores, key=scores.get)
            ),

            "token_count": (
                600 if skipped else 30
            ),

            "reason": (
                "sequence_length_exceeded"
                if skipped
                else "nli_classification"
            )
        }


    def configure_nli(self, statuses):

        results = [
            self.make_pair_result(status)
            for status in statuses
        ]

        self.nli.verify_pairs.return_value = {
            "results": results,

            "total_pairs": len(results),

            "evaluated_pairs": len(results),

            "skipped_pairs": 0,

            "inference_time_ms": 10.0,

            "total_time_ms": 12.0
        }


    def test_supported_claim(self):

        self.configure_nli(["SUPPORTED"])

        report = self.verifier.verify(
            "LoRA freezes weights [S1].",
            self.sources
        )

        self.assertEqual(
            report["overall_status"],
            "ALL_CLAIMS_SUPPORTED"
        )

        self.assertEqual(
            report["support_ratio"], 1.0
        )

        self.assertEqual(
            report["status_counts"]["SUPPORTED"], 1
        )


    def test_conflicting_claim(self):

        self.configure_nli(["CONFLICTING"])

        report = self.verifier.verify(
            "LoRA updates all weights [S1].",
            self.sources
        )

        self.assertEqual(
            report["overall_status"],
            "EVIDENCE_CONFLICTS"
        )

        self.assertEqual(
            report["claims"][0]["verification_status"],
            "CONFLICTING"
        )


    def test_unverified_claim(self):

        self.configure_nli(["UNVERIFIED"])

        report = self.verifier.verify(
            "LoRA achieves 99% accuracy [S1].",
            self.sources
        )

        self.assertEqual(
            report["overall_status"],
            "NOT_VERIFIED"
        )

        self.assertEqual(
            report["support_ratio"], 0.0
        )


    def test_uncited_claim_skips_nli(self):

        report = self.verifier.verify(
            "LoRA achieves 99% accuracy.",
            self.sources
        )

        self.nli.verify_pairs.assert_not_called()

        self.assertEqual(
            report["status_counts"]["UNCITED"], 1
        )

        self.assertEqual(
            report["total_pairs"], 0
        )


    def test_invalid_citation_skips_nli(self):

        report = self.verifier.verify(
            "LoRA freezes weights [S99].",
            self.sources
        )

        self.nli.verify_pairs.assert_not_called()

        self.assertEqual(
            report["overall_status"],
            "CITATION_ERRORS"
        )


    def test_mixed_valid_invalid_citations(self):

        report = self.verifier.verify(
            "LoRA freezes weights [S1, S99].",
            self.sources
        )

        self.nli.verify_pairs.assert_not_called()

        self.assertEqual(
            report["claims"][0]["verification_status"],
            "INVALID_CITATIONS"
        )


    def test_joint_evidence_support(self):

        self.configure_nli([
            "UNVERIFIED",
            "UNVERIFIED",
            "SUPPORTED"
        ])

        report = self.verifier.verify(
            "QLoRA uses quantization and "
            "paged optimizers [S2, S3].",
            self.sources
        )

        self.assertEqual(
            report["total_pairs"], 3
        )

        claim = report["claims"][0]

        self.assertEqual(
            claim["verification_status"],
            "SUPPORTED"
        )

        combined = claim[
            "verification_results"
        ][2]

        self.assertEqual(
            combined["evidence_type"],
            "combined"
        )

        self.assertEqual(
            combined["reference_ids"],
            ["S2", "S3"]
        )


    def test_mixed_evidence_preserved(self):

        self.configure_nli([
            "SUPPORTED",
            "CONFLICTING",
            "UNVERIFIED"
        ])

        report = self.verifier.verify(
            "QLoRA uses 4-bit storage [S2, S3].",
            self.sources
        )

        self.assertEqual(
            report["claims"][0]["verification_status"],
            "MIXED_EVIDENCE"
        )

        self.assertEqual(
            report["overall_status"],
            "EVIDENCE_CONFLICTS"
        )


    def test_combined_support_does_not_hide_conflict(self):

        self.configure_nli([
            "SUPPORTED",
            "CONFLICTING",
            "SUPPORTED"
        ])

        report = self.verifier.verify(
            "QLoRA uses 4-bit storage [S2, S3].",
            self.sources
        )

        self.assertEqual(
            report["status_counts"]["MIXED_EVIDENCE"],
            1
        )


    def test_partial_support_ratio(self):

        self.configure_nli([
            "SUPPORTED",
            "UNVERIFIED"
        ])

        report = self.verifier.verify(
            "LoRA freezes weights [S1]. "
            "QLoRA achieves 99% accuracy [S2].",
            self.sources
        )

        self.assertEqual(
            report["total_claims"], 2
        )

        self.assertEqual(
            report["support_ratio"], 0.5
        )

        self.assertEqual(
            report["overall_status"],
            "PARTIALLY_SUPPORTED"
        )


    def test_batched_inference(self):

        self.configure_nli([
            "SUPPORTED",
            "SUPPORTED"
        ])

        self.verifier.verify(
            "LoRA freezes weights [S1]. "
            "QLoRA uses quantization [S2].",
            self.sources
        )

        self.nli.verify_pairs.assert_called_once()

        pairs = (
            self.nli.verify_pairs.call_args.args[0]
        )

        self.assertEqual(len(pairs), 2)


    def test_premise_hypothesis_order(self):

        self.configure_nli(["SUPPORTED"])

        self.verifier.verify(
            "LoRA freezes weights [S1].",
            self.sources
        )

        pairs = (
            self.nli.verify_pairs.call_args.args[0]
        )

        self.assertEqual(
            pairs[0],
            (
                self.sources["S1"]["text"],
                "LoRA freezes weights."
            )
        )


    def test_combined_evidence_content(self):

        self.configure_nli([
            "UNVERIFIED",
            "UNVERIFIED",
            "SUPPORTED"
        ])

        self.verifier.verify(
            "QLoRA uses quantization and "
            "paged optimizers [S2, S3].",
            self.sources
        )

        pairs = (
            self.nli.verify_pairs.call_args.args[0]
        )

        expected = (
            self.sources["S2"]["text"]
            + "\n\n"
            + self.sources["S3"]["text"]
        )

        self.assertEqual(
            pairs[2][0], expected
        )


    def test_oversized_pair(self):

        self.nli.verify_pairs.return_value = {
            "results": [
                self.make_pair_result(
                    "UNVERIFIED",
                    skipped=True
                )
            ],

            "total_pairs": 1,

            "evaluated_pairs": 0,

            "skipped_pairs": 1,

            "inference_time_ms": 0.0,

            "total_time_ms": 1.0
        }

        report = self.verifier.verify(
            "LoRA freezes weights [S1].",
            self.sources
        )

        self.assertEqual(
            report["skipped_pairs"], 1
        )

        self.assertEqual(
            report["status_counts"]["UNVERIFIED"],
            1
        )


    def test_abstention_skips_nli(self):

        report = self.verifier.verify(
            ABSTENTION_MESSAGE,
            {}
        )

        self.nli.verify_pairs.assert_not_called()

        self.assertTrue(report["abstained"])

        self.assertEqual(
            report["overall_status"],
            "ABSTAINED"
        )

        self.assertIsNone(
            report["support_ratio"]
        )


    def test_empty_answer(self):

        report = self.verifier.verify(
            "",
            {}
        )

        self.nli.verify_pairs.assert_not_called()

        self.assertEqual(
            report["overall_status"],
            "NO_CLAIMS"
        )

        self.assertIsNone(
            report["support_ratio"]
        )


    def test_result_count_mismatch(self):

        self.configure_nli([])

        with self.assertRaises(RuntimeError):

            self.verifier.verify(
                "LoRA freezes weights [S1].",
                self.sources
            )


    def test_citation_error_priority(self):

        self.configure_nli(["CONFLICTING"])

        report = self.verifier.verify(
            "LoRA updates all weights [S1]. "
            "QLoRA achieves 99% accuracy [S99].",
            self.sources
        )

        self.assertEqual(
            report["overall_status"],
            "CITATION_ERRORS"
        )

        self.assertEqual(
            report["status_counts"]["CONFLICTING"],
            1
        )


    def test_empty_aggregation(self):

        self.assertEqual(
            aggregate_claim_status([]),
            "UNVERIFIED"
        )


    def test_status_counts_consistency(self):

        self.configure_nli([
            "SUPPORTED",
            "UNVERIFIED"
        ])

        report = self.verifier.verify(
            "LoRA freezes weights [S1]. "
            "QLoRA achieves 99% accuracy [S2]. "
            "An uncited statement.",
            self.sources
        )

        self.assertEqual(
            sum(report["status_counts"].values()),
            report["total_claims"]
        )

        self.assertAlmostEqual(
            report["support_ratio"],
            1 / 3
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
