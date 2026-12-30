import unittest

from src.claim_extractor import (
    extract_claims,
    associate_evidence
)

from src.citation_validator import (
    ABSTENTION_MESSAGE
)


class TestClaimExtractor(unittest.TestCase):

    def setUp(self):

        self.sources = {
            "S1": {
                "chunk_id": "lora_p1_c0",
                "source": "lora.pdf",
                "page": 1,
                "text": "LoRA freezes pretrained weights."
            },
            "S2": {
                "chunk_id": "qlora_p1_c0",
                "source": "qlora.pdf",
                "page": 1,
                "text": "QLoRA uses 4-bit quantization."
            }
        }

    def test_single_claim(self):

        claims = extract_claims(
            "LoRA freezes weights [S1]."
        )

        self.assertEqual(len(claims), 1)

        self.assertEqual(
            claims[0]["text"],
            "LoRA freezes weights."
        )

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1"]
        )

    def test_multiple_sentences(self):

        claims = extract_claims(
            "LoRA freezes weights [S1]. "
            "QLoRA uses quantization [S2]."
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1"]
        )

        self.assertEqual(
            claims[1]["citation_ids"],
            ["S2"]
        )

    def test_grouped_citations(self):

        claims = extract_claims(
            "Both methods reduce memory requirements "
            "[S1, S2]."
        )

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1", "S2"]
        )

    def test_semicolon_citations(self):

        claims = extract_claims(
            "Both methods are efficient [S1; S2]."
        )

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1", "S2"]
        )

    def test_duplicate_citations(self):

        claims = extract_claims(
            "LoRA freezes weights [S1] [S1]."
        )

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1"]
        )

    def test_decimal_preservation(self):

        claims = extract_claims(
            "The reported BLEU score was 41.0 [S1]."
        )

        self.assertEqual(len(claims), 1)

        self.assertIn(
            "41.0",
            claims[0]["text"]
        )

    def test_abbreviation_preservation(self):

        claims = extract_claims(
            "Several models, e.g. BERT, use "
            "pretraining [S1]."
        )

        self.assertEqual(len(claims), 1)

        self.assertIn(
            "e.g.",
            claims[0]["text"]
        )

    def test_markdown_bullets(self):

        claims = extract_claims(
            "- **LoRA** freezes weights [S1].\n"
            "- **QLoRA** uses quantization [S2]."
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[0]["text"],
            "LoRA freezes weights."
        )

    def test_numbered_list(self):

        claims = extract_claims(
            "1. LoRA freezes weights [S1].\n"
            "2. QLoRA uses quantization [S2]."
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[1]["text"],
            "QLoRA uses quantization."
        )

    def test_markdown_headings(self):

        claims = extract_claims(
            "## Main findings\n"
            "LoRA freezes weights [S1]."
        )

        self.assertEqual(len(claims), 1)

    def test_citation_after_punctuation(self):

        claims = extract_claims(
            "LoRA freezes weights. [S1]"
        )

        self.assertEqual(len(claims), 1)

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1"]
        )

    def test_uncited_claim(self):

        claims = extract_claims(
            "LoRA achieves 99% ImageNet accuracy."
        )

        associated = associate_evidence(
            claims,
            self.sources
        )

        self.assertEqual(
            associated[0]["citation_status"],
            "UNCITED"
        )

        self.assertEqual(
            associated[0]["evidence"],
            []
        )

    def test_invalid_citation(self):

        claims = extract_claims(
            "LoRA achieves 99% accuracy [S99]."
        )

        associated = associate_evidence(
            claims,
            self.sources
        )

        self.assertEqual(
            associated[0]["citation_status"],
            "INVALID_CITATIONS"
        )

        self.assertEqual(
            associated[0]["invalid_citation_ids"],
            ["S99"]
        )

    def test_mixed_valid_invalid_citations(self):

        claims = extract_claims(
            "LoRA freezes weights [S1, S99]."
        )

        associated = associate_evidence(
            claims,
            self.sources
        )

        self.assertEqual(
            associated[0]["valid_citation_ids"],
            ["S1"]
        )

        self.assertEqual(
            associated[0]["invalid_citation_ids"],
            ["S99"]
        )

        self.assertEqual(
            associated[0]["citation_status"],
            "INVALID_CITATIONS"
        )

    def test_multiple_evidence_association(self):

        claims = extract_claims(
            "LoRA and QLoRA use efficient "
            "adaptation methods [S1, S2]."
        )

        associated = associate_evidence(
            claims,
            self.sources
        )

        self.assertEqual(
            len(associated[0]["evidence"]),
            2
        )

        self.assertEqual(
            associated[0]["citation_status"],
            "READY_FOR_VERIFICATION"
        )

    def test_exact_abstention(self):

        claims = extract_claims(
            ABSTENTION_MESSAGE
        )

        self.assertEqual(claims, [])

    def test_empty_answer(self):

        self.assertEqual(
            extract_claims(""),
            []
        )

        self.assertEqual(
            extract_claims("   "),
            []
        )

    def test_invalid_input_type(self):

        with self.assertRaises(TypeError):

            extract_claims(None)

    def test_association_does_not_modify_input(self):

        claims = extract_claims(
            "LoRA freezes weights [S1]."
        )

        associate_evidence(
            claims,
            self.sources
        )

        self.assertNotIn(
            "evidence",
            claims[0]
        )

        self.assertNotIn(
            "citation_status",
            claims[0]
        )

    def test_unique_claim_ids(self):

        claims = extract_claims(
            "LoRA freezes weights [S1]. "
            "QLoRA uses quantization [S2]. "
            "Another statement."
        )

        self.assertEqual(
            [claim["claim_id"] for claim in claims],
            ["C1", "C2", "C3"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
