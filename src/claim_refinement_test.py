import unittest

from src.claim_extractor import extract_claims


class TestClaimRefinement(unittest.TestCase):

    def test_bold_bullet_heading(self):

        claims = extract_claims(
            "* **Performance:**\n"
            "* QLoRA uses quantization [S1]."
        )

        self.assertEqual(len(claims), 1)

        self.assertEqual(
            claims[0]["citation_ids"], ["S1"]
        )

    def test_bold_heading(self):

        claims = extract_claims(
            "**Memory Requirements:**\n"
            "LoRA freezes weights [S1]."
        )

        self.assertEqual(len(claims), 1)

    def test_numbered_heading(self):

        claims = extract_claims(
            "1. **Performance:**\n"
            "QLoRA reduces memory usage [S1]."
        )

        self.assertEqual(len(claims), 1)

    def test_cited_bullet_preserved(self):

        claims = extract_claims(
            "* **Memory:** QLoRA quantizes weights [S1]."
        )

        self.assertEqual(len(claims), 1)

        self.assertIn(
            "QLoRA quantizes weights",
            claims[0]["text"]
        )

    def test_citations_after_consecutive_sentences(self):

        claims = extract_claims(
            "LoRA freezes weights. [S1] "
            "QLoRA uses quantization. [S2]"
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[0]["citation_ids"], ["S1"]
        )

        self.assertEqual(
            claims[1]["citation_ids"], ["S2"]
        )

    def test_multiple_citations_after_punctuation(self):

        claims = extract_claims(
            "LoRA freezes weights. [S1] [S2] "
            "BERT uses pretraining. [S3]"
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1", "S2"]
        )

        self.assertEqual(
            claims[1]["citation_ids"],
            ["S3"]
        )

    def test_cited_then_uncited_sentence(self):

        claims = extract_claims(
            "LoRA freezes weights. [S1] "
            "Another claim has no citation."
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[1]["citation_ids"], []
        )

    def test_math_with_introduction(self):

        claims = extract_claims(
            "LoRA computes [S1]:\n"
            "$$Y = XW + XAB$$"
        )

        self.assertEqual(len(claims), 1)

        self.assertIn(
            "Y = XW + XAB",
            claims[0]["text"]
        )

        self.assertEqual(
            claims[0]["citation_ids"], ["S1"]
        )

    def test_math_with_variable_explanation(self):

        claims = extract_claims(
            "LoRA computes [S1]:\n"
            "$$Y = XW + XAB$$\n"
            "where A and B are low-rank matrices [S2]."
        )

        self.assertEqual(len(claims), 1)

        self.assertEqual(
            claims[0]["citation_ids"],
            ["S1", "S2"]
        )

        self.assertIn(
            "low-rank matrices",
            claims[0]["text"]
        )

    def test_multiline_equation(self):

        claims = extract_claims(
            "The projection is defined as [S1]:\n"
            "$$\n"
            "Y = XW + XAB\n"
            "$$"
        )

        self.assertEqual(len(claims), 1)

        self.assertIn(
            "Y = XW + XAB",
            claims[0]["text"]
        )

    def test_latex_bracket_equation(self):

        claims = extract_claims(
            "The projection is defined as [S1]:\n"
            r"\[Y = XW + XAB\]"
        )

        self.assertEqual(len(claims), 1)

        self.assertEqual(
            claims[0]["citation_ids"], ["S1"]
        )

    def test_standalone_equation_not_inheriting_citation(self):

        claims = extract_claims(
            "LoRA freezes weights [S1].\n"
            "$$Y = XW + XAB$$"
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[1]["citation_ids"], []
        )

    def test_equation_followed_by_independent_claim(self):

        claims = extract_claims(
            "LoRA computes [S1]:\n"
            "$$Y = XW + XAB$$\n"
            "BERT uses pretraining [S2]."
        )

        self.assertEqual(len(claims), 2)

        self.assertEqual(
            claims[0]["citation_ids"], ["S1"]
        )

        self.assertEqual(
            claims[1]["citation_ids"], ["S2"]
        )

    def test_inline_math_preserved(self):

        claims = extract_claims(
            r"Attention is scaled by "
            r"$1/\sqrt{d_k}$ [S1]."
        )

        self.assertEqual(len(claims), 1)

        self.assertIn(
            r"$1/\sqrt{d_k}$",
            claims[0]["text"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
