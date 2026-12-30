import json
import unittest

from src.relevance_gate import RelevanceGate

from src.evaluate_retrieval import EVALUATION_DIR


class TestRelevanceGate(unittest.TestCase):

    def setUp(self):

        self.gate = RelevanceGate()

    def make_retrieval(self, score, count=30):

        return {
            "top_relevance_logit": score,

            "candidate_count": count
        }

    def test_high_relevance(self):

        result = self.gate.evaluate(
            self.make_retrieval(8.6873)
        )

        self.assertTrue(result["accepted"])

    def test_negative_but_acceptable_score(self):

        result = self.gate.evaluate(
            self.make_retrieval(-0.9881)
        )

        self.assertTrue(result["accepted"])

    def test_low_relevance(self):

        result = self.gate.evaluate(
            self.make_retrieval(-11.0162)
        )

        self.assertFalse(result["accepted"])

        self.assertEqual(
            result["reason"],
            "low_relevance"
        )

    def test_exact_threshold(self):

        result = self.gate.evaluate(
            self.make_retrieval(-2.0)
        )

        self.assertTrue(result["accepted"])

        self.assertEqual(
            result["score_margin"],
            0.0
        )

    def test_below_threshold(self):

        result = self.gate.evaluate(
            self.make_retrieval(-2.0001)
        )

        self.assertFalse(result["accepted"])

    def test_empty_candidates(self):

        result = self.gate.evaluate(
            self.make_retrieval(None, 0)
        )

        self.assertFalse(result["accepted"])

        self.assertEqual(
            result["reason"],
            "no_candidates"
        )

    def test_nan_score(self):

        with self.assertRaises(ValueError):

            self.gate.evaluate(
                self.make_retrieval(float("nan"))
            )

    def test_infinite_score(self):

        with self.assertRaises(ValueError):

            self.gate.evaluate(
                self.make_retrieval(float("inf"))
            )

    def test_missing_score(self):

        with self.assertRaises(ValueError):

            self.gate.evaluate({
                "candidate_count": 30
            })

    def test_invalid_threshold(self):

        with self.assertRaises(ValueError):

            RelevanceGate(
                threshold=float("nan")
            )

    def test_custom_threshold(self):

        gate = RelevanceGate(threshold=0.0)

        result = gate.evaluate(
            self.make_retrieval(-0.5)
        )

        self.assertFalse(result["accepted"])

    def test_inconsistent_candidate_pool(self):

        with self.assertRaises(ValueError):

            self.gate.evaluate(
                self.make_retrieval(None, 30)
            )

    def test_calibration_regression(self):

        path = (
            EVALUATION_DIR
            / "abstention_experiment.json"
        )

        with open(
            path,
            encoding="utf-8"
        ) as file:

            records = json.load(file)["records"]

        tp = fp = tn = fn = 0

        for item in records:

            result = self.gate.evaluate(
                self.make_retrieval(
                    item["top_score"]
                )
            )

            accepted = result["accepted"]

            actual = item["answerable"]

            if accepted and actual:

                tp += 1

            elif accepted:

                fp += 1

            elif actual:

                fn += 1

            else:

                tn += 1

        self.assertEqual(len(records), 49)

        self.assertEqual(tp, 29)

        self.assertEqual(fp, 5)

        self.assertEqual(tn, 15)

        self.assertEqual(fn, 0)

        print("\n--- CALIBRATION REGRESSION ---")

        print("True positives:", tp)

        print("False positives:", fp)

        print("True negatives:", tn)

        print("False negatives:", fn)

        print(
            "Potential API calls avoided:",
            tn + fn
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
