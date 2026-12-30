import math


DEFAULT_THRESHOLD = -2.0


class RelevanceGate:

    def __init__(
        self,
        threshold=DEFAULT_THRESHOLD
    ):

        self.threshold = float(threshold)

        if not math.isfinite(self.threshold):

            raise ValueError(
                "Threshold must be finite."
            )

    def evaluate(self, retrieval):

        if "top_relevance_logit" not in retrieval:

            raise ValueError(
                "Missing top relevance logit."
            )

        top_score = retrieval[
            "top_relevance_logit"
        ]

        candidate_count = retrieval[
            "candidate_count"
        ]

        if candidate_count < 0:

            raise ValueError(
                "Invalid candidate count."
            )

        if candidate_count == 0:

            if top_score is not None:

                raise ValueError(
                    "Unexpected score for empty pool."
                )

            return {
                "accepted": False,

                "reason": "no_candidates",

                "top_score": None,

                "threshold": self.threshold,

                "candidate_count": 0,

                "score_margin": None
            }

        if top_score is None:

            raise ValueError(
                "Missing score for non-empty pool."
            )

        top_score = float(top_score)

        if not math.isfinite(top_score):

            raise ValueError(
                "Relevance score must be finite."
            )

        accepted = top_score >= self.threshold

        return {
            "accepted": accepted,

            "reason": (
                "passed_relevance_gate"
                if accepted
                else "low_relevance"
            ),

            "top_score": top_score,

            "threshold": self.threshold,

            "candidate_count": candidate_count,

            "score_margin": (
                top_score - self.threshold
            )
        }
