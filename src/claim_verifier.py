import time

from collections import Counter

from src.claim_extractor import (
    extract_claims,
    associate_evidence
)

from src.citation_validator import (
    ABSTENTION_MESSAGE
)

from src.nli_model import NLIModel


VERIFICATION_STATUSES = [
    "SUPPORTED",
    "UNVERIFIED",
    "CONFLICTING",
    "MIXED_EVIDENCE",
    "UNCITED",
    "INVALID_CITATIONS"
]


def aggregate_claim_status(pair_results):

    statuses = {
        result["verification_status"]
        for result in pair_results
    }

    has_support = "SUPPORTED" in statuses

    has_conflict = "CONFLICTING" in statuses

    if has_support and has_conflict:

        return "MIXED_EVIDENCE"

    if has_conflict:

        return "CONFLICTING"

    if has_support:

        return "SUPPORTED"

    return "UNVERIFIED"


class ClaimVerifier:

    def __init__(self, nli_model=None):

        self.nli = (
            nli_model
            if nli_model is not None
            else NLIModel()
        )


    def verify(self, answer, sources):

        start = time.perf_counter()

        claims = extract_claims(answer)

        claims = associate_evidence(
            claims,
            sources
        )

        pairs = []

        pair_metadata = []

        for claim in claims:

            claim["verification_results"] = []

            claim["verification_status"] = None

            citation_status = claim[
                "citation_status"
            ]

            if citation_status != (
                "READY_FOR_VERIFICATION"
            ):

                claim["verification_status"] = (
                    citation_status
                )

                continue

            evidence = claim["evidence"]

            # Evaluate individual cited passages.

            for passage in evidence:

                pairs.append((
                    passage["text"],
                    claim["text"]
                ))

                pair_metadata.append({
                    "claim_id": claim["claim_id"],

                    "evidence_type": "individual",

                    "reference_ids": [
                        passage["reference_id"]
                    ]
                })

            # Evaluate combined evidence when
            # multiple citations are available.

            if len(evidence) > 1:

                combined_text = "\n\n".join(
                    passage["text"]
                    for passage in evidence
                )

                pairs.append((
                    combined_text,
                    claim["text"]
                ))

                pair_metadata.append({
                    "claim_id": claim["claim_id"],

                    "evidence_type": "combined",

                    "reference_ids": [
                        passage["reference_id"]
                        for passage in evidence
                    ]
                })

        inference_time = 0.0

        evaluated_pairs = 0

        skipped_pairs = 0

        claims_by_id = {
            claim["claim_id"]: claim
            for claim in claims
        }

        # Execute one batched verification request.

        if pairs:

            nli_response = self.nli.verify_pairs(
                pairs
            )

            nli_results = nli_response["results"]

            if len(nli_results) != len(pairs):

                raise RuntimeError(
                    "NLI result count mismatch."
                )

            inference_time = nli_response[
                "inference_time_ms"
            ]

            evaluated_pairs = nli_response[
                "evaluated_pairs"
            ]

            skipped_pairs = nli_response[
                "skipped_pairs"
            ]

            for metadata, result in zip(
                pair_metadata,
                nli_results
            ):

                record = {
                    **metadata,

                    "scores": result["scores"],

                    "predicted_label": (
                        result["predicted_label"]
                    ),

                    "verification_status": (
                        result["verification_status"]
                    ),

                    "token_count": (
                        result["token_count"]
                    ),

                    "reason": result["reason"]
                }

                claim_id = metadata["claim_id"]

                claims_by_id[claim_id][
                    "verification_results"
                ].append(record)

        # Aggregate evidence-level predictions
        # into claim-level statuses.

        for claim in claims:

            if claim["verification_status"] is None:

                claim["verification_status"] = (
                    aggregate_claim_status(
                        claim["verification_results"]
                    )
                )

        counts = Counter(
            claim["verification_status"]
            for claim in claims
        )

        status_counts = {
            status: counts.get(status, 0)
            for status in VERIFICATION_STATUSES
        }

        total_claims = len(claims)

        supported_claims = status_counts[
            "SUPPORTED"
        ]

        support_ratio = (
            supported_claims / total_claims
            if total_claims
            else None
        )

        normalized_answer = " ".join(
            answer.split()
        ).casefold()

        normalized_abstention = " ".join(
            ABSTENTION_MESSAGE.split()
        ).casefold()

        abstained = (
            normalized_answer
            == normalized_abstention
        )

        if abstained:

            overall_status = "ABSTAINED"

        elif not total_claims:

            overall_status = "NO_CLAIMS"

        elif status_counts["INVALID_CITATIONS"]:

            overall_status = "CITATION_ERRORS"

        elif (
            status_counts["CONFLICTING"]
            or status_counts["MIXED_EVIDENCE"]
        ):

            overall_status = "EVIDENCE_CONFLICTS"

        elif supported_claims == total_claims:

            overall_status = "ALL_CLAIMS_SUPPORTED"

        elif supported_claims:

            overall_status = "PARTIALLY_SUPPORTED"

        else:

            overall_status = "NOT_VERIFIED"

        total_time = (
            time.perf_counter() - start
        ) * 1000

        return {
            "overall_status": overall_status,

            "abstained": abstained,

            "total_claims": total_claims,

            "status_counts": status_counts,

            "support_ratio": support_ratio,

            "claims": claims,

            "total_pairs": len(pairs),

            "evaluated_pairs": evaluated_pairs,

            "skipped_pairs": skipped_pairs,

            "inference_time_ms": inference_time,

            "total_verification_time_ms": total_time
        }


def display_verification(report):

    print("\n--- CLAIM VERIFICATION REPORT ---")

    for claim in report["claims"]:

        print(f"\n--- {claim['claim_id']} ---")

        print("Claim:", claim["text"])

        print("Citations:", claim["citation_ids"])

        print(
            "Citation status:",
            claim["citation_status"]
        )

        print(
            "Verification status:",
            claim["verification_status"]
        )

        for result in claim[
            "verification_results"
        ]:

            print(
                "\n  Evidence:",
                result["reference_ids"]
            )

            print(
                "  Evidence type:",
                result["evidence_type"]
            )

            print(
                "  NLI status:",
                result["verification_status"]
            )

            print(
                "  Token count:",
                result["token_count"]
            )

            if result["scores"]:

                for label, score in (
                    result["scores"].items()
                ):

                    print(
                        f"  {label}: {score:.4f}"
                    )

            else:

                print(
                    "  Reason:",
                    result["reason"]
                )

    print("\n--- VERIFICATION SUMMARY ---")

    print(
        "Overall status:",
        report["overall_status"]
    )

    print(
        "Total claims:",
        report["total_claims"]
    )

    for status, count in (
        report["status_counts"].items()
    ):

        print(f"{status}: {count}")

    ratio = report["support_ratio"]

    print(
        "Claim support ratio:",
        f"{ratio:.2%}"
        if ratio is not None
        else "N/A"
    )

    print(
        "Total evidence-claim pairs:",
        report["total_pairs"]
    )

    print(
        "Evaluated pairs:",
        report["evaluated_pairs"]
    )

    print(
        "Skipped pairs:",
        report["skipped_pairs"]
    )

    print(
        f"NLI inference time: "
        f"{report['inference_time_ms']:.3f} ms"
    )

    print(
        f"Total verification time: "
        f"{report['total_verification_time_ms']:.3f} ms"
    )

    print(
        "Note: NLI predictions are advisory "
        "and do not establish factual certainty."
    )


if __name__ == "__main__":

    answer = (
        "LoRA freezes pretrained weights [S1].\n"

        "LoRA updates all pretrained weights [S1].\n"

        "LoRA achieves 99 percent accuracy "
        "on ImageNet [S1].\n"

        "QLoRA uses 4-bit quantization and "
        "paged optimizers [S2, S3].\n"

        "BERT was trained on an RTX 5090.\n"

        "The Transformer achieved a BLEU "
        "score of 41.0 [S99].\n"

        "QLoRA uses 4-bit storage [S2, S4]."
    )

    sources = {
        "S1": {
            "chunk_id": "mock_lora_1",

            "source": "lora.pdf",

            "page": 1,

            "text": (
                "LoRA freezes pretrained model "
                "weights and trains low-rank matrices."
            )
        },

        "S2": {
            "chunk_id": "mock_qlora_1",

            "source": "qlora.pdf",

            "page": 3,

            "text": (
                "QLoRA uses a 4-bit storage data type "
                "for pretrained model weights."
            )
        },

        "S3": {
            "chunk_id": "mock_qlora_2",

            "source": "qlora.pdf",

            "page": 4,

            "text": (
                "QLoRA uses paged optimizers "
                "to manage memory spikes."
            )
        },

        "S4": {
            "chunk_id": "mock_conflicting_1",

            "source": "synthetic_conflict.pdf",

            "page": 1,

            "text": (
                "QLoRA uses an 8-bit storage data type "
                "instead of 4-bit storage."
            )
        }
    }

    print("\n--- SYNTHETIC VERIFICATION EXPERIMENT ---")

    verifier = ClaimVerifier()

    # Warm up the NLI model.

    verifier.nli.verify_pairs([
        (
            "LoRA freezes pretrained weights.",
            "LoRA keeps pretrained weights frozen."
        )
    ])

    report = verifier.verify(
        answer,
        sources
    )

    display_verification(report)

    print("\nGemini API requests: 0")
