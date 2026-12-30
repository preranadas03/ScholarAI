def assess_reliability(response):

    citation = response.get("citation_validation") or {}

    report = response.get("semantic_verification") or {}

    warnings = []

    citation_status = citation.get("status")

    semantic_status = report.get("overall_status")

    verification_error = response.get("verification_error")

    incomplete = (
        response.get("llm_called", False)
        and response.get("finish_reason") not in (
            "STOP",
            "FinishReason.STOP"
        )
    )

    if incomplete:
        warnings.append(
            "The generated answer may be incomplete."
        )

    if citation_status in (
        "INVALID_CITATIONS",
        "MISSING_CITATIONS"
    ):
        warnings.append(
            "Missing or invalid citation references detected."
        )

    if semantic_status == "CITATION_ERRORS":
        warnings.append(
            "Claim-level citation issues detected."
        )

    if semantic_status == "EVIDENCE_CONFLICTS":
        warnings.append(
            "Potentially contradictory evidence detected."
        )

    if verification_error is not None:
        warnings.append(
            "Automatic semantic verification could not be completed."
        )

    if citation.get("abstained", False):

        status = "INSUFFICIENT_INFORMATION"

        message = (
            "The available evidence was judged insufficient "
            "to answer the question."
        )

    elif (
        citation_status in (
            "INVALID_CITATIONS",
            "MISSING_CITATIONS"
        )
        or semantic_status == "CITATION_ERRORS"
    ):

        status = "CITATION_ISSUES"

        message = (
            "The answer contains citation issues. "
            "Review the original research passages."
        )

    elif semantic_status == "EVIDENCE_CONFLICTS":

        status = "POTENTIAL_EVIDENCE_CONFLICT"

        message = (
            "The verifier detected potentially conflicting "
            "evidence. Manual review is recommended."
        )

    elif incomplete:

        status = "INCOMPLETE_GENERATION"

        message = (
            "The answer may have been truncated."
        )

    elif verification_error is not None:

        status = "VERIFICATION_UNAVAILABLE"

        message = (
            "The answer is available, but semantic "
            "verification could not be completed."
        )

    elif not response.get("verification_enabled", False):

        status = "VERIFICATION_DISABLED"

        message = (
            "Semantic verification was not enabled."
        )

    elif not response.get("verification_performed", False):

        status = "VERIFICATION_INCONCLUSIVE"

        message = (
            "Semantic verification was not performed."
        )

    elif (
        semantic_status == "ALL_CLAIMS_SUPPORTED"
        and report.get("total_claims", 0) > 0
        and report.get("support_ratio") == 1.0
        and citation_status == "VALID_REFERENCE_IDS"
    ):

        status = "EVIDENCE_SUPPORTED"

        message = (
            "All extracted claims were assessed as supported "
            "by their cited evidence."
        )

    elif semantic_status == "PARTIALLY_SUPPORTED":

        status = "PARTIALLY_SUPPORTED"

        message = (
            "Some extracted claims were supported, "
            "while others remain unverified."
        )

    else:

        status = "VERIFICATION_INCONCLUSIVE"

        message = (
            "The verifier could not establish sufficient "
            "support for the extracted claims."
        )

    return {
        "status": status,
        "message": message,
        "warnings": warnings,
        "citation_status": citation_status,
        "semantic_status": semantic_status,
        "verification_performed": response.get(
            "verification_performed", False
        ),
        "total_claims": report.get("total_claims", 0),
        "estimated_support_ratio": report.get(
            "support_ratio"
        ),
        "abstention_stage": response.get(
            "abstention_stage"
        ),
        "advisory": (
            "Automated evidence assessment is not "
            "a guarantee of factual correctness."
        )
    }


def display_reliability(assessment):

    print("\n--- ANSWER RELIABILITY ---")

    print("Status:", assessment["status"])

    print(assessment["message"])

    print(
        "Extracted claims:",
        assessment["total_claims"]
    )

    ratio = assessment["estimated_support_ratio"]

    if ratio is not None:

        print(
            f"Estimated claim support ratio: {ratio:.2%}"
        )

    for warning in assessment["warnings"]:

        print("WARNING:", warning)

    print("Note:", assessment["advisory"])
