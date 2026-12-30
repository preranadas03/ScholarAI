import re


ABSTENTION_MESSAGE = (
    "The provided research papers do not contain "
    "sufficient information to answer this question."
)


def extract_citations(answer):

    citation_groups = re.findall(
        r"\[([^\[\]]+)\]",
        answer
    )

    cited_ids = []

    for group in citation_groups:

        if re.fullmatch(
            r"\s*S\d+(?:\s*[,;]\s*S\d+)*\s*",
            group
        ):

            references = re.findall(
                r"S\d+",
                group
            )

            cited_ids.extend(references)

    return list(dict.fromkeys(cited_ids))


def validate_citations(answer, sources):

    cited_ids = extract_citations(answer)

    valid_ids = [
        ref for ref in cited_ids
        if ref in sources
    ]

    invalid_ids = [
        ref for ref in cited_ids
        if ref not in sources
    ]

    resolved_sources = [
        sources[ref]
        for ref in valid_ids
    ]

    abstained = (
        " ".join(answer.split()).casefold()
        == ABSTENTION_MESSAGE.casefold()
    )

    if invalid_ids:
        status = "INVALID_CITATIONS"

    elif abstained:
        status = "ABSTAINED"

    elif not valid_ids:
        status = "MISSING_CITATIONS"

    else:
        status = "VALID_REFERENCE_IDS"

    return {
        "cited_ids": cited_ids,
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "resolved_sources": resolved_sources,
        "abstained": abstained,
        "status": status
    }


def test_citations():

    sources = {
        f"S{i}": {"reference_id": f"S{i}"}
        for i in range(1, 6)
    }

    test_cases = [
        ("Answer [S1]", ["S1"],
         "VALID_REFERENCE_IDS"),

        ("Answer [S2, S4]", ["S2", "S4"],
         "VALID_REFERENCE_IDS"),

        ("Answer [S1][S3]", ["S1", "S3"],
         "VALID_REFERENCE_IDS"),

        ("Answer [S1; S2]", ["S1", "S2"],
         "VALID_REFERENCE_IDS"),

        ("Answer [S1, S1, S2]", ["S1", "S2"],
         "VALID_REFERENCE_IDS"),

        ("Answer [S2, S9]", ["S2", "S9"],
         "INVALID_CITATIONS"),

        ("Answer [S99]", ["S99"],
         "INVALID_CITATIONS"),

        ("Answer without evidence", [],
         "MISSING_CITATIONS"),

        (ABSTENTION_MESSAGE, [],
         "ABSTAINED"),

        ("LoRA [S2]. Freezing [S2, S4]. "
         "Reduction [S1].",
         ["S2", "S4", "S1"],
         "VALID_REFERENCE_IDS")
    ]

    passed = 0

    print("--- CITATION VALIDATION TESTS ---")

    for index, (answer, expected_ids,
                expected_status) in enumerate(
                    test_cases, start=1
                ):

        result = validate_citations(
            answer, sources
        )

        success = (
            result["cited_ids"] == expected_ids
            and result["status"] == expected_status
        )

        if success:
            passed += 1

        print(
            f"Test {index}: "
            f"{'PASS' if success else 'FAIL'}"
        )

        print("  References:", result["cited_ids"])
        print("  Status:", result["status"])

    print(f"\nTests passed: {passed}/{len(test_cases)}")

    if passed != len(test_cases):
        raise AssertionError(
            "Citation validation tests failed."
        )

    print("All citation validation tests passed.")


if __name__ == "__main__":
    test_citations()
