import re

from src.citation_validator import (
    ABSTENTION_MESSAGE,
    extract_citations
)


CITATION_PATTERN = re.compile(
    r"\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]"
)


ABBREVIATIONS = [
    "e.g.",
    "i.e.",
    "et al.",
    "Fig.",
    "Eq.",
    "Dr.",
    "vs."
]


def protect_periods(text):

    marker = "\ue000"

    if marker in text:

        raise ValueError(
            "Reserved segmentation marker found."
        )

    # Protect decimal numbers.

    text = re.sub(
        r"(?<=\d)\.(?=\d)",
        marker,
        text
    )

    # Protect common abbreviations.

    for abbreviation in ABBREVIATIONS:

        text = re.sub(
            re.escape(abbreviation),

            lambda match: match.group(0).replace(
                ".", marker
            ),

            text,

            flags=re.IGNORECASE
        )

    return text


def split_sentences(text):

    protected = protect_periods(text)

    sentences = re.split(
        r"(?<=[.!?])\s+",
        protected
    )

    return [
        sentence.replace("\ue000", ".").strip()

        for sentence in sentences

        if sentence.strip()
    ]


def clean_markdown(text):

    text = re.sub(
        r"^\s*#{1,6}\s+",
        "",
        text
    )

    text = re.sub(
        r"^\s*[-*+]\s+",
        "",
        text
    )

    text = re.sub(
        r"^\s*\d+[.)]\s+",
        "",
        text
    )

    text = text.replace("**", "")

    text = text.replace("__", "")

    return text.strip()



def normalize_citation_placement(text):

    citation = CITATION_PATTERN.pattern

    pattern = (
        r"([.!?])[ \t]*"
        r"(" + citation
        + r"(?:[ \t]*" + citation + r")*)"
    )

    return re.sub(
        pattern,
        lambda match: (
            " " + match.group(2).strip()
            + match.group(1)
        ),
        text
    )


def is_heading(text):

    text = text.strip()

    if extract_citations(text):

        return False

    if re.match(r"^#{1,6}\s+", text):

        return True

    cleaned = clean_markdown(text)

    if (
        cleaned.endswith(":")
        and len(cleaned.split()) <= 20
    ):

        return True

    return False


def is_math_block_start(text):

    text = text.strip()

    return (
        text.startswith("$$")
        or text.startswith(r"\[")
    )


def is_math_block_complete(text):

    text = text.strip()

    if text.startswith("$$"):

        return text.count("$$") >= 2

    if text.startswith(r"\["):

        return r"\]" in text[2:]

    return False


def is_math_introduction(text):

    cleaned = clean_markdown(text)

    without_citations = CITATION_PATTERN.sub(
        "",
        cleaned
    ).strip()

    return without_citations.endswith(":")


def prepare_claim_blocks(answer):

    lines = answer.splitlines()

    blocks = []

    index = 0

    while index < len(lines):

        line = lines[index].strip()

        if not line:

            index += 1
            continue

        next_index = index + 1

        # Group an explicitly introduced equation
        # with its preceding explanatory text.

        if (
            is_math_introduction(line)
            and next_index < len(lines)
            and is_math_block_start(lines[next_index])
        ):

            parts = [clean_markdown(line)]

            index = next_index

            equation = lines[index].strip()

            index += 1

            while (
                not is_math_block_complete(equation)
                and index < len(lines)
            ):

                equation += "\n" + lines[index].strip()

                index += 1

            parts.append(equation)

            # Include an immediately following
            # mathematical variable explanation.

            if index < len(lines):

                continuation = lines[index].strip()

                if re.match(
                    r"^(where|with)\b",
                    continuation,
                    flags=re.IGNORECASE
                ):

                    parts.append(continuation)

                    index += 1

            blocks.append({
                "text": " ".join(parts),
                "mathematical": True
            })

            continue

        # Preserve standalone mathematical blocks.
        # Do not inherit citations from unrelated text.

        if is_math_block_start(line):

            equation = line

            index += 1

            while (
                not is_math_block_complete(equation)
                and index < len(lines)
            ):

                equation += "\n" + lines[index].strip()

                index += 1

            blocks.append({
                "text": equation,
                "mathematical": True
            })

            continue

        if not is_heading(line):

            cleaned = clean_markdown(line)

            if cleaned:

                blocks.append({
                    "text": cleaned,
                    "mathematical": False
                })

        index += 1

    return blocks


def extract_claims(answer):

    if not isinstance(answer, str):

        raise TypeError(
            "Answer must be a string."
        )

    answer = answer.strip()

    if not answer:

        return []

    normalized = " ".join(
        answer.split()
    ).casefold()

    abstention = " ".join(
        ABSTENTION_MESSAGE.split()
    ).casefold()

    if normalized == abstention:

        return []


    answer = normalize_citation_placement(answer)

    claims = []

    for block in prepare_claim_blocks(answer):

        if block["mathematical"]:

            sentences = [block["text"]]

        else:

            sentences = split_sentences(block["text"])

        for sentence in sentences:

            citation_ids = extract_citations(
                sentence
            )

            claim_text = CITATION_PATTERN.sub(
                "",
                sentence
            )

            claim_text = re.sub(
                r"\s+",
                " ",
                claim_text
            ).strip()

            claim_text = re.sub(
                r"\s+([.,;:!?])",
                r"\1",
                claim_text
            )

            if not re.search(
                r"\w",
                claim_text
            ):

                continue

            claims.append({
                "claim_id": (
                    f"C{len(claims) + 1}"
                ),

                "text": claim_text,

                "original_text": sentence,

                "citation_ids": citation_ids,

                "has_citations": bool(
                    citation_ids
                )
            })

    return claims


def associate_evidence(claims, sources):

    associated = []

    for claim in claims:

        item = dict(claim)

        valid_ids = []

        invalid_ids = []

        evidence = []

        for reference_id in claim["citation_ids"]:

            if reference_id not in sources:

                invalid_ids.append(
                    reference_id
                )

                continue

            source = sources[reference_id]

            valid_ids.append(reference_id)

            evidence.append({
                "reference_id": reference_id,

                "chunk_id": source["chunk_id"],

                "source": source["source"],

                "page": source["page"],

                "text": source["text"]
            })

        item["valid_citation_ids"] = valid_ids

        item["invalid_citation_ids"] = invalid_ids

        item["evidence"] = evidence

        if invalid_ids:

            status = "INVALID_CITATIONS"

        elif not valid_ids:

            status = "UNCITED"

        else:

            status = "READY_FOR_VERIFICATION"

        item["citation_status"] = status

        associated.append(item)

    return associated


if __name__ == "__main__":

    answer = (
        "LoRA freezes pretrained weights [S1]. "
        "It introduces low-rank matrices [S2].\n"
        "- QLoRA uses 4-bit quantization [S3, S4].\n"
        "- LoRA achieves 99% ImageNet accuracy.\n"
        "- BERT was trained on an RTX 5090 [S99].\n"
        "- The Transformer achieved a BLEU score "
        "of 41.0 [S5]."
    )

    sources = {
        "S1": {
            "chunk_id": "lora_p1_c0",
            "source": "lora.pdf",
            "page": 1,
            "text": "LoRA freezes pretrained weights."
        },
        "S2": {
            "chunk_id": "lora_p2_c0",
            "source": "lora.pdf",
            "page": 2,
            "text": "LoRA uses low-rank matrices."
        },
        "S3": {
            "chunk_id": "qlora_p1_c0",
            "source": "qlora.pdf",
            "page": 1,
            "text": "QLoRA uses 4-bit quantization."
        },
        "S4": {
            "chunk_id": "qlora_p3_c0",
            "source": "qlora.pdf",
            "page": 3,
            "text": "QLoRA quantizes base model weights."
        },
        "S5": {
            "chunk_id": "transformer_p1_c0",
            "source": "transformer.pdf",
            "page": 1,
            "text": "The reported BLEU score was 41.0."
        }
    }

    claims = extract_claims(answer)

    claims = associate_evidence(
        claims,
        sources
    )

    print("\n--- CLAIM EXTRACTION ---")

    for claim in claims:

        print(
            f"\n--- {claim['claim_id']} ---"
        )

        print("Claim:", claim["text"])

        print(
            "Citations:",
            claim["citation_ids"]
        )

        print(
            "Valid citations:",
            claim["valid_citation_ids"]
        )

        print(
            "Invalid citations:",
            claim["invalid_citation_ids"]
        )

        print(
            "Citation status:",
            claim["citation_status"]
        )

        print(
            "Evidence passages:",
            len(claim["evidence"])
        )

        for evidence in claim["evidence"]:

            print(
                f"  [{evidence['reference_id']}] "
                f"{evidence['source']} | "
                f"Page {evidence['page']}"
            )

    print("\n--- SUMMARY ---")

    print("Total claims:", len(claims))

    for status in [
        "READY_FOR_VERIFICATION",
        "UNCITED",
        "INVALID_CITATIONS"
    ]:

        count = sum(
            claim["citation_status"] == status
            for claim in claims
        )

        print(f"{status}: {count}")

    print("Neural model inference: 0")

    print("Gemini API requests: 0")
