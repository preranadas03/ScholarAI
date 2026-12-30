import json
import time

from pathlib import Path
from collections import Counter
from copy import deepcopy

from src.claim_verifier import ClaimVerifier
from src.answer_reliability import assess_reliability


BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "data" / "evaluation"

INPUT_FILE = EVALUATION_DIR / "live_verification_experiment.json"

OUTPUT_FILE = EVALUATION_DIR / "reliability_replay.json"


def summarize(reports):

    counts = Counter()

    for report in reports:

        if report:

            counts.update(
                report.get("status_counts", {})
            )

    total = sum(counts.values())

    supported = counts.get("SUPPORTED", 0)

    return {
        "total_claims": total,
        "status_counts": dict(counts),
        "support_ratio": (
            supported / total if total else None
        )
    }


def main():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(INPUT_FILE)

    experiment = json.loads(
        INPUT_FILE.read_text(encoding="utf-8-sig")
    )

    records = experiment["records"]

    verifier = None

    old_reports = []

    new_reports = []

    replay_records = []

    reliability_counts = Counter()

    verification_times = []

    failed_records = 0

    start = time.perf_counter()

    print("\n--- OFFLINE RELIABILITY REPLAY ---")

    print("Cached questions:", len(records))

    print("Gemini API requests: 0")

    for record in records:

        original = record.get("response")

        if not original:

            failed_records += 1

            continue

        response = deepcopy(original)

        old_report = original.get(
            "semantic_verification"
        )

        old_reports.append(old_report)

        response["verification_error"] = None

        response["verification_enabled"] = True

        response["verification_performed"] = False

        response["semantic_verification"] = None

        response["verification_skip_reason"] = None

        abstained = response[
            "citation_validation"
        ]["abstained"]

        elapsed_ms = 0.0

        model_load_ms = 0.0

        print("\n" + "=" * 65)

        print(
            record["id"],
            record["question"]
        )

        if abstained:

            response["verification_skip_reason"] = (
                "abstained"
            )

            print("Abstention preserved.")

        elif not response["answer"].strip():

            response["verification_skip_reason"] = (
                "empty_answer"
            )

        else:

            stage = "initialization"

            try:

                if verifier is None:

                    load_start = time.perf_counter()

                    verifier = ClaimVerifier()

                    model_load_ms = (
                        time.perf_counter() - load_start
                    ) * 1000

                stage = "inference"

                verify_start = time.perf_counter()

                report = verifier.verify(
                    response["answer"],
                    response["evidence_sources"]
                )

                elapsed_ms = (
                    time.perf_counter() - verify_start
                ) * 1000

                response["semantic_verification"] = report

                response["verification_performed"] = True

                verification_times.append(elapsed_ms)

            except Exception as error:

                failed_records += 1

                response["verification_skip_reason"] = (
                    "verification_failed"
                )

                response["verification_error"] = {
                    "stage": stage,
                    "error_type": type(error).__name__,
                    "message": (
                        "Semantic verification could "
                        "not be completed."
                    )
                }

                verifier = None

        new_report = response["semantic_verification"]

        new_reports.append(new_report)

        reliability = assess_reliability(response)

        response["reliability"] = reliability

        reliability_counts[reliability["status"]] += 1

        old_claims = (
            old_report.get("total_claims", 0)
            if old_report else 0
        )

        new_claims = (
            new_report.get("total_claims", 0)
            if new_report else 0
        )

        print("Previous extracted claims:", old_claims)

        print("Refined extracted claims:", new_claims)

        print(
            "Previous claim statuses:",
            old_report.get("status_counts")
            if old_report else None
        )

        print(
            "Refined claim statuses:",
            new_report.get("status_counts")
            if new_report else None
        )

        print(
            "Reliability status:",
            reliability["status"]
        )

        print(
            f"Verification time: {elapsed_ms:.3f} ms"
        )

        print(
            f"Model loading time: {model_load_ms:.3f} ms"
        )

        print(
            "Answer preserved:",
            response["answer"] == original["answer"]
        )

        replay_records.append({
            "id": record["id"],
            "question": record["question"],
            "previous_verification": old_report,
            "refined_verification": new_report,
            "reliability": reliability,
            "verification_error": response[
                "verification_error"
            ],
            "verification_ms": elapsed_ms,
            "model_load_ms": model_load_ms,
            "answer_preserved": (
                response["answer"] == original["answer"]
            ),
            "response": response
        })

    before = summarize(old_reports)

    after = summarize(new_reports)

    summary = {
        "total_questions": len(records),
        "replayed_questions": len(replay_records),
        "failed_records": failed_records,
        "before": before,
        "after": after,
        "reliability_status_counts": dict(
            reliability_counts
        ),
        "verified_answers": len(verification_times),
        "average_verification_ms": (
            sum(verification_times)
            / len(verification_times)
            if verification_times else None
        ),
        "all_answers_preserved": (
            bool(replay_records)
            and all(
                item["answer_preserved"]
                for item in replay_records
            )
        ),
        "gemini_api_requests": 0,
        "total_runtime_seconds": (
            time.perf_counter() - start
        )
    }

    output = {
        "experiment": "offline_reliability_replay",
        "source_file": INPUT_FILE.name,
        "summary": summary,
        "records": replay_records
    }

    OUTPUT_FILE.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)

    print("--- FINAL REPLAY SUMMARY ---")

    print(json.dumps(summary, indent=2))

    print("\nSaved:", OUTPUT_FILE)

    print(
        "\nNote: Claim support ratio is an automated "
        "assessment, not factual accuracy."
    )


if __name__ == "__main__":

    main()
