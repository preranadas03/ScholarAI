import json
import time

from pathlib import Path

import torch

from google.genai import errors

from src.rag_pipeline import (
    RAGPipeline,
    display_response
)


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "evaluation"
    / "live_verification_experiment.json"
)


QUESTIONS = [
    {
        "id": "V01",
        "question": "How do I bake a chocolate cake?",
        "category": "easy_negative",
        "answerable": False
    },
    {
        "id": "V02",
        "question": "How does LoRA reduce trainable parameters?",
        "category": "single_document",
        "answerable": True
    },
    {
        "id": "V03",
        "question": "What is masked language modeling in BERT?",
        "category": "single_document",
        "answerable": True
    },
    {
        "id": "V04",
        "question": "Compare QLoRA and LoRA.",
        "category": "comparison",
        "answerable": True
    },
    {
        "id": "V05",
        "question": "Why is scaled dot-product attention scaled?",
        "category": "mathematical",
        "answerable": True
    },
    {
        "id": "V06",
        "question": (
            "What BLEU score did the Transformer achieve "
            "on English-Odia translation?"
        ),
        "category": "hard_negative",
        "answerable": False
    }
]


def gpu_memory_snapshot():

    if not torch.cuda.is_available():

        return {
            "cuda_available": False
        }

    torch.cuda.synchronize()

    free_memory, total_memory = (
        torch.cuda.mem_get_info()
    )

    mib = 1024 ** 2

    return {
        "cuda_available": True,

        "device": torch.cuda.get_device_name(0),

        "allocated_mib": (
            torch.cuda.memory_allocated() / mib
        ),

        "reserved_mib": (
            torch.cuda.memory_reserved() / mib
        ),

        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated() / mib
        ),

        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved() / mib
        ),

        "free_mib": free_memory / mib,

        "total_mib": total_memory / mib
    }


def display_memory(snapshot):

    print("\n--- GPU MEMORY ---")

    for key, value in snapshot.items():

        if isinstance(value, float):

            print(f"{key}: {value:.2f}")

        else:

            print(f"{key}: {value}")


def save_results(results):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def calculate_summary(records):

    successful = [
        record for record in records
        if record["status"] == "SUCCESS"
    ]

    responses = [
        record["response"]
        for record in successful
    ]

    verified = [
        response for response in responses
        if response["verification_performed"]
    ]

    warm_verified = [
        response for response in verified
        if response["timings"][
            "verification_model_load_ms"
        ] == 0
    ]

    def average(values):

        return (
            sum(values) / len(values)
            if values else None
        )

    claim_counts = {}

    for response in verified:

        report = response["semantic_verification"]

        for status, count in (
            report["status_counts"].items()
        ):

            claim_counts[status] = (
                claim_counts.get(status, 0)
                + count
            )

    total_claims = sum(claim_counts.values())

    return {
        "total_questions": len(QUESTIONS),

        "attempted_questions": len(records),

        "successful_questions": len(successful),

        "failed_questions": (
            len(records) - len(successful)
        ),

        "verified_answers": len(verified),

        "early_abstentions": sum(
            not response["llm_called"]
            for response in responses
        ),

        "llm_abstentions": sum(
            response["abstention_stage"] == "llm"
            for response in responses
        ),

        "llm_called_questions": sum(
            response["llm_called"]
            for response in responses
        ),

        "api_attempts_successful_responses": sum(
            response["api_attempts"]
            for response in responses
        ),

        "total_tokens_successful_responses": sum(
            response["token_usage"].get(
                "total_tokens", 0
            ) or 0
            for response in responses
        ),

        "average_retrieval_ms": average([
            response["timings"]["retrieval_ms"]
            for response in responses
        ]),

        "average_total_ms": average([
            response["timings"]["total_ms"]
            for response in responses
        ]),

        "average_verification_ms": average([
            response["timings"][
                "semantic_verification_ms"
            ]
            for response in verified
        ]),

        "average_warm_verification_ms": average([
            response["timings"][
                "semantic_verification_ms"
            ]
            for response in warm_verified
        ]),

        "model_load_times_ms": [
            response["timings"][
                "verification_model_load_ms"
            ]
            for response in verified
            if response["timings"][
                "verification_model_load_ms"
            ] > 0
        ],

        "claim_status_counts": claim_counts,

        "total_extracted_claims": total_claims,

        "estimated_claim_support_ratio": (
            claim_counts.get("SUPPORTED", 0)
            / total_claims
            if total_claims else None
        ),

        "evaluated_nli_pairs": sum(
            response["semantic_verification"][
                "evaluated_pairs"
            ]
            for response in verified
        ),

        "skipped_nli_pairs": sum(
            response["semantic_verification"][
                "skipped_pairs"
            ]
            for response in verified
        )
    }


def evaluate():

    print("\n--- LIVE VERIFICATION EXPERIMENT ---")

    initial_memory = gpu_memory_snapshot()

    display_memory(initial_memory)

    initialization_start = time.perf_counter()

    pipeline = RAGPipeline()

    initialization_ms = (
        time.perf_counter() - initialization_start
    ) * 1000

    records = []

    results = {
        "experiment": "live_semantic_verification",

        "dataset_type": "development_integration",

        "pipeline_initialization_ms": initialization_ms,

        "initial_gpu_memory": initial_memory,

        "records": records
    }

    try:

        print("\nWarming up retrieval pipeline...")

        pipeline.search_engine.search(
            "Research paper retrieval warmup",
            top_k=1
        )

        results["post_warmup_gpu_memory"] = (
            gpu_memory_snapshot()
        )

        display_memory(
            results["post_warmup_gpu_memory"]
        )

        for item in QUESTIONS:

            print("\n" + "#" * 70)

            print(
                f"{item['id']}: {item['question']}"
            )

            print("#" * 70)

            if torch.cuda.is_available():

                torch.cuda.reset_peak_memory_stats()

            before_memory = gpu_memory_snapshot()

            verifier_loaded_before = (
                pipeline.claim_verifier is not None
            )

            record = {
                **item,

                "gpu_memory_before": before_memory,

                "verifier_loaded_before": (
                    verifier_loaded_before
                )
            }

            stop_experiment = False

            try:

                response = pipeline.answer(
                    item["question"]
                )

                record["status"] = "SUCCESS"

                record["response"] = response

                display_response(response)

            except errors.APIError as error:

                record["status"] = "API_ERROR"

                record["error_code"] = error.code

                print(
                    "Gemini API error:",
                    error.code
                )

                if str(error.code) == "429":

                    print(
                        "Quota or rate limit reached. "
                        "Stopping experiment."
                    )

                    stop_experiment = True

            except torch.cuda.OutOfMemoryError:

                record["status"] = "CUDA_OUT_OF_MEMORY"

                print(
                    "GPU memory exhausted. "
                    "Stopping experiment."
                )

                stop_experiment = True

            except (RuntimeError, ValueError) as error:

                record["status"] = "PIPELINE_ERROR"

                record["error_type"] = (
                    type(error).__name__
                )

                print(
                    "Pipeline error:",
                    type(error).__name__
                )

                stop_experiment = True

            record["gpu_memory_after"] = (
                gpu_memory_snapshot()
            )

            record["verifier_loaded_after"] = (
                pipeline.claim_verifier is not None
            )

            display_memory(
                record["gpu_memory_after"]
            )

            print(
                "Verifier loaded before:",
                record["verifier_loaded_before"]
            )

            print(
                "Verifier loaded after:",
                record["verifier_loaded_after"]
            )

            records.append(record)

            results["summary"] = (
                calculate_summary(records)
            )

            save_results(results)

            if stop_experiment:

                break

    finally:

        pipeline.close()

        results["summary"] = (
            calculate_summary(records)
        )

        save_results(results)

    print("\n--- EXPERIMENT SUMMARY ---")

    print(
        json.dumps(
            results["summary"],
            indent=2
        )
    )

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":

    evaluate()
