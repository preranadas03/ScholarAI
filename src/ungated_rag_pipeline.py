import time

from google.genai import errors

from src.adaptive_search import AdaptiveSearch
from src.context_builder import build_context
from src.prompt_builder import build_prompt
from src.llm_client import LLMClient

from src.citation_validator import (
    validate_citations,
    ABSTENTION_MESSAGE
)


DEFAULT_TOP_K = 5


class RAGPipeline:

    def __init__(self):

        print("\n--- INITIALIZING SCHOLARAI ---")

        self.search_engine = AdaptiveSearch()

        self.llm = LLMClient()

        print("\nScholarAI initialized successfully.")

    def answer(self, query, top_k=DEFAULT_TOP_K):

        query = query.strip()

        if not query:

            raise ValueError("Question cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        start_time = time.perf_counter()

        # Stage 1: Adaptive retrieval

        retrieval = self.search_engine.search(
            query,
            top_k=top_k
        )

        # Stage 2: Construct evidence context

        context_start = time.perf_counter()

        context_data = build_context(
            retrieval["results"]
        )

        if not context_data["sources"]:

            return {
                "query": query,

                "answer": ABSTENTION_MESSAGE,

                "citation_validation": validate_citations(
                    ABSTENTION_MESSAGE,
                    {}
                ),

                "retrieval": retrieval,

                "evidence_sources": {},

                "context_characters": 0,

                "model": self.llm.model_name,

                "token_usage": {},

                "finish_reason": None,

                "llm_called": False,

                "abstention_stage": "empty_context",

                "api_attempts": 0,

                "retry_count": 0,

                "retry_wait_ms": 0.0,

                "timings": {
                    "retrieval_ms": retrieval[
                        "total_time_ms"
                    ],

                    "context_and_prompt_ms": (
                        time.perf_counter()
                        - context_start
                    ) * 1000,

                    "generation_ms": 0.0,

                    "citation_validation_ms": 0.0,

                    "total_ms": (
                        time.perf_counter()
                        - start_time
                    ) * 1000
                }
            }

        # Stage 3: Construct grounded prompt

        prompt_data = build_prompt(
            query,
            context_data
        )

        context_time = (
            time.perf_counter() - context_start
        ) * 1000

        # Stage 4: Generate answer

        generation = self.llm.generate(
            system_instruction=prompt_data[
                "system_instruction"
            ],

            user_prompt=prompt_data[
                "user_prompt"
            ]
        )

        # Stage 5: Validate citation references

        validation_start = time.perf_counter()

        citation_validation = validate_citations(
            generation["answer"],
            prompt_data["sources"]
        )

        validation_time = (
            time.perf_counter() - validation_start
        ) * 1000

        abstention_stage = (
            "llm"
            if citation_validation["abstained"]
            else None
        )

        total_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "query": query,

            "answer": generation["answer"],

            "citation_validation": citation_validation,

            "retrieval": retrieval,

            "evidence_sources": prompt_data["sources"],

            "context_characters": context_data[
                "character_count"
            ],

            "model": generation["model"],

            "token_usage": generation["token_usage"],

            "finish_reason": generation["finish_reason"],

            "llm_called": True,

            "abstention_stage": abstention_stage,

            "api_attempts": generation["attempts"],

            "retry_count": generation["retry_count"],

            "retry_wait_ms": generation["retry_wait_ms"],

            "timings": {
                "retrieval_ms": retrieval[
                    "total_time_ms"
                ],

                "context_and_prompt_ms": context_time,

                "generation_ms": generation[
                    "generation_time_ms"
                ],

                "citation_validation_ms": validation_time,

                "total_ms": total_time
            }
        }

    def close(self):

        self.llm.close()


def display_response(response):

    print("\n" + "=" * 70)

    print("SCHOLARAI - ADVANCED RAG RESEARCH ASSISTANT")

    print("=" * 70)

    print("\nQuestion:")

    print(response["query"])

    retrieval = response["retrieval"]

    validation = response["citation_validation"]

    print("\n--- GENERATED ANSWER ---")

    if validation["status"] in (
        "INVALID_CITATIONS",
        "MISSING_CITATIONS"
    ):

        print(
            "WARNING: Answer failed citation validation."
        )

        print("Unverified answer for debugging only:\n")

    finish_reason = response["finish_reason"]

    if response["llm_called"] and finish_reason not in (
        "STOP",
        "FinishReason.STOP"
    ):

        print(
            "WARNING: Generation may be incomplete."
        )

    print(response["answer"])

    print("\n--- CITED SOURCES ---")

    if not validation["resolved_sources"]:

        print("No sources cited.")

    for source in validation["resolved_sources"]:

        print(
            f"[{source['reference_id']}] "
            f"{source['source']} | "
            f"PDF page {source['page']} | "
            f"CE logit: {source['score']:.4f}"
        )

    print("\n--- CITATION VALIDATION ---")

    print("Status:", validation["status"])

    print("Valid references:", validation["valid_ids"])

    print("Invalid references:", validation["invalid_ids"])

    print("Abstained:", validation["abstained"])

    print(
        "Abstention stage:",
        response["abstention_stage"]
    )

    print(
        "Note: Reference validation does not "
        "establish semantic support."
    )

    print("\n--- RETRIEVAL DIAGNOSTICS ---")

    print("Strategy:", retrieval["strategy"])

    print(
        "Comparison query:",
        retrieval["comparison_query"]
    )

    print(
        "Candidate count:",
        retrieval["candidate_count"]
    )

    print(
        "Retrieved papers:",
        retrieval["unique_sources"]
    )

    top_logit = retrieval["top_relevance_logit"]

    if top_logit is not None:

        print(
            f"Maximum relevance logit: "
            f"{top_logit:.4f}"
        )

    print(
        "Truncated pairs:",
        retrieval["truncated_count"]
    )

    for result in retrieval["results"]:

        print(
            f"Rank {result['rank']} | "
            f"{result['source']} | "
            f"Page {result['page']} | "
            f"CE logit: "
            f"{result['reranker_score']:.4f} | "
            f"Hybrid rank: {result['hybrid_rank']}"
        )

        if "selection_score" in result:

            print(
                f"  Selection score: "
                f"{result['selection_score']:.4f}"
            )

    print("\n--- RETRIEVAL PERFORMANCE ---")

    for key in [
        "hybrid_time_ms",
        "preparation_time_ms",
        "reranking_time_ms",
        "selection_time_ms",
        "total_time_ms"
    ]:

        print(f"{key}: {retrieval[key]:.3f} ms")

    print("\n--- END-TO-END PERFORMANCE ---")

    for name, value in response["timings"].items():

        print(f"{name}: {value:.3f} ms")

    print("\n--- API DIAGNOSTICS ---")

    print("LLM called:", response["llm_called"])

    print("API attempts:", response["api_attempts"])

    print("Retry count:", response["retry_count"])

    print(
        f"Retry wait: "
        f"{response['retry_wait_ms']:.3f} ms"
    )

    print("\n--- TOKEN USAGE ---")

    for name, value in response["token_usage"].items():

        print(f"{name}: {value}")

    print("\nModel:", response["model"])

    print("Finish reason:", response["finish_reason"])

    print(
        "Context characters:",
        response["context_characters"]
    )

    print(
        "Evidence passages supplied:",
        len(response["evidence_sources"])
    )

    print("=" * 70)


def interactive_rag():

    pipeline = RAGPipeline()

    print("\nAsk questions about the research papers.")

    print("Type 'exit' or 'quit' to stop.")

    try:

        print("\nWarming up retrieval pipeline...")

        pipeline.search_engine.search(
            "Research paper retrieval warmup",
            top_k=1
        )

        while True:

            query = input("\nYour question: ").strip()

            if query.casefold() in ("exit", "quit"):

                break

            if not query:

                continue

            try:

                print(
                    "\nRetrieving evidence "
                    "and generating answer..."
                )

                response = pipeline.answer(query)

                display_response(response)

            except errors.APIError as error:

                print("\nGemini API error:", error.code)

                message = str(error.message).replace(
                    pipeline.llm.api_key,
                    "[REDACTED]"
                )

                print(message)

            except (ValueError, RuntimeError) as error:

                print("\nError:", error)

    except (KeyboardInterrupt, EOFError):

        print("\nSession interrupted.")

    finally:

        pipeline.close()

        print("\nScholarAI session ended.")


if __name__ == "__main__":

    interactive_rag()
