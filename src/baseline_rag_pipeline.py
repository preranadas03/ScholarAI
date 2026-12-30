import time

from google.genai import errors

from src.semantic_search import SemanticSearch
from src.context_builder import build_context
from src.prompt_builder import build_prompt
from src.llm_client import LLMClient


DEFAULT_TOP_K = 5

from src.citation_validator import validate_citations, ABSTENTION_MESSAGE

class RAGPipeline:

    def __init__(self):

        print("\n--- INITIALIZING SCHOLARAI ---")

        self.search_engine = SemanticSearch()

        self.llm = LLMClient()

        print("\nScholarAI initialized successfully.")

    def answer(self, query, top_k=DEFAULT_TOP_K):

        query = query.strip()

        if not query:
            raise ValueError("Question cannot be empty.")

        start_time = time.perf_counter()

        # Stage 1: Retrieve relevant passages

        retrieval = self.search_engine.search(
            query,
            top_k=top_k
        )

        # Stage 2: Construct context

        context_start = time.perf_counter()

        context_data = build_context(
            retrieval["results"]
        )

        if not context_data["sources"]:
            return {
                "query": query,
                "answer": ABSTENTION_MESSAGE,
                "citation_validation": validate_citations(
                    ABSTENTION_MESSAGE, {}
                ),
                "retrieval": retrieval,
                "context_characters": 0,
                "model": self.llm.model_name,
                "token_usage": {},
                "finish_reason": None,
                "timings": {
                    "retrieval_ms": retrieval["total_time_ms"],
                    "context_and_prompt_ms": (
                        time.perf_counter() - context_start
                    ) * 1000,
                    "generation_ms": 0,
                    "total_ms": (
                        time.perf_counter() - start_time
                    ) * 1000
                }
            }

        # Stage 3: Construct the prompt

        prompt_data = build_prompt(
            query,
            context_data
        )

        context_time = (
            time.perf_counter() - context_start
        ) * 1000

        # Stage 4: Generate an answer

        generation = self.llm.generate(
            system_instruction=prompt_data[
                "system_instruction"
            ],
            user_prompt=prompt_data["user_prompt"]
        )

        # Stage 5: Validate and resolve citations

        citation_validation = validate_citations(
            generation["answer"],
            prompt_data["sources"]
        )

        total_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "query": query,
            "answer": generation["answer"],
            "citation_validation": citation_validation,
            "retrieval": retrieval,
            "context_characters": context_data[
                "character_count"
            ],
            "model": generation["model"],
            "token_usage": generation["token_usage"],
            "finish_reason": generation["finish_reason"],
            "timings": {
                "retrieval_ms": retrieval["total_time_ms"],
                "context_and_prompt_ms": context_time,
                "generation_ms": generation[
                    "generation_time_ms"
                ],
                "total_ms": total_time
            }
        }

    def close(self):

        self.llm.close()


def display_response(response):

    print("\n" + "=" * 60)
    print("SCHOLARAI")
    print("=" * 60)

    print("\nQuestion:")
    print(response["query"])

    validation = response["citation_validation"]

    print("\n--- GENERATED ANSWER ---")

    if validation["status"] in (
        "INVALID_CITATIONS",
        "MISSING_CITATIONS"
    ):
        print("WARNING: Answer failed citation validation.")
        print("Unverified answer for debugging only:\n")

    print(response["answer"])

    print("\n--- CITED SOURCES ---")

    if not validation["resolved_sources"]:
        print("No sources cited.")

    for source in validation["resolved_sources"]:

        print(
            f"[{source['reference_id']}] "
            f"{source['source']} | "
            f"PDF page {source['page']} | "
            f"Similarity: {source['score']:.4f}"
        )

    print("\n--- CITATION VALIDATION ---")

    print("Status:", validation["status"])
    print("Valid references:", validation["valid_ids"])
    print("Invalid references:", validation["invalid_ids"])
    print("Abstained:", validation["abstained"])

    print("\n--- RETRIEVAL DIAGNOSTICS ---")

    for result in response["retrieval"]["results"]:

        print(
            f"Rank {result['rank']} | "
            f"{result['source']} | "
            f"Page {result['page']} | "
            f"Score: {result['score']:.4f}"
        )

    print("\n--- PERFORMANCE ---")

    for name, value in response["timings"].items():
        print(f"{name}: {value:.3f} ms")

    print("\n--- TOKEN USAGE ---")

    for name, value in response["token_usage"].items():
        print(f"{name}: {value}")

    print("\nModel:", response["model"])
    print("Finish reason:", response["finish_reason"])
    print("Context characters:", response["context_characters"])

    print("=" * 60)


def interactive_rag():

    pipeline = RAGPipeline()

    print("\nAsk questions about the research papers.")
    print("Type 'exit' or 'quit' to stop.")

    try:

        while True:

            query = input("\nYour question: ").strip()

            if query.lower() in ("exit", "quit"):
                break

            if not query:
                continue

            try:

                print("\nRetrieving evidence and generating answer...")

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

