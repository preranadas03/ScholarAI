import time

from google.genai import errors

from src.adaptive_search import AdaptiveSearch
from src.document_scoped_search import DocumentScopedSearch
from src.source_conditioned_search import SourceConditionedSearch
from src.answer_reliability import (
    assess_reliability,
    display_reliability
)
from src.context_builder import build_context
from src.prompt_builder import build_prompt
from src.llm_client import LLMClient
from src.claim_verifier import (
    ClaimVerifier,
    display_verification
)
from src.rank_balancing import (
    apply_rank_balancing,
    DEFAULT_BALANCING_THRESHOLD,
    DEFAULT_HYBRID_DEPTH
)
from src.relevance_gate import (
    RelevanceGate,
    DEFAULT_THRESHOLD
)

from src.citation_validator import (
    validate_citations,
    ABSTENTION_MESSAGE
)


DEFAULT_TOP_K = 5


class RAGPipeline:

    def __init__(
        self,
        relevance_threshold=DEFAULT_THRESHOLD,
        enable_relevance_gate=True,
        enable_rank_balancing=True,
        balancing_threshold=DEFAULT_BALANCING_THRESHOLD,
        balancing_hybrid_depth=DEFAULT_HYBRID_DEPTH,
        enable_semantic_verification=True,
        enable_document_scoped=False,
        enable_source_conditioned=False
    ):

        print("\n--- INITIALIZING SCHOLARAI ---")

        if enable_document_scoped and enable_source_conditioned:
            raise ValueError("Select only one enhanced retrieval mode.")

        if enable_source_conditioned:
            self.search_engine = SourceConditionedSearch()
        elif enable_document_scoped:
            self.search_engine = DocumentScopedSearch()
        else:
            self.search_engine = AdaptiveSearch()

        self.enable_document_scoped = enable_document_scoped
        self.enable_source_conditioned = enable_source_conditioned

        print("Document-scoped retrieval:", enable_document_scoped)
        print("Source-conditioned retrieval:", enable_source_conditioned)

        self.llm = LLMClient()

        self.enable_semantic_verification = (
            enable_semantic_verification
        )

        self.claim_verifier = None

        print(
            "Semantic verification enabled:",
            self.enable_semantic_verification
        )

        self.enable_rank_balancing = (
            enable_rank_balancing
        )

        self.balancing_threshold = (
            balancing_threshold
        )

        self.balancing_hybrid_depth = (
            balancing_hybrid_depth
        )

        print(
            "Rank balancing enabled:",
            self.enable_rank_balancing
        )

        print(
            "Balancing threshold:",
            self.balancing_threshold
        )

        print(
            "Balancing hybrid depth:",
            self.balancing_hybrid_depth
        )

        self.relevance_gate = RelevanceGate(
            threshold=relevance_threshold
        )

        self.enable_relevance_gate = (
            enable_relevance_gate
        )

        print(
            "Relevance gate enabled:",
            self.enable_relevance_gate
        )

        print(
            "Relevance threshold:",
            self.relevance_gate.threshold
        )

        print("\nScholarAI initialized successfully.")

    def verify_answer(
        self,
        answer,
        sources,
        abstained=False
    ):

        result = {
            "verification_enabled": (
                self.enable_semantic_verification
            ),
            "verification_performed": False,
            "verification_skip_reason": None,
            "semantic_verification": None,
            "verification_error": None,
            "verification_model_load_ms": 0.0,
            "semantic_verification_ms": 0.0
        }

        if not self.enable_semantic_verification:

            result["verification_skip_reason"] = "disabled"

            return result

        if abstained:

            result["verification_skip_reason"] = "abstained"

            return result

        if not answer.strip():

            result["verification_skip_reason"] = "empty_answer"

            return result

        if self.claim_verifier is None:

            load_start = time.perf_counter()

            try:

                self.claim_verifier = ClaimVerifier()

            except Exception as error:

                self.claim_verifier = None

                result["verification_skip_reason"] = (
                    "verification_failed"
                )

                result["verification_error"] = {
                    "stage": "initialization",
                    "error_type": type(error).__name__,
                    "message": (
                        "Semantic verification model "
                        "could not be initialized."
                    )
                }

                return result

            finally:

                result["verification_model_load_ms"] = (
                    time.perf_counter() - load_start
                ) * 1000

        verification_start = time.perf_counter()

        try:

            report = self.claim_verifier.verify(
                answer,
                sources
            )

            result["semantic_verification"] = report

            result["verification_performed"] = True

        except Exception as error:

            result["verification_skip_reason"] = (
                "verification_failed"
            )

            result["verification_error"] = {
                "stage": "inference",
                "error_type": type(error).__name__,
                "message": (
                    "Semantic verification "
                    "could not be completed."
                )
            }

            # Allow a fresh initialization on a later request.
            self.claim_verifier = None

        finally:

            result["semantic_verification_ms"] = (
                time.perf_counter() - verification_start
            ) * 1000

        return result


    def answer(
        self, query, top_k=DEFAULT_TOP_K,
        retrieval_override=None, abstention_reason=None,
        atomic_claims=False
    ):

        response = self._answer_internal(
            query,
            top_k=top_k,
            retrieval_override=retrieval_override,
            abstention_reason=abstention_reason,
            atomic_claims=atomic_claims
        )

        response["reliability"] = assess_reliability(
            response
        )

        return response

    def _answer_internal(
        self, query, top_k=DEFAULT_TOP_K,
        retrieval_override=None, abstention_reason=None,
        atomic_claims=False
    ):

        query = query.strip()

        if not query:

            raise ValueError("Question cannot be empty.")

        if not isinstance(top_k, int) or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        start_time = time.perf_counter()

        # Stage 1: Adaptive retrieval

        if retrieval_override is None:
            retrieval = self.search_engine.search(query, top_k=top_k)
        else:
            retrieval = dict(retrieval_override)
            if retrieval.get("query") != query:
                raise ValueError("Precomputed retrieval query does not match.")
            # Include the precomputed retrieval duration in this pipeline's
            # timing. The corrective graph separately measures full wall time.
            start_time -= retrieval["total_time_ms"] / 1000.0

        # Stage 2: Evaluate retrieval relevance

        gate_start = time.perf_counter()

        gate_result = self.relevance_gate.evaluate(
            retrieval
        )

        gate_result["enabled"] = (
            self.enable_relevance_gate
        )

        gate_result["blocked"] = (
            self.enable_relevance_gate
            and not gate_result["accepted"]
        )

        gate_time = (
            time.perf_counter() - gate_start
        ) * 1000

        if gate_result["blocked"] or abstention_reason is not None:

            return {
                "query": query,

                "answer": ABSTENTION_MESSAGE,

                "citation_validation": validate_citations(
                    ABSTENTION_MESSAGE,
                    {}
                ),

                "retrieval": retrieval,

                "relevance_gate": gate_result,

                "evidence_sources": {},

                "semantic_verification": None,
                "verification_error": None,

                "verification_enabled": (
                    self.enable_semantic_verification
                ),

                "verification_performed": False,

                "verification_skip_reason": "abstained",

                "context_characters": 0,

                "model": self.llm.model_name,

                "token_usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "total_tokens": 0
                },

                "finish_reason": None,

                "llm_called": False,

                "abstention_stage": (
                    "relevance_gate" if gate_result["blocked"]
                    else "evidence_sufficiency"
                ),

                "abstention_reason": abstention_reason,

                "api_attempts": 0,

                "retry_count": 0,

                "retry_wait_ms": 0.0,

                "timings": {
                    "retrieval_ms": retrieval[
                        "total_time_ms"
                    ],

                    "relevance_gate_ms": gate_time,

                    "rank_balancing_ms": 0.0,

                    "context_and_prompt_ms": 0.0,

                    "generation_ms": 0.0,

                    "citation_validation_ms": 0.0,

                    "verification_model_load_ms": 0.0,

                    "semantic_verification_ms": 0.0,

                    "total_ms": (
                        time.perf_counter()
                        - start_time
                    ) * 1000
                }
            }

        # Stage 3: Adaptive rank balancing

        balancing_start = time.perf_counter()

        if retrieval.get("selection_locked"):

            retrieval = dict(retrieval)
            retrieval.setdefault("rank_balancing", {
                "applied": False,
                "reason": "graph_selection_locked",
                "original_count": len(retrieval["results"]),
                "final_count": len(retrieval["results"]),
                "additional_chunks": 0
            })

        elif self.enable_rank_balancing:

            retrieval = apply_rank_balancing(
                retrieval,

                threshold=self.balancing_threshold,

                hybrid_count=self.balancing_hybrid_depth
            )

        else:

            retrieval = dict(retrieval)

            retrieval["rank_balancing"] = {
                "applied": False,

                "reason": "disabled",

                "original_count": len(
                    retrieval["results"]
                ),

                "final_count": len(
                    retrieval["results"]
                ),

                "additional_chunks": 0
            }

        balancing_time = (
            time.perf_counter()
            - balancing_start
        ) * 1000

        # Stage 4: Construct evidence context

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

                "relevance_gate": gate_result,

                "evidence_sources": {},

                "semantic_verification": None,
                "verification_error": None,

                "verification_enabled": (
                    self.enable_semantic_verification
                ),

                "verification_performed": False,

                "verification_skip_reason": "abstained",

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

                    "relevance_gate_ms": gate_time,

                    "rank_balancing_ms": balancing_time,

                    "context_and_prompt_ms": (
                        time.perf_counter()
                        - context_start
                    ) * 1000,

                    "generation_ms": 0.0,

                    "citation_validation_ms": 0.0,

                    "verification_model_load_ms": 0.0,

                    "semantic_verification_ms": 0.0,

                    "total_ms": (
                        time.perf_counter()
                        - start_time
                    ) * 1000
                }
            }

        # Stage 5: Construct grounded prompt

        prompt_data = build_prompt(
            query,
            context_data
        )

        if atomic_claims:
            prompt_data["system_instruction"] += (
                "\n\nUse short, atomic factual claims. Split compound "
                "claims, cite each claim separately, and cite the smallest "
                "set of passages that directly supports it. Each factual "
                "sentence or bullet must name its subject explicitly, so "
                "it is understandable and checkable in isolation. Avoid "
                "unresolved pronouns such as it, they, and this mechanism. "
                "Cover all essential requested points using concise wording; "
                "do not add optional details not needed to answer the question."
            )

        context_time = (
            time.perf_counter() - context_start
        ) * 1000

        # Stage 6: Generate answer

        generation = self.llm.generate(
            system_instruction=prompt_data[
                "system_instruction"
            ],

            user_prompt=prompt_data[
                "user_prompt"
            ]
        )

        # Stage 7: Validate citation references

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

        # Stage 8: Verify semantic evidence support

        verification = self.verify_answer(
            generation["answer"],
            prompt_data["sources"],
            abstained=citation_validation["abstained"]
        )

        total_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "query": query,

            "answer": generation["answer"],

            "citation_validation": citation_validation,

            "retrieval": retrieval,

            "relevance_gate": gate_result,

            "evidence_sources": prompt_data["sources"],

            "semantic_verification": verification[
                "semantic_verification"
            ],

            "verification_error": verification.get(
                "verification_error"
            ),

            "verification_enabled": verification[
                "verification_enabled"
            ],

            "verification_performed": verification[
                "verification_performed"
            ],

            "verification_skip_reason": verification[
                "verification_skip_reason"
            ],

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

                "relevance_gate_ms": gate_time,

                "rank_balancing_ms": balancing_time,

                "context_and_prompt_ms": context_time,

                "generation_ms": generation[
                    "generation_time_ms"
                ],

                "citation_validation_ms": validation_time,

                "verification_model_load_ms": verification[
                    "verification_model_load_ms"
                ],

                "semantic_verification_ms": verification[
                    "semantic_verification_ms"
                ],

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

    if "reliability" in response:

        display_reliability(
            response["reliability"]
        )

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

    print("\n--- SEMANTIC VERIFICATION ---")

    print(
        "Enabled:",
        response["verification_enabled"]
    )

    print(
        "Performed:",
        response["verification_performed"]
    )

    if response["verification_performed"]:

        display_verification(
            response["semantic_verification"]
        )

    else:

        print(
            "Skip reason:",
            response["verification_skip_reason"]
        )

    verification_error = response.get(
        "verification_error"
    )

    if verification_error is not None:

        print(
            "WARNING: Semantic verification unavailable."
        )

        print(
            "Failure stage:",
            verification_error["stage"]
        )

        print(
            "Error type:",
            verification_error["error_type"]
        )

        print(verification_error["message"])

        print(
            "Review the cited evidence before "
            "relying on this answer."
        )

    print("\n--- RELEVANCE GATE ---")

    gate = response["relevance_gate"]

    print("Enabled:", gate["enabled"])

    print("Threshold:", gate["threshold"])

    print("Accepted:", gate["accepted"])

    print("Blocked:", gate["blocked"])

    print("Reason:", gate["reason"])

    print("Top score:", gate["top_score"])

    print("Score margin:", gate["score_margin"])

    print("\n--- RANK BALANCING ---")

    balancing = response["retrieval"].get(
        "rank_balancing"
    )

    if balancing is None:

        print("Applied: False")

        print(
            "Reason: skipped_before_balancing"
        )

    else:

        print(
            "Applied:",
            balancing["applied"]
        )

        print(
            "Reason:",
            balancing["reason"]
        )

        print(
            "Original chunks:",
            balancing["original_count"]
        )

        print(
            "Final chunks:",
            balancing["final_count"]
        )

        print(
            "Additional chunks:",
            balancing["additional_chunks"]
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


def interactive_rag(
    enable_document_scoped=False,
    top_k=DEFAULT_TOP_K,
    enable_source_conditioned=False
):

    pipeline = RAGPipeline(
        enable_document_scoped=enable_document_scoped,
        enable_source_conditioned=enable_source_conditioned
    )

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

                response = pipeline.answer(query, top_k=top_k)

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

    import argparse

    parser = argparse.ArgumentParser(description="ScholarAI")
    retrieval_modes = parser.add_mutually_exclusive_group()
    retrieval_modes.add_argument("--document-scoped", action="store_true")
    retrieval_modes.add_argument("--source-conditioned", action="store_true")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive")

    interactive_rag(
        enable_document_scoped=args.document_scoped,
        top_k=args.top_k,
        enable_source_conditioned=args.source_conditioned
    )
