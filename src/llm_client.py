import os
import time
import random
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(
    BASE_DIR / ".env",
    encoding="utf-8-sig"
)

MAX_ATTEMPTS = 4
INITIAL_DELAY = 2
MAX_DELAY = 15

RETRYABLE_STATUS_CODES = {
    500, 502, 503, 504
}


class LLMClient:

    def __init__(self):

        self.api_key = os.getenv("GEMINI_API_KEY")

        self.model_name = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        if not self.api_key:
            raise ValueError("Gemini API key not found.")

        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=30000,
                retry_options=types.HttpRetryOptions(
                    attempts=1
                )
            )
        )

        print("\nLLM client initialized.")
        print("Generation model:", self.model_name)

    def generate(
        self,
        system_instruction,
        user_prompt,
        temperature=0.2,
        max_output_tokens=1024
    ):

        start_time = time.perf_counter()
        total_retry_wait = 0.0

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens
        )

        for attempt in range(1, MAX_ATTEMPTS + 1):

            try:

                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config
                )

                break

            except errors.APIError as error:

                retryable = (
                    error.code in RETRYABLE_STATUS_CODES
                )

                if not retryable or attempt == MAX_ATTEMPTS:
                    raise

                delay = min(
                    INITIAL_DELAY * (2 ** (attempt - 1))
                    + random.uniform(0, 0.5),
                    MAX_DELAY
                )

                print(
                    f"\nTemporary API error {error.code}."
                )

                print(
                    f"Attempt {attempt}/{MAX_ATTEMPTS} failed."
                )

                print(
                    f"Retrying in {delay:.2f} seconds..."
                )

                wait_start = time.perf_counter()

                time.sleep(delay)

                total_retry_wait += (
                    time.perf_counter() - wait_start
                )

        elapsed_time = time.perf_counter() - start_time

        answer = response.text

        if not answer or not answer.strip():
            raise RuntimeError(
                "The LLM returned an empty response."
            )

        usage = response.usage_metadata

        token_usage = {
            "input_tokens": None,
            "output_tokens": None,
            "thinking_tokens": None,
            "total_tokens": None
        }

        if usage:

            token_usage = {
                "input_tokens": usage.prompt_token_count,
                "output_tokens": usage.candidates_token_count,
                "thinking_tokens": usage.thoughts_token_count,
                "total_tokens": usage.total_token_count
            }

        finish_reason = None

        if response.candidates:
            finish_reason = str(
                response.candidates[0].finish_reason
            )

        return {
            "answer": answer.strip(),
            "model": self.model_name,
            "generation_time_ms": elapsed_time * 1000,
            "token_usage": token_usage,
            "finish_reason": finish_reason,
            "attempts": attempt,
            "retry_count": attempt - 1,
            "retry_wait_ms": total_retry_wait * 1000
        }

    def close(self):

        self.client.close()
