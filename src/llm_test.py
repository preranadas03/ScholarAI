import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(
    BASE_DIR / ".env",
    encoding="utf-8-sig"
)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def test_llm():

    print("\n--- GEMINI CONNECTIVITY TEST ---")

    if not API_KEY:
        raise ValueError("API key not found.")

    print("API key loaded:", True)
    print("Selected model:", MODEL_NAME)

    client = genai.Client(api_key=API_KEY)

    prompt = (
        "Explain retrieval-augmented generation "
        "in three concise sentences."
    )

    print("\nPrompt:", prompt)

    start_time = time.perf_counter()

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1024
            )
        )

        elapsed_time = time.perf_counter() - start_time

        print("\n--- GENERATED RESPONSE ---")
        print(response.text)

        print("\n--- API PERFORMANCE ---")
        print(f"Response time: {elapsed_time:.3f} seconds")

        usage = response.usage_metadata

        if usage:
            print("Input tokens:", usage.prompt_token_count)
            print("Output tokens:", usage.candidates_token_count)
            print("Thinking tokens:", usage.thoughts_token_count)
            print("Total tokens:", usage.total_token_count)

        print("\n--- TEST COMPLETED SUCCESSFULLY ---")

    except errors.APIError as error:

        print("\n--- API ERROR ---")
        print("Error code:", error.code)
        print("Message:", str(error.message).replace(API_KEY, "[REDACTED]"))

    finally:

        client.close()


if __name__ == "__main__":
    test_llm()
