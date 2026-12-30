import os
import requests

from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(
    BASE_DIR / ".env",
    encoding="utf-8-sig"
)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key not found.")

url = "https://generativelanguage.googleapis.com/v1beta/models"

headers = {
    "x-goog-api-key": api_key
}

print("--- DIRECT GEMINI API TEST ---")

try:
    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    print("Status code:", response.status_code)
    print("Content type:", response.headers.get("Content-Type"))

    if response.status_code == 200:

        print("\nAPI connection successful.")
        print("\nAvailable generation models:")

        for model in response.json().get("models", []):
            methods = model.get(
                "supportedGenerationMethods", []
            )

            if "generateContent" in methods:
                print(model["name"])

    else:
        print("\nError response:")
        print(response.text[:1500].replace(api_key, "[REDACTED]"))

except requests.RequestException as error:
    print("Network error:", type(error).__name__)
