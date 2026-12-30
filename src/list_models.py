import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(
    BASE_DIR / ".env",
    encoding="utf-8-sig"
)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key not found.")

client = genai.Client(api_key=api_key)

print("\n--- AVAILABLE GEMINI MODELS ---")

for model in client.models.list():
    if "generateContent" in (model.supported_actions or []):
        print(model.name)

client.close()
