
import os

from dotenv import load_dotenv

load_dotenv()

AI_GATEWAY_API_KEY = os.getenv("AI_GATEWAY_API_KEY")

AI_GATEWAY_MODEL = os.getenv(
    "AI_GATEWAY_MODEL",
    "google/gemini-2.5-flash"
)

if not AI_GATEWAY_API_KEY:
    raise RuntimeError(
        "AI_GATEWAY_API_KEY is not set. "
        "Please add it to the .env file."
    )
