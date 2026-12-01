
import os

from dotenv import load_dotenv
from google import genai


load_dotenv()


GEMINI_MODEL = "gemini-3.5-flash-lite"

REQUEST_TIMEOUT_MS = 360000

RETRY_ATTEMPTS = 1


def create_gemini_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found in .env"
        )

    http_options = genai.types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=genai.types.HttpRetryOptions(
            attempts=RETRY_ATTEMPTS
        )
    )

    return genai.Client(
        api_key=api_key,
        http_options=http_options
    )
