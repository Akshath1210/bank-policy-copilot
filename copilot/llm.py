"""Shared Gemini client: created once, on first use."""
from functools import lru_cache

from google import genai

from copilot.config import GEMINI_API_KEY


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    return genai.Client(api_key=GEMINI_API_KEY)
