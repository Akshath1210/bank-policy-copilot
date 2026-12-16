"""Shared Gemini client and a retrying generate() used by rag.py and agent.py."""
import random
import time
from functools import lru_cache

from google import genai
from google.genai import errors

from copilot.config import GEMINI_API_KEY, MODEL

RETRYABLE = {429, 500, 502, 503, 504}   # rate limit + temporary server errors


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    return genai.Client(api_key=GEMINI_API_KEY)


def generate(contents, config, model: str = MODEL, attempts: int = 4, base_wait: float = 2.0):
    """generate_content with exponential backoff + jitter on temporary errors.
    Waits ~2s, 4s, 8s (+ up to 1s jitter). Non-retryable errors (e.g. 400, 404) raise at once."""
    for attempt in range(attempts):
        try:
            return get_client().models.generate_content(model=model, contents=contents, config=config)
        except errors.APIError as e:
            if e.code not in RETRYABLE or attempt == attempts - 1:
                raise
            delay = base_wait * 2 ** attempt + random.uniform(0, 1)
            print(f"  [LLM {e.code}] retrying in {delay:.1f}s (attempt {attempt + 2}/{attempts})")
            time.sleep(delay)
