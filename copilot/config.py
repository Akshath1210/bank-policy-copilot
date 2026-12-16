# copilot/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY from .env

ROOT = Path(__file__).resolve().parent.parent      # ...\bank-policy-copilot
FOLDER = ROOT / "annual_reports"
CHROMA_PATH = FOLDER / "chroma_db"

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]      # fails loudly if .env is missing

# MODEL = "gemini-flash-latest"               # your main transcription model from Colab
# FIX_MODEL = "gemini-flash-latest"   # the stronger retry model (check your Colab value)

MODEL = "gemini-3.5-flash-lite"   # was gemini-flash-lite-latest (same tier: cheap and fast)
FIX_MODEL = "gemini-3.8-flash"    # was gemini-flash-latest (only extract.py uses it)