"""
Shared embedding logic. Ingest (documents) and retrieval (queries) MUST use the same
model and the same text format, so they both import from here.
"""
import sys
from functools import lru_cache

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-base-en-v1.5"
MAX_TOKENS = 512
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # BGE: queries only


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load the model once, on first use (not at import: it's ~440 MB)."""
    model = SentenceTransformer(MODEL_NAME)
    # print("Embedding device:", model.device)
    print("Embedding device:", model.device, file=sys.stderr)
    return model


def text_for_embedding(chunk: dict) -> str:
    """Prefix each chunk with company / section / page so the vector carries that context."""
    return f"{chunk['company']} | {chunk['section']} | p. {chunk['printed_page']}\n{chunk['text']}"


def embed_texts(texts: list, batch_size: int = 32):
    return get_embedder().encode(texts, batch_size=batch_size,
                                 normalize_embeddings=True, show_progress_bar=True)


def embed_query(question: str):
    return get_embedder().encode(QUERY_PREFIX + question, normalize_embeddings=True)


def token_count(text: str) -> int:
    return len(get_embedder().tokenizer(text)["input_ids"])
