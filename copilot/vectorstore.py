"""
Shared vector store access. One place defines the collection name and distance metric,
so ingest and retrieval can never open different collections by accident.
"""
from functools import lru_cache

import chromadb

from copilot.config import CHROMA_PATH

COLLECTION_NAME = "annual_reports"
META_KEYS = ["company", "section", "pdf_page", "printed_page"]


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
