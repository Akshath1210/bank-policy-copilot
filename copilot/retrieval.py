# copilot/retrieval.py
import chromadb
from copilot.config import CHROMA_PATH

_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = _client.get_or_create_collection(
    name="annual_reports", metadata={"hnsw:space": "cosine"}
)

def load_all_chunks():
    stored = collection.get()
    chunks = [
        {"id": cid, **meta, "text": text}
        for cid, meta, text in zip(stored["ids"], stored["metadatas"], stored["documents"])
    ]
    chunks.sort(key=lambda c: (c.get("company", ""), c["pdf_page"], int(c["id"].split("::")[-1])))
    return chunks

ALL_CHUNKS = load_all_chunks()   # BM25 will be built from this