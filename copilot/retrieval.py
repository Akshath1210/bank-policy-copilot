"""
Stage 3: retrieval over the index (hybrid search etc. to be added from R7+).
"""
from copilot.vectorstore import get_collection


def load_all_chunks() -> list:
    stored = get_collection().get()
    chunks = [
        {"id": cid, **meta, "text": text}
        for cid, meta, text in zip(stored["ids"], stored["metadatas"], stored["documents"])
    ]
    chunks.sort(key=lambda c: (c["company"], c["pdf_page"], int(c["id"].split("::")[-1])))
    return chunks


ALL_CHUNKS = load_all_chunks()   # BM25 will be built from this
if not ALL_CHUNKS:
    print("WARNING: index is empty. Run:  python -m copilot.ingest")
