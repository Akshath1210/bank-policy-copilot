"""
Stage 3: retrieval over the index.
Public API (what the agent calls):
    search(question, k=5, company=None)  -> hybrid (vector + BM25, fused with RRF)
    get_page(company, pdf_page)          -> full text of one page (small-to-big)
    expand_to_pages(hits, max_pages=4)   -> hits widened to their full pages
Run a smoke test:  python -m copilot.retrieval
"""
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from copilot.embeddings import embed_query, text_for_embedding
from copilot.vectorstore import get_collection

CANDIDATES = 20   # how many each retriever returns before fusion
RRF_K = 60        # standard RRF constant; dampens the effect of rank position


# ===================== Index loading =====================

def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def _index():
    """Load all chunks + build BM25 once, on first search (not at import)."""
    stored = get_collection().get()
    chunks = [{"id": cid, **meta, "text": text}
              for cid, meta, text in zip(stored["ids"], stored["metadatas"], stored["documents"])]
    if not chunks:
        raise RuntimeError("Index is empty. Run:  python -m copilot.ingest")
    chunks.sort(key=lambda c: (c["company"], c["pdf_page"], int(c["id"].split("::")[-1])))
    bm25 = BM25Okapi([tokenize(text_for_embedding(c)) for c in chunks])
    by_id = {c["id"]: c for c in chunks}
    return chunks, bm25, by_id


def reload_index():
    """Call after re-ingesting, so BM25 matches the new index."""
    _index.cache_clear()


# ===================== Filters =====================

def to_chroma(where):
    """{'company': 'TCS', 'section': 'MD&A'} -> Chroma's {'$and': [...]} form."""
    if where is None or len(where) <= 1:
        return where
    return {"$and": [{key: value} for key, value in where.items()]}


def matches(chunk: dict, where) -> bool:
    if where is None:
        return True
    return all(chunk[key] == value for key, value in where.items())


# ===================== Retrievers =====================

def vector_search(question: str, k: int = 5, where=None) -> list:
    result = get_collection().query(query_embeddings=[embed_query(question).tolist()],
                                    n_results=k, where=to_chroma(where))
    return [{"id": cid, "text": text, **meta, "score": 1 - dist}
            for cid, text, meta, dist in zip(result["ids"][0], result["documents"][0],
                                             result["metadatas"][0], result["distances"][0])]


def keyword_search(question: str, k: int = CANDIDATES, where=None) -> list:
    chunks, bm25, _ = _index()
    scores = bm25.get_scores(tokenize(question))
    ids = []
    for i in np.argsort(scores)[::-1]:
        if scores[i] <= 0:
            break                      # sorted descending: nothing useful after this
        if matches(chunks[i], where):
            ids.append(chunks[i]["id"])
            if len(ids) == k:
                break
    return ids


def rrf(*rankings, k: int = RRF_K) -> dict:
    """Reciprocal Rank Fusion: score = sum of 1/(k + rank) across rankings."""
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0) + 1 / (k + rank)
    return scores


def hybrid_search(question: str, k: int = 5, where=None) -> list:
    _, _, by_id = _index()
    vector_ids = [h["id"] for h in vector_search(question, CANDIDATES, where)]
    scores = rrf(vector_ids, keyword_search(question, CANDIDATES, where))
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [{**by_id[cid], "score": scores[cid]} for cid in best]


def search(question: str, k: int = 5, company: str | None = None) -> list:
    """The agent's entry point: hybrid search, optionally limited to one company."""
    return hybrid_search(question, k=k, where={"company": company} if company else None)


# ===================== Small-to-big =====================

def get_page(company: str, pdf_page: int) -> dict | None:
    """All chunks of one page joined back together."""
    chunks, _, _ = _index()
    page_chunks = [c for c in chunks if c["company"] == company and c["pdf_page"] == pdf_page]
    if not page_chunks:
        return None
    return {
        "company": company,
        "section": page_chunks[0]["section"],
        "pdf_page": pdf_page,
        "printed_page": page_chunks[0]["printed_page"],
        "text": "\n\n".join(c["text"] for c in page_chunks),
    }


def expand_to_pages(hits: list, max_pages: int = 4) -> list:
    """Widen hits to their full pages, keeping hit order and the best score per page."""
    pages = []
    for h in hits:
        key = (h["company"], h["pdf_page"])
        if key not in pages:
            pages.append(key)
    expanded = []
    for company, pdf_page in pages[:max_pages]:
        best = next(h for h in hits if h["company"] == company and h["pdf_page"] == pdf_page)
        expanded.append({**get_page(company, pdf_page), "score": best["score"]})
    return expanded


if __name__ == "__main__":
    chunks, _, _ = _index()
    companies = sorted({c["company"] for c in chunks})
    print("Chunks per company:", {n: sum(c["company"] == n for c in chunks) for n in companies})

    q = "What was total revenue in FY26?"
    print(f"\nQ: {q}  (TCS only)")
    for h in search(q, k=3, company="TCS"):
        print(f"  {h['id']:<18} p.{h['printed_page']:<8} {h['section']:<22} score {h['score']:.4f}")

    page = get_page("TCS", 53)
    print(f"\nget_page('TCS', 53): {len(page['text'])} chars" if page else "\nTCS PDF 53 not indexed")
