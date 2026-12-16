"""
Stage 2 of the pipeline: page JSON -> chunks -> embeddings -> Chroma.
Cheap and repeatable: the index is a derived artifact, rebuild it any time.

Run:  python -m copilot.ingest            # chunk + embed + index all companies
      python -m copilot.ingest --dry-run  # chunk only, print counts (fast)
"""
import sys

from copilot.companies import COMPANIES, load_pages
from copilot.embeddings import MAX_TOKENS, embed_texts, text_for_embedding, token_count
from copilot.vectorstore import META_KEYS, get_collection

MAX_CHARS = 1000   # one setting for all chunking; keeps chunks under BGE's 512-token limit


# ===================== Chunking (was R5) =====================

def split_long(para: str, max_chars: int = MAX_CHARS) -> list:
    """Split an over-long paragraph; for tables, repeat the header row in every piece."""
    lines = para.split("\n")
    table_rows = [i for i, line in enumerate(lines) if line.startswith("|")]
    if table_rows:
        t = table_rows[0]
        header = lines[:t + 2]          # lines before the table + header row + |---| row
        body = lines[t + 2:]
    else:
        header = []
        body = lines
    pieces = []
    current = header[:]
    for line in body:
        if len("\n".join(current + [line])) > max_chars and len(current) > len(header):
            pieces.append("\n".join(current))
            current = header[:] + [line]
        else:
            current.append(line)
    if len(current) > len(header):
        pieces.append("\n".join(current))
    return pieces


def chunk_page(text: str, max_chars: int = MAX_CHARS) -> list:
    """Pack paragraphs into chunks of at most max_chars."""
    paragraphs = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) > max_chars:
            paragraphs.extend(split_long(para, max_chars))
        else:
            paragraphs.append(para)
    chunks = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            current = para
        else:
            current = current + "\n\n" + para if current else para
    if current:
        chunks.append(current)
    return chunks


def build_chunks(company: str, max_chars: int = MAX_CHARS) -> list:
    chunks = []
    for page in load_pages(company):
        for n, text in enumerate(chunk_page(page["text"], max_chars)):
            chunks.append({
                "id": f"{company}::p{page['pdf_page']}::{n}",
                "company": company,
                "section": page["section"],
                "pdf_page": page["pdf_page"],
                "printed_page": page["printed_page"],
                "text": text,
            })
    return chunks


# ===================== Indexing (was R6) =====================

def index_company(company: str) -> int:
    chunks = build_chunks(company)
    texts = [text_for_embedding(c) for c in chunks]

    too_long = [(c["id"], n) for c, t in zip(chunks, texts) if (n := token_count(t)) > MAX_TOKENS]
    if too_long:
        print(f"WARNING: {len(too_long)} chunks over {MAX_TOKENS} tokens (will be truncated):", too_long)

    # Embed FIRST, then replace. If embedding fails, the old index for this company survives.
    vectors = embed_texts(texts)

    collection = get_collection()
    collection.delete(where={"company": company})     # removes chunks that no longer exist
    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{k: c[k] for k in META_KEYS} for c in chunks],
    )
    print(f"{company}: {len(chunks)} chunks indexed | collection total: {collection.count()}")
    return len(chunks)


if __name__ == "__main__":
    if "--dry-run" in sys.argv:
        total = 0
        for company in COMPANIES:
            chunks = build_chunks(company)
            longest = max(len(c["text"]) for c in chunks)
            print(f"{company}: {len(chunks)} chunks, longest {longest} chars")
            total += len(chunks)
        print(f"Total: {total} chunks")
    else:
        print("Items already in collection:", get_collection().count())
        for company in COMPANIES:
            index_company(company)
