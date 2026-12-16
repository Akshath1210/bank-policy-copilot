"""
Stage 1 of the pipeline: PDF -> page text JSON (annual_reports/<company>_pages.json).

Expensive (one Gemini call per page) and run rarely. The JSONs are committed to the
repo, so ingest.py never needs this to run.

Run:  python -m copilot.extract TCS
"""
import random
import re
import sys
import time

import pymupdf
from google import genai
from google.genai import errors, types

from copilot.companies import COMPANIES, load_pages, printed_pages, save_pages
from copilot.config import FIX_MODEL, FOLDER, GEMINI_API_KEY, MODEL

client = genai.Client(api_key=GEMINI_API_KEY)

# ===================== Transcription (was R3) =====================

TRANSCRIBE_PROMPT = """You are transcribing one page of a company annual report.

Rules:
- Write out ALL the text on the page, word for word. Do not summarise.
- The page may have several columns. Read each column top to bottom, left column first.
- Write each table as a markdown table.
- Every table must have exactly ONE header row, and every row must have the same number of cells as the header. If the original table has a header spread over several rows, merge it into one row, e.g. "Revenue FY 2026", "Revenue FY 2025", "YoY Growth %".
- Skip repeated page furniture: running headers, footers, page numbers, and navigation bars (e.g. "Corporate Overview Statutory Reports Financial Statements").
- For a chart or image, write one line: [Chart: what it shows] or [Image: what it shows].
- Output only the transcription, with no comments before or after it."""

RETRYABLE = {429, 500, 502, 503, 504}   # rate limit + server errors; a 400 won't fix itself


def clean_text(text: str) -> str:
    """Remove Private Use Area characters (icon fonts)."""
    return re.sub(r"[-]", "", text)


def transcribe_page(doc, pdf_page: int, model: str = MODEL) -> str:
    part = pymupdf.open()
    part.insert_pdf(doc, from_page=pdf_page - 1, to_page=pdf_page - 1)
    pdf_bytes = part.tobytes()
    part.close()
    response = client.models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                  TRANSCRIBE_PROMPT],
        config=types.GenerateContentConfig(temperature=0),
    )
    return clean_text(response.text or "")


def transcribe_with_retry(doc, pdf_page: int, model: str = MODEL,
                          attempts: int = 3, wait: int = 30):
    """Retry only retryable errors, with exponential backoff + jitter."""
    for attempt in range(attempts):
        try:
            return transcribe_page(doc, pdf_page, model=model)
        except errors.APIError as e:
            if e.code not in RETRYABLE:
                print(f"  PDF {pdf_page}: error {e.code} (not retryable): {e}")
                return None
            delay = wait * 2 ** attempt + random.uniform(0, 5)
            print(f"  PDF {pdf_page}: error {e.code}, waiting {delay:.0f}s (attempt {attempt + 1})")
            time.sleep(delay)
    return None


def transcribe_company(company: str) -> list:
    cfg = COMPANIES[company]
    pages = load_pages(company)
    done = {p["pdf_page"] for p in pages}
    print(f"{company}: {len(done)} pages already done")

    with pymupdf.open(FOLDER / cfg["file"]) as doc:
        for section, (start, end) in cfg["sections"].items():
            for pdf_page in range(start, end + 1):
                if pdf_page in done:
                    continue
                text = transcribe_with_retry(doc, pdf_page)
                if text is None:
                    print(f"  PDF {pdf_page}: failed, skipping")
                    continue
                pages.append({
                    "company": company,
                    "section": section,
                    "pdf_page": pdf_page,
                    "printed_page": printed_pages(pdf_page, cfg),
                    "text": text,
                })
                save_pages(company, pages)          # save after every page: resumable
                print(f"{company} | {section} | PDF {pdf_page} | {len(text)} chars")
                time.sleep(5)

    pages.sort(key=lambda p: p["pdf_page"])
    save_pages(company, pages)
    return pages


# ===================== Quality checks and repair (was R4) =====================

def table_problems(text: str) -> int:
    """Count markdown tables whose rows have unequal cell counts."""
    problems = 0
    cell_counts = []
    for line in text.split("\n") + [""]:
        line = line.strip()
        if line.startswith("|"):
            cell_counts.append(line.strip("|").count("|") + 1)
        else:
            if cell_counts and len(set(cell_counts)) > 1:
                problems += 1
            cell_counts = []
    return problems


ALLOWED = set("₹’‘“”–—•…©®™℠°×€£≈¹²³⁴⁵⁶⁷⁸⁹⁰")


def odd_chars(text: str) -> list:
    """Non-ASCII characters outside the allowed set: a sign of garbled extraction."""
    return [ch for ch in text if ord(ch) > 127 and ch not in ALLOWED]


def notes_shifted(text: str) -> int:
    """Rows where a value has slipped into the 'Notes' column."""
    shifted = 0
    notes_col = None
    for line in text.split("\n"):
        line = line.strip()
        if not line.startswith("|"):
            notes_col = None
            continue
        cells = [x.strip() for x in line.strip("|").split("|")]
        if "Notes" in cells:
            notes_col = cells.index("Notes")
        elif notes_col is not None and notes_col < len(cells) and "," in cells[notes_col]:
            shifted += 1
    return shifted


def page_ok(text: str) -> bool:
    return (table_problems(text) == 0
            and len(odd_chars(text)) <= 3
            and notes_shifted(text) == 0)


def fix_table_block(rows: list) -> list:
    cells = [[x.strip() for x in row.strip().strip("|").split("|")] for row in rows]
    width = max(len(c) for c in cells)

    header_missing = width - len(cells[0])
    notes_col = cells[0].index("Notes") + header_missing if "Notes" in cells[0] else None

    fixed = []
    for i, c in enumerate(cells):
        missing = width - len(c)
        if missing > 0:
            if i == 0:
                c = ["Item"] * missing + c
            elif set("".join(c)) <= set("-: "):
                c = c + ["---"] * missing
            elif notes_col is not None:
                c = c[:notes_col] + [""] * missing + c[notes_col:]
            else:
                c = c + [""] * missing
        fixed.append("| " + " | ".join(c) + " |")
    return fixed


def fix_tables(text: str) -> str:
    out = []
    block = []
    for line in text.split("\n") + [""]:
        if line.strip().startswith("|"):
            block.append(line)
        else:
            if block:
                out.extend(fix_table_block(block))
                block = []
            out.append(line)
    return "\n".join(out[:-1])


def repair_company(company: str) -> list:
    cfg = COMPANIES[company]
    pages = load_pages(company)

    bad = [p["pdf_page"] for p in pages if not page_ok(p["text"])]
    print(f"{company}: pages needing repair: {bad}")

    with pymupdf.open(FOLDER / cfg["file"]) as doc:
        for p in pages:
            if p["pdf_page"] not in bad:
                continue
            new_text = transcribe_with_retry(doc, p["pdf_page"], model=FIX_MODEL)
            if new_text is not None and page_ok(new_text):
                p["text"] = new_text
                print(f"  PDF {p['pdf_page']}: fixed by stronger model")
            else:
                p["text"] = fix_tables(p["text"])
                print(f"  PDF {p['pdf_page']}: code repair applied, please eyeball it")
            time.sleep(5)

    save_pages(company, pages)
    print("Still not OK:", [p["pdf_page"] for p in pages if not page_ok(p["text"])])
    return pages


if __name__ == "__main__":
    # python -m copilot.extract TCS      -> transcribe missing pages, then repair
    # python -m copilot.extract check    -> quick self-test of the garbled-text check
    arg = sys.argv[1] if len(sys.argv) > 1 else "check"
    if arg == "check":
        print(odd_chars("amounting to ₹ 1,388 crore"))      # clean -> []
        print(odd_chars("aŵountinŐ to ₹ 1͕3ϴϴ Đrore"))       # garbled -> odd characters
    else:
        transcribe_company(arg)
        repair_company(arg)
