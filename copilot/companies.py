# copilot/companies.py
import json
from copilot.config import FOLDER

COMPANIES = {
    "TCS": {
        "file": "tcs_fy26.pdf",
        "spreads": (3, 33, -4),   # PDF 3-33 hold 2 printed pages; first printed = 2*pdf - 4
        "offset": 30,             # single pages: printed = pdf + 30
        "sections": {
            "Leadership letters": (4, 9),
            "AI strategy": (10, 18),
            "Business model": (23, 24),
            "MD&A": (53, 70),
            "Financial statements": (166, 172),
        },
    },
    "Wipro": {
        "file": "wipro_fy26.pdf",
        "spreads": (3, 29, -4),
        "offset": 26,
        "sections": {
            "Overview": (3, 4),
            "AI strategy": (11, 13),
            "Leadership letters": (20, 21),
            "MD&A": (22, 28),
            "Business model": (29, 29),
            "Investor returns": (44, 45),
            "Risk management": (86, 95),
            "Financial statements": (282, 291),   # Ind AS consolidated, printed 308-317
        },
    },
}


def printed_pages(pdf_page: int, cfg: dict) -> str:
    spreads = cfg["spreads"]
    if spreads and spreads[0] <= pdf_page <= spreads[1]:
        first = 2 * pdf_page + spreads[2]
        return f"{first}-{first + 1}"
    return str(pdf_page + cfg["offset"])


def pages_path(company: str):
    return FOLDER / f"{company.lower()}_pages.json"


def load_pages(company: str) -> list:
    path = pages_path(company)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_pages(company: str, pages: list) -> None:
    with open(pages_path(company), "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":   # quick check: python -m copilot.companies
    for name, cfg in COMPANIES.items():
        total = sum(end - start + 1 for start, end in cfg["sections"].values())
        print(f"{name}: {total} PDF pages")
    for p in [3, 20, 29, 30, 86, 282]:
        print("Wipro PDF", p, "→ printed", printed_pages(p, COMPANIES["Wipro"]))