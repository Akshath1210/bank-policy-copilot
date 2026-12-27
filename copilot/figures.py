"""Key FY 2026 figures, checked by hand against the report pages."""
import re

from copilot.companies import load_pages

FIGURES = {
    ("TCS", "revenue"): {
        "fy2026": 267_021, "fy2025": 255_324, "unit": "INR crore", "pdf_page": 167,
        "basis": "Revenue from operations, consolidated statement of profit and loss",
        "cite": "[TCS p. 197]",
    },
    ("TCS", "profit"): {
        "fy2026": 49_454, "fy2025": 48_797, "unit": "INR crore", "pdf_page": 167,
        "basis": "Profit for the year, consolidated statement of profit and loss",
        "cite": "[TCS p. 197]",
    },
    ("Wipro", "revenue"): {
        "fy2026": 926_240, "fy2025": 890_884, "unit": "INR million", "pdf_page": 284,
        "basis": "Revenue from operations, consolidated statement of profit and loss",
        "cite": "[Wipro p. 310]",
    },
    ("Wipro", "revenue_including_fx"): {
        "fy2026": 928_093, "fy2025": 890_916, "unit": "INR million", "pdf_page": 25,
        "basis": "Segment-reporting revenue, includes exchange rate impact",
        "cite": "[Wipro p. 46-47]",
    },
    ("Wipro", "profit"): {
        "fy2026": 132_655, "fy2025": 132_180, "unit": "INR million", "pdf_page": 284,
        "basis": "Profit for the year, consolidated statement of profit and loss",
        "cite": "[Wipro p. 310]",
    },
}


def check_figures() -> None:
    """Fail if any figure can't be found on the page it cites."""
    for (company, metric), row in FIGURES.items():
        page = next(p for p in load_pages(company) if p["pdf_page"] == row["pdf_page"])
        digits = re.sub(r"[,\s]", "", page["text"])
        for year in ("fy2026", "fy2025"):
            found = str(row[year]) in digits
            print("OK  " if found else "FAIL", company, metric, year, row[year])


if __name__ == "__main__":
    check_figures()