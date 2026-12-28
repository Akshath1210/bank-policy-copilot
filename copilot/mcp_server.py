"""
MCP server for the annual reports. It owns the search index and knows nothing about the LLM.

Run by a client over stdio:  python -m copilot.mcp_server
"""
from typing import Annotated, Any, Literal
from copilot.figures import FIGURES

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from copilot.retrieval import get_page as fetch_page
from copilot.retrieval import search

Company = Literal["TCS", "Wipro"]
Metric = Literal["revenue", "revenue_including_fx", "profit"]

mcp = MCPServer("reports")


@mcp.tool()
def search_reports(
    query: str,
    company: Company | None = None,
    k: Annotated[int, Field(ge=1, le=8)] = 5,
) -> list[dict[str, Any]]:
    """Hybrid search over the TCS and Wipro FY 2026 annual reports.

    Returns the top-k chunks with a citation. For a question about two
    companies, search each company separately.
    """
    hits = search(query, k=k, company=company)
    return [
        {
            "chunk_id": h["id"],
            "company": h["company"],
            "section": h["section"],
            "printed_page": h["printed_page"],
            "pdf_page": h["pdf_page"],
            "text": h["text"],
            "cite": f"[{h['company']} p. {h['printed_page']}]",
        }
        for h in hits
    ]


@mcp.tool()
def get_page(
    company: Company,
    pdf_page: Annotated[int, Field(ge=1)],
) -> dict[str, Any]:
    """Fetch the full text of one report page. Use the pdf_page from a search result."""
    page = fetch_page(company, pdf_page)
    if page is None:
        raise ToolError(f"{company} PDF page {pdf_page} is not in the index.")
    return page

def amount_text(value: int, unit: str) -> str:
    """The amount with its unit, ready to copy into an answer."""
    if unit == "INR crore":
        return f"₹{value:,} crore"
    return f"₹{value:,} million (₹{value / 10:,.10g} crore)"

@mcp.tool()
def get_financials(company: Company, metric: Metric) -> dict[str, Any]:
    """Get a checked FY 2026 figure, the FY 2025 figure and the growth rate.

    Prefer this over search_reports for revenue and profit. Use "revenue"
    unless the user asks for revenue including exchange rate impact.
    """
    row = FIGURES.get((company, metric))
    if row is None:
        available = [m for c, m in FIGURES if c == company]
        raise ToolError(f"No {metric} for {company}. Available: {available}")
    growth = (row["fy2026"] - row["fy2025"]) / row["fy2025"] * 100
    return {"company": company, "metric": metric, **row,
            "growth_pct": round(growth, 2),
            "fy2026_text": amount_text(row["fy2026"], row["unit"]),
            "fy2025_text": amount_text(row["fy2025"], row["unit"])}
    
if __name__ == "__main__":
    mcp.run()