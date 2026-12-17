"""
The fixed RAG workflow: retrieve -> expand to pages -> answer with citations.
This is a WORKFLOW (the path is fixed in code). agent.py is the AGENT version
(the model decides which tools to call). Compare them on the same questions.

Run:  python -m copilot.rag "your question"
      python -m copilot.rag "your question" --company TCS
      python -m copilot.rag "your question" --compare
"""
import sys

from google.genai import types

from copilot.llm import generate
from copilot.retrieval import expand_to_pages, hybrid_search

# Domain rules, shared with the agent's system prompt (single source of truth)
ANSWER_RULES = """- Sources may come from different companies. Always say which company each fact belongs to.
- After every fact or number, cite its source in square brackets, e.g. [2].
- Copy numbers exactly as written, with their units (₹ crore, ₹ million, %, US$).
- Companies may report in different units (e.g. TCS in ₹ crore, Wipro in ₹ million; 1 crore = 10 million). When comparing companies, state each figure in its original unit, then convert both to the same unit and show the conversion.
- For comparison questions, end with a one-sentence direct comparison (e.g. which is larger, which grew faster). Compare like with like: reported with reported, constant currency with constant currency. If a figure is available for one company but not the other, say so.
- Wipro publishes figures under two accounting standards, IFRS and Ind AS, and they differ slightly (e.g. FY 2026 revenue ₹928,093 million under IFRS vs ₹926,240 million under Ind AS). Never mix the two in one comparison or growth calculation: take the current-year and prior-year figures from the same statement, and say which standard you used. Neither figure is "excluding exchange rate fluctuations" unless the source says so in those words. If you cannot find both years under the same standard within two searches, answer with what you have and state the limitation, instead of searching further.
- When you give a number, state which financial year it belongs to (e.g. FY 2026).
- If the sources do not contain the answer at all, say: "The report sections I have don't cover this." If they only partly answer it, answer what they cover and say briefly what is missing.
- Be concise: a short paragraph or a few bullet points."""

SYSTEM = f"""You are a financial analyst assistant answering questions about company annual reports.

Rules:
- Use ONLY the numbered sources provided. Do not use outside knowledge.
{ANSWER_RULES}"""


def source_label(n: int, h: dict) -> str:
    return f"[{n}] {h['company']} · {h['section']} · p. {h['printed_page']}"


def build_context(hits: list) -> str:
    return "\n\n---\n\n".join(f"{source_label(n, h)}\n{h['text']}"
                              for n, h in enumerate(hits, start=1))


def answer(question: str, hits: list) -> dict:
    """Returns the answer and its sources (no printing: callers decide how to show it)."""
    if not hits:
        return {"text": "The report sections I have don't cover this.", "sources": []}
    prompt = f"Sources:\n\n{build_context(hits)}\n\nQuestion: {question}"
    response = generate(
        prompt, types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0)
    )
    usage = response.usage_metadata
    return {
        "text": response.text,
        "sources": [{"label": source_label(n, h), "score": h["score"]}
                    for n, h in enumerate(hits, start=1)],
        "tokens": {"in": usage.prompt_token_count, "out": usage.candidates_token_count},
    }


def ask(question: str, k: int = 5, where=None, expand: bool = True) -> dict:
    hits = hybrid_search(question, k=k, where=where)
    if expand:
        hits = expand_to_pages(hits)
    return answer(question, hits)


def ask_compare(question: str, companies=("TCS", "Wipro"), k_each: int = 3, where=None) -> dict:
    hits = []
    for company in companies:
        hits += hybrid_search(question, k=k_each, where={**(where or {}), "company": company})
    hits = expand_to_pages(hits, max_pages=3 * len(companies))
    return answer(question, hits)


def show(result: dict) -> None:
    print(result["text"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  {s['label']}  (score {s['score']:.4f})")
    if "tokens" in result:
        print(f"\nTokens: {result['tokens']['in']} in, {result['tokens']['out']} out")


if __name__ == "__main__":
    argv = sys.argv[1:]
    company = argv[argv.index("--company") + 1] if "--company" in argv else None
    args = [a for a in argv if not a.startswith("--") and a != company]
    question = args[0] if args else \
        "Excluding 'Others', which named industry vertical grew fastest for TCS?"
    if "--compare" in sys.argv:
        show(ask_compare(question))
    elif company:
        show(ask(question, where={"company": company}))
    else:
        show(ask(question))
