"""Check that every number in an answer came from a tool result."""
import re
import json

CITATION = re.compile(r"\[[^\[\]]*p\.[^\[\]]*\]")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
YEARS = {2025, 2026}
AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?) (crore|million|billion)")


def find_numbers(text: str) -> set[float]:
    """All the numbers in a text, without the page citations."""
    text = CITATION.sub("", text)
    return {float(n.replace(",", "")) for n in NUMBER.findall(text)}

def known_numbers(messages: list[dict]) -> set[float]:
    """Numbers the agent is allowed to use: from the user's questions and the tool results."""
    known = set()
    for m in messages:
        if m["role"] == "user":
            known |= find_numbers(m["text"])
        elif m["role"] == "tool" and "result" in m["content"]:
            result = m["content"]["result"]
            if m["name"] == "calculate":
                result = result["result"]
            known |= find_numbers(json.dumps(result, ensure_ascii=False))
    return known

def unsupported_numbers(answer: str, messages: list[dict]) -> list[float]:
    """Numbers in the answer that no tool result supports."""
    known = known_numbers(messages)
    rounded = {round(k, places) for k in known for places in (0, 1, 2)}
    bad = []
    for n in find_numbers(answer):
        if n in YEARS or (n <= 10 and n == int(n)):
            continue
        if n not in known and n not in rounded:
            bad.append(n)
    return sorted(bad)

def find_amounts(text: str) -> set[tuple[float, str]]:
    """Every number that is followed by a unit, e.g. (89088.4, "crore")."""
    return {(float(n.replace(",", "")), unit) for n, unit in AMOUNT.findall(text)}


def wrong_units(answer: str, messages: list[dict]) -> list[str]:
    """Amounts whose number came from a tool, but with a different unit."""
    known = set()
    for m in messages:
        if m["role"] == "tool" and "result" in m["content"]:
            known |= find_amounts(json.dumps(m["content"]["result"], ensure_ascii=False))
    known_values = {number for number, unit in known}
    bad = []
    for number, unit in find_amounts(answer):
        if number in known_values and (number, unit) not in known:
            bad.append(f"{number} {unit}")
    return sorted(bad)

if __name__ == "__main__":
    messages = [{"role": "tool", "name": "reports__get_financials", "content": {"result": {
        "fy2025_text": "₹890,884 million (₹89,088.4 crore)"}}}]
    n2 = "compared to ₹89,088.4 million (₹89,088.4 crore) in FY 2025"
    n3 = "compared to ₹890,884 million (₹89,088.4 crore) in FY 2025"
    print("n2:", unsupported_numbers(n2, messages), wrong_units(n2, messages))
    print("n3:", unsupported_numbers(n3, messages), wrong_units(n3, messages))