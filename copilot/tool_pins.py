"""Remember which tool definitions a human approved, and notice if they change."""
import hashlib
import json
from pathlib import Path

PINS_FILE = Path("approved_tools.json")

def fingerprint(tool: dict) -> str:
    """A short code for a tool's name, description and parameters."""
    text = json.dumps(tool, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def save_approved(tools: list[dict]) -> None:
    """Record the tools a human has just reviewed."""
    approved = {t["name"]: fingerprint(t) for t in tools}
    PINS_FILE.write_text(json.dumps(approved, indent=2), encoding="utf-8")

def keep_approved(tools: list[dict]) -> list[dict]:
    """Return only the tools that still match what was approved."""
    approved = json.loads(PINS_FILE.read_text(encoding="utf-8"))
    kept = []
    for t in tools:
        if t["name"] not in approved:
            print("  [security] BLOCKED new tool:", t["name"])
        elif fingerprint(t) != approved[t["name"]]:
            print("  [security] BLOCKED changed tool:", t["name"])
        else:
            kept.append(t)
    return kept