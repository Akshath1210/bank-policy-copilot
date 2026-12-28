import json
import operator
#import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from dataclasses import dataclass

import jsonschema
from google.genai import types
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langgraph.runtime import Runtime
from langgraph.store.sqlite import SqliteStore

from copilot.agent import CONFIG, FINAL_CONFIG, TOOLS, execute
from copilot.llm import generate
from copilot.mcp_bridge import REPORTS_SERVER, MCPBridge
from copilot.number_check import unsupported_numbers, wrong_units
from copilot.tool_pins import keep_approved




class AgentState(TypedDict):
    question: str
    turn: int
    messages: Annotated[list[dict], operator.add]
    steps: int
    tokens: int
    answer: str | None
    pending_calls: list[dict]
    seen_calls: list[list[str]]
    partial: bool
    summary: str                                      # Day 4: running summary of turns no longer in view
    summarized_upto: int                              # messages before this index are in the summary
    constraints: Annotated[list[str], operator.add]   # pinned instructions: never summarised, never trimmed
    user_id: str
    report_calls: int
    bad_numbers: list[float]

@dataclass
class Context:
    """Per-run facts set by OUR code (from the login / CLI), never by the model."""
    user_id: str
    reports: MCPBridge | None = None


# The ONLY things long-term memory may hold: preferences about HOW to answer, never facts.
PREFERENCES = {
    "default_standard": ["Ind AS", "IFRS"],
    "answer_format": ["short", "detailed", "table"],
    "default_company": ["TCS", "Wipro"],
}


def prefs_namespace(user_id: str) -> tuple[str, ...]:
    return ("users", user_id, "preferences")

PREFIX = "reports__"
REPORT_TOOLS = {}   # filled by set_tools: Gemini's name -> the server's name
SAFE_TOOLS = {PREFIX + "search_reports", PREFIX + "get_page", PREFIX + "get_financials", "calculate"}


MAX_STEPS = 6
TOKEN_BUDGET = 60_000
MAX_REPORT_CALLS = 10
KEEP_TURNS = 2       # Day 4: how many recent questions (with their tool calls and answers) the model sees

# ---------- the side-effecting tool ----------
TICKET_TOOL = {
    "name": "create_review_ticket",
    "description": "Open a ticket for a human policy analyst when the reports cannot answer "
                   "the question or the figures conflict. Has a side effect: needs human approval.",
    "parameters": {"type": "object",
                   "properties": {"summary": {"type": "string"},
                                  "priority": {"type": "string", "enum": ["low", "medium", "high"]}},
                   "required": ["summary", "priority"]},
}
TICKETS = Path("review_tickets.jsonl")


def create_review_ticket(args: dict, key: str) -> dict:
    """Idempotent: the same key never creates two tickets."""
    if TICKETS.exists():
        for line in TICKETS.read_text(encoding="utf-8").splitlines():
            if json.loads(line)["id"] == key:
                return {"ticket_id": key, "status": "already exists"}
    record = {"id": key, **args, "created": datetime.now(timezone.utc).isoformat()}
    with TICKETS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print("  *** TICKET CREATED ***")
    return {"ticket_id": key, "status": "created"}


# ---------- Gemini settings: agent.py's, plus the ticket tool ----------
GRAPH_CONFIG = CONFIG.model_copy(update={
    "tools": [types.Tool(function_declarations=[
        types.FunctionDeclaration(name=t["name"], description=t["description"],
                                  parameters_json_schema=t["parameters"])
        for t in TOOLS + [TICKET_TOOL]])],
    "system_instruction": CONFIG.system_instruction + (
        "\n- If the reports do not contain the answer, you MUST call create_review_ticket "
        "(priority low) BEFORE giving your final answer, then tell the user a ticket was requested."),
})
GRAPH_FINAL_CONFIG = GRAPH_CONFIG.model_copy(update={"tool_config": FINAL_CONFIG.tool_config})

CALCULATE_TOOL = next(t for t in TOOLS if t["name"] == "calculate")


def set_tools(report_tools: list[dict]) -> None:
    """Show Gemini the server's tools plus our two local ones."""
    global GRAPH_CONFIG, GRAPH_FINAL_CONFIG
    REPORT_TOOLS.clear()
    renamed = []
    for t in report_tools:
        new_name = PREFIX + t["name"]
        REPORT_TOOLS[new_name] = t["name"]
        renamed.append({**t, "name": new_name})
    declarations = []
    for t in renamed + [CALCULATE_TOOL, TICKET_TOOL]:
        declarations.append(types.FunctionDeclaration(
            name=t["name"],
            description=t["description"],
            parameters_json_schema=t["parameters"],
        ))
    new_tools = [types.Tool(function_declarations=declarations)]
    GRAPH_CONFIG = GRAPH_CONFIG.model_copy(update={"tools": new_tools})
    GRAPH_FINAL_CONFIG = GRAPH_FINAL_CONFIG.model_copy(update={"tools": new_tools})

# ---------- translator: our plain dicts -> Gemini's format ----------
def to_gemini(messages: list[dict]) -> list[types.Content]:
    contents: list[types.Content] = []

    def add_user_part(part: types.Part) -> None:
        if contents and contents[-1].role == "user":
            contents[-1].parts.append(part)          # keep consecutive user parts in one turn
        else:
            contents.append(types.Content(role="user", parts=[part]))

    for m in messages:
        if m["role"] == "user":
            add_user_part(types.Part(text=m["text"]))
        elif m["role"] == "model":
            contents.append(types.Content.model_validate(m["content"]))  # exact reply, signature included
        elif m["role"] == "tool":
            add_user_part(types.Part(function_response=types.FunctionResponse(
                id=m["id"], name=m["name"], response=m["content"])))
    return contents


def call_gemini(messages: list[dict], tools_on: bool = True) -> dict:
    response = generate(to_gemini(messages), GRAPH_CONFIG if tools_on else GRAPH_FINAL_CONFIG)
    calls = response.function_calls or []
    usage = response.usage_metadata
    return {
        "content": response.candidates[0].content.model_dump(mode="json", exclude_none=True),
        "text": None if calls else (response.text or ""),
        "tool_calls": [{"id": fc.id, "name": fc.name, "args": dict(fc.args or {})} for fc in calls],
        "tokens": (usage.prompt_token_count or 0) + (usage.candidates_token_count or 0)
                  + (usage.thoughts_token_count or 0),
    }


# ---------- nodes ----------

def window_start(messages: list[dict]) -> int:
    """Index where the model's view begins: the KEEP_TURNS-th last question (0 = show everything).
    Cuts only where a question starts, so a tool call is never separated from its result."""
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]   # where each question begins
    return starts[-KEEP_TURNS] if len(starts) > KEEP_TURNS else 0


def trim_for_model(messages: list[dict]) -> list[dict]:
    """The last KEEP_TURNS questions and everything after them. Does NOT change the state."""
    return messages[window_start(messages):]

# ---------- Day 4: running summary + pinned constraints ----------
SUMMARY_CONFIG = types.GenerateContentConfig(system_instruction=(
    "You keep a running summary of an analyst's conversation about company annual reports. "
    "Merge the earlier summary with the new turns. Keep every question asked and every figure "
    "exactly as stated, with its company, fiscal year, accounting standard and page citation. "
    "Do not add facts and do not round numbers. Bullet points, at most 150 words."))

def to_transcript(messages: list[dict]) -> str:
    """Questions, tool calls and answers as plain text. Raw tool results are left out:
    the answers already quote what mattered, and pages of report text would bloat the summary."""
    lines = []
    for m in messages:
        if m["role"] == "user":
            lines.append(f"Analyst asked: {m['text']}")
        elif m["role"] == "model" and m["tool_calls"]:
            lines.append("Assistant called: " + ", ".join(
                f"{c['name']}({json.dumps(c['args'])})" for c in m["tool_calls"]))
        elif m["role"] == "model":
            lines.append(f"Assistant answered: {m['text']}")
    return "\n".join(lines)

def call_summarizer(old_summary: str, transcript: str) -> tuple[str, int]:
    prompt = (f"Earlier summary:\n{old_summary or '(none)'}\n\n"
              f"New turns:\n{transcript}\n\nWrite the updated summary.")
    response = generate(prompt, SUMMARY_CONFIG)
    usage = response.usage_metadata
    return response.text or "", ((usage.prompt_token_count or 0) + (usage.candidates_token_count or 0)
                                 + (usage.thoughts_token_count or 0))

def summarize_node(state: AgentState) -> dict:
    """Runs once at the start of each question. Folds the turns that just left the model's view
    into the summary, so the summary covers exactly what trimming drops."""
    cut = window_start(state["messages"])
    done = state.get("summarized_upto", 0)
    if cut <= done:
        return {}                                       # nothing new has left the view
    print(f"  [summarize] folding messages {done}-{cut - 1} into the summary")
    summary, used = call_summarizer(state.get("summary", ""), to_transcript(state["messages"][done:cut]))
    return {"summary": summary, "summarized_upto": cut, "tokens": state["tokens"] + used}

def build_context(state: AgentState, runtime: Runtime[Context]) -> list[dict]:
    """What the model sees: pinned constraints + saved preferences + summary (if any), then the recent turns."""
    recent = trim_for_model(state["messages"])
    notes = []
    prefs = runtime.store.search(prefs_namespace(runtime.context.user_id)) if runtime.store else []
    if prefs:
        notes.append("Analyst preferences saved from earlier sessions (a pinned instruction overrides them):\n"
                     + "\n".join(f"- {item.key}: {item.value['value']}" for item in prefs))
    if state.get("constraints"):
        notes.append("Pinned instructions from the analyst (always follow):\n"
                     + "\n".join(f"- {c}" for c in state["constraints"]))
    if state.get("summary"):
        notes.append("Summary of earlier turns that are no longer shown:\n" + state["summary"])
    if not notes:
        return recent
    memory = {"role": "user", "text": "[Conversation memory, not a new question]\n\n" + "\n\n".join(notes)}
    return [memory] + recent

def agent_node(state: AgentState, runtime: Runtime[Context]) -> dict:
    context = build_context(state, runtime)
    recent = len(trim_for_model(state["messages"]))
    note = " + memory note" if len(context) > recent else ""
    print(f"  [agent] step {state['steps'] + 1} (model sees {recent} of {len(state['messages'])} messages{note})")
    out = call_gemini(context)
    update = {
        "steps": state["steps"] + 1,
        "tokens": state["tokens"] + out["tokens"],
        "pending_calls": out["tool_calls"],
    }
    if out["tool_calls"]:
        update["messages"] = [{"role": "model", "content": out["content"],
                               "text": out["text"], "tool_calls": out["tool_calls"]}]
    else:
        update["answer"] = out["text"]
    return update
    
def call_report_tool(call: dict, seen: set, reports) -> dict:
    """Run one report tool on the MCP server, unless we already have its result."""
    key = (call["name"], json.dumps(call["args"], sort_keys=True))
    if key in seen:
        return {"error": "Duplicate call: you already have this result. Use it, or answer."}
    reply = reports.call(REPORT_TOOLS[call["name"]], call["args"])
    if "error" not in reply:
        seen.add(key)
    return reply

def tools_node(state: AgentState, config: RunnableConfig, runtime: Runtime[Context]) -> dict:
    thread = config["configurable"]["thread_id"]
    seen = {tuple(k) for k in state["seen_calls"]}
    used = state.get("report_calls", 0)
    results = []
    for i, call in enumerate(state["pending_calls"]):
        if call["name"] == "create_review_ticket":
            try:
                jsonschema.validate(call["args"], TICKET_TOOL["parameters"])
                # content = {"result": create_review_ticket(call["args"], key=f"{thread}:{state['steps']}:{i}")}
                content = {"result": create_review_ticket(call["args"], key=f"{thread}:{state.get('turn', 1)}:{state['steps']}:{i}")}
            except jsonschema.ValidationError as e:
                content = {"error": f"Invalid arguments: {e.message}"}
        elif call["name"] in REPORT_TOOLS and used >= MAX_REPORT_CALLS:
            content = {"error": "Report call limit reached. Answer with the evidence you have."}
        elif call["name"] in REPORT_TOOLS:
            used += 1
            content = call_report_tool(call, seen, runtime.context.reports)        
        elif call["name"] == "calculate":
            content = execute(call, seen)      # agent.py: validation + duplicate detection
        else:
            content = {"error": f"Tool '{call['name']}' is not available."}
        status = "ok" if "error" not in content else f"ERROR {content['error'][:80]}"
        print(f"  [tools] {call['name']}({json.dumps(call['args'])}) -> {status}")
        results.append({"role": "tool", "id": call["id"], "name": call["name"], "content": content})
    return {"messages": results, "pending_calls": [], "seen_calls": [list(k) for k in seen], "report_calls": used}


def route_after_agent(state: AgentState) -> Literal["tools", "approval", "force_final", "check"]:
    if state["answer"] is not None:
        return "check"
    if state["steps"] >= MAX_STEPS or state["tokens"] >= TOKEN_BUDGET:
        return "force_final"
    if any(call["name"] not in SAFE_TOOLS for call in state["pending_calls"]):
        return "approval"
    wants_report = any(call["name"] in REPORT_TOOLS for call in state["pending_calls"])
    if wants_report and state.get("report_calls", 0) >= MAX_REPORT_CALLS:
        return "force_final"
    return "tools"


def approval_node(state: AgentState) -> Command[Literal["tools", "agent"]]:
    print("  [approval] node starts")
    decision = interrupt({"type": "tool_approval", "calls": state["pending_calls"]})
    print(f"  [approval] human said: {decision}")
    if decision == "approve":
        return Command(goto="tools")
    rejected = [{"role": "tool", "id": call["id"], "name": call["name"],
                 "content": {"error": "Rejected by the human reviewer. Do not retry."}}
                for call in state["pending_calls"]]
    return Command(goto="agent", update={"messages": rejected, "pending_calls": []})


def force_final_node(state: AgentState, runtime: Runtime[Context]) -> dict:
    print("  [force_final] budget reached: answering with tools OFF")
    msgs = build_context(state, runtime)
    if msgs and msgs[-1]["role"] == "model" and msgs[-1]["tool_calls"]:
        msgs = msgs[:-1]          # tool calls that never ran: Gemini rejects a call with no response
    nudge = {"role": "user", "text": "Step limit reached. Answer now using only the evidence above, "
                                     "and say clearly what you could not find."}
    out = call_gemini(msgs + [nudge], tools_on=False)
    not_run = [{"role": "tool", "id": call["id"], "name": call["name"],
                "content": {"error": "Not run: the limit was reached."}}
               for call in state["pending_calls"]]
    return {"answer": out["text"], "partial": True, "tokens": state["tokens"] + out["tokens"],
            "messages": not_run, "pending_calls": []}
    
def answer_message(text: str) -> dict:
    return {"role": "model", "content": {"role": "model", "parts": [{"text": text}]},
            "text": text, "tool_calls": []}

def check_node(state: AgentState) -> dict:
    bad = unsupported_numbers(state["answer"], state["messages"])
    bad = bad + wrong_units(state["answer"], state["messages"])
    print(f"  [check] numbers to check: {bad}")
    if bad or state["partial"]:
        return {"bad_numbers": bad}
    return {"bad_numbers": [], "messages": [answer_message(state["answer"])]}


def route_after_check(state: AgentState) -> Literal["review", "__end__"]:
    if state["bad_numbers"] or state["partial"]:
        return "review"
    return END

def review_node(state: AgentState) -> dict:
    print("  [review] node starts")
    decision = interrupt({"type": "answer_review", "answer": state["answer"],
                          "numbers_to_check": state["bad_numbers"]})
    print(f"  [review] human said: {decision}")
    answer = state["answer"]
    if decision != "approve":
        answer = "Held for a human analyst: the agent could not verify an answer."
    return {"answer": answer, "messages": [answer_message(answer)]}
    


# ---------- wiring ----------
def build_graph(checkpointer=None, store=None):
    builder = StateGraph(AgentState, context_schema=Context)
    builder.add_node("summarize", summarize_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("approval", approval_node)
    builder.add_node("force_final", force_final_node)
    builder.add_node("check", check_node)
    builder.add_node("review", review_node)
    builder.add_edge(START, "summarize")
    builder.add_edge("summarize", "agent")
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", "approval", "force_final", "check"])
    builder.add_edge("force_final", "check")
    builder.add_conditional_edges("check", route_after_check, ["review", END])
    builder.add_edge("review", END)
    return builder.compile(checkpointer=checkpointer, store=store)


def new_turn(question: str, turn: int, pins: list[str] | None = None, user_id: str = "akshath") -> dict:
    """Input for one question on a thread. `messages` and `constraints` are APPENDED (operator.add);
    the other fields here are overwritten. Fields NOT listed (summary, summarized_upto) are kept."""
    return {"question": question, "turn": turn, "messages": [{"role": "user", "text": question}],
                "steps": 0, "tokens": 0, "report_calls": 0, "answer": None, "pending_calls": [],
                "seen_calls": [], "partial": False, "constraints": pins or [], "user_id": user_id}

# ---------- run ----------
def main() -> None:
    p = argparse.ArgumentParser(description="Bank Policy Copilot agent (LangGraph)")
    p.add_argument("thread", nargs="?", help="conversation id, e.g. r6")
    p.add_argument("question", nargs="?", help="the question (for a new thread)")
    p.add_argument("--decision", choices=["approve", "reject"], help="resume a paused thread")
    p.add_argument("--history", action="store_true", help="list the saved checkpoints")
    p.add_argument("--diagram", action="store_true", help="print the graph as Mermaid")
    p.add_argument("--pin", action="append", help='pin an instruction for this thread, e.g. --pin "Use Ind AS figures"')
    p.add_argument("--memory", action="store_true", help="show this thread's pinned constraints and summary")
    p.add_argument("--user", default="akshath", help="who is asking (in production: from the login, never typed)")
    p.add_argument("--set-pref", action="append", metavar="NAME=VALUE",
                   help='save a long-term preference, e.g. --set-pref "answer_format=table"')
    p.add_argument("--memories", action="store_true", help="list your saved long-term preferences")
    p.add_argument("--forget", action="append", metavar="NAME", help="delete one saved preference, e.g. --forget answer_format")
    a = p.parse_args()

    if a.diagram:
        print(build_graph().get_graph().draw_mermaid())
        return

    with SqliteStore.from_conn_string("memory.sqlite") as store:
        store.setup()                                   # creates the tables on first use
        for item in a.set_pref or []:
            name, _, value = item.partition("=")
            if value not in PREFERENCES.get(name, []):  # allow-list: unknown names or values are refused
                p.error(f"--set-pref {item!r} not allowed. Allowed: {PREFERENCES}")
            store.put(prefs_namespace(a.user), name, {"value": value, "set_by": a.user, "source": "cli",
                                                      "set_at": datetime.now(timezone.utc).isoformat()})
            print(f"saved preference for {a.user}: {name} = {value}")
        for name in a.forget or []:
            if store.get(prefs_namespace(a.user), name) is None:
                p.error(f"no saved preference {name!r} for {a.user}")
            store.delete(prefs_namespace(a.user), name)
            print(f"forgot preference for {a.user}: {name}")
        if a.memories:
            items = store.search(prefs_namespace(a.user))
            if not items:
                print(f"no saved preferences for {a.user}")
            for item in items:
                v = item.value
                print(f"{item.key} = {v['value']}   (set by {v['set_by']} via {v['source']} at {v['set_at']})")
        if (a.set_pref or a.forget or a.memories) and not a.thread:
            return
        if a.history or a.memory:
            run_thread(p, a, store, None)
            return
        with MCPBridge(REPORTS_SERVER) as reports:
            set_tools(keep_approved(reports.list_tools()))
            run_thread(p, a, store, reports)

def run_thread(p: argparse.ArgumentParser, a: argparse.Namespace, store, reports) -> None:
    if not a.thread:
        p.error("give a thread id, e.g.  python -m copilot.agent_graph r6 \"your question\"")

    config = {"configurable": {"thread_id": a.thread}, "recursion_limit": 30}
    context = Context(user_id=a.user, reports=reports)
    with SqliteSaver.from_conn_string("checkpoints.sqlite") as saver:
        graph = build_graph(saver, store)
        snapshot = graph.get_state(config)          # what is saved for this thread right now
        owner = snapshot.values.get("user_id") if snapshot.values else None
        if owner and owner != a.user and not a.decision:   # approvals are a separate role (maker-checker, Day 25)
            p.error(f"thread {a.thread} belongs to another user")

        if a.history:
            for snap in graph.get_state_history(config):
                v = snap.values
                print(f"next={snap.next}  steps={v.get('steps')}  tokens={v.get('tokens')}  "
                      f"messages={len(v.get('messages', []))}")
            return

        if a.memory:
            v = snapshot.values
            print("pinned constraints:", v.get("constraints") or "(none)")
            print(f"summary (covers messages 0-{v.get('summarized_upto', 0) - 1}):\n{v.get('summary') or '(none)'}")
            return

        if a.decision:
            if not snapshot.interrupts:            # Finding 2: refuse to "approve" nothing
                p.error(f"thread {a.thread} is not waiting for a human (finished, or never started)")
            result = graph.invoke(Command(resume=a.decision), config, context=context)
        else:
            if not a.question:
                p.error("give a question for a new thread, or --decision / --history")
            if snapshot.interrupts:                # Day 4: follow-ups allowed, but not mid-approval
                p.error(f"thread {a.thread} is waiting for a human; resume it with --decision first")
            turn = snapshot.values.get("turn", 1) + 1 if snapshot.values else 1
            result = graph.invoke(new_turn(a.question, turn, a.pin, a.user), config, context=context)

        print(f"thread: {a.thread}")
        if "__interrupt__" in result:
            print("PAUSED, waiting for a human:", json.dumps(result["__interrupt__"][0].value, indent=2))
            print(f"resume with: python -m copilot.agent_graph {a.thread} --decision approve   (or reject)")
        else:
            flag = "  [PARTIAL]" if result["partial"] else ""
            print("\nanswer:", result["answer"] + flag)
            print(f"turn: {result['turn']} | steps: {result['steps']} | tokens: {result['tokens']} "
                  f"| messages: {len(result['messages'])}")


if __name__ == "__main__":
    main()