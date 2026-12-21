import json
import operator
#import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import jsonschema
from google.genai import types
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from copilot.agent import CONFIG, FINAL_CONFIG, TOOLS, execute
from copilot.llm import generate


class AgentState(TypedDict):
    question: str
    messages: Annotated[list[dict], operator.add]
    steps: int
    tokens: int
    answer: str | None
    pending_calls: list[dict]
    seen_calls: list[list[str]]
    partial: bool


SAFE_TOOLS = {"search_report", "get_page", "calculate"}  # reviewed read-only tools; anything else needs a human
MAX_STEPS = 6
TOKEN_BUDGET = 60_000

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
def agent_node(state: AgentState) -> dict:
    print(f"  [agent] step {state['steps'] + 1}")
    out = call_gemini(state["messages"])
    update = {
        "messages": [{"role": "model", "content": out["content"],
                      "text": out["text"], "tool_calls": out["tool_calls"]}],
        "steps": state["steps"] + 1,
        "tokens": state["tokens"] + out["tokens"],
        "pending_calls": out["tool_calls"],
    }
    if not out["tool_calls"]:
        update["answer"] = out["text"]
    return update


def tools_node(state: AgentState, config: RunnableConfig) -> dict:
    thread = config["configurable"]["thread_id"]
    seen = {tuple(k) for k in state["seen_calls"]}
    results = []
    for i, call in enumerate(state["pending_calls"]):
        if call["name"] == "create_review_ticket":
            try:
                jsonschema.validate(call["args"], TICKET_TOOL["parameters"])
                content = {"result": create_review_ticket(call["args"], key=f"{thread}:{state['steps']}:{i}")}
            except jsonschema.ValidationError as e:
                content = {"error": f"Invalid arguments: {e.message}"}
        else:
            content = execute(call, seen)            # agent.py: validation + duplicate detection
        status = "ok" if "error" not in content else f"ERROR {content['error'][:80]}"
        print(f"  [tools] {call['name']}({json.dumps(call['args'])}) -> {status}")
        results.append({"role": "tool", "id": call["id"], "name": call["name"], "content": content})
    return {"messages": results, "pending_calls": [], "seen_calls": [list(k) for k in seen]}


def route_after_agent(state: AgentState) -> Literal["tools", "approval", "force_final", "__end__"]:
    if state["answer"] is not None:
        return END
    if state["steps"] >= MAX_STEPS or state["tokens"] >= TOKEN_BUDGET:
        return "force_final"
    if any(call["name"] not in SAFE_TOOLS for call in state["pending_calls"]):
        return "approval"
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


def force_final_node(state: AgentState) -> dict:
    print("  [force_final] budget reached: answering with tools OFF")
    msgs = list(state["messages"])
    if msgs and msgs[-1]["role"] == "model" and msgs[-1]["tool_calls"]:
        msgs = msgs[:-1]          # tool calls that never ran: Gemini rejects a call with no response
    nudge = {"role": "user", "text": "Step limit reached. Answer now using only the evidence above, "
                                     "and say clearly what you could not find."}
    out = call_gemini(msgs + [nudge], tools_on=False)
    return {"answer": out["text"], "partial": True, "tokens": state["tokens"] + out["tokens"]}


def review_node(state: AgentState) -> dict:
    print("  [review] node starts")
    decision = interrupt({"type": "answer_review", "answer": state["answer"]})
    print(f"  [review] human said: {decision}")
    if decision == "approve":
        return {}
    return {"answer": "Held for a human analyst: the agent could not verify an answer."}


# ---------- wiring ----------
def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("approval", approval_node)
    builder.add_node("force_final", force_final_node)
    builder.add_node("review", review_node)
    builder.add_edge(START, "agent")
    builder.add_edge("tools", "agent")
    builder.add_conditional_edges("agent", route_after_agent, ["tools", "approval", "force_final", END])
    builder.add_edge("force_final", "review")
    builder.add_edge("review", END)
    return builder.compile(checkpointer=checkpointer)


def initial_state(question: str) -> AgentState:
    return {"question": question, "messages": [{"role": "user", "text": question}],
            "steps": 0, "tokens": 0, "answer": None, "pending_calls": [],
            "seen_calls": [], "partial": False}

# ---------- run ----------
def main() -> None:
    p = argparse.ArgumentParser(description="Bank Policy Copilot agent (LangGraph)")
    p.add_argument("thread", nargs="?", help="conversation id, e.g. r6")
    p.add_argument("question", nargs="?", help="the question (for a new thread)")
    p.add_argument("--decision", choices=["approve", "reject"], help="resume a paused thread")
    p.add_argument("--history", action="store_true", help="list the saved checkpoints")
    p.add_argument("--diagram", action="store_true", help="print the graph as Mermaid")
    a = p.parse_args()

    if a.diagram:
        print(build_graph().get_graph().draw_mermaid())
        return
    if not a.thread:
        p.error("give a thread id, e.g.  python -m copilot.agent_graph r6 \"your question\"")

    config = {"configurable": {"thread_id": a.thread}, "recursion_limit": 30}
    with SqliteSaver.from_conn_string("checkpoints.sqlite") as saver:
        graph = build_graph(saver)
        snapshot = graph.get_state(config)          # what is saved for this thread right now

        if a.history:
            for snap in graph.get_state_history(config):
                v = snap.values
                print(f"next={snap.next}  steps={v.get('steps')}  tokens={v.get('tokens')}  "
                      f"messages={len(v.get('messages', []))}")
            return

        if a.decision:
            if not snapshot.interrupts:            # Finding 2: refuse to "approve" nothing
                p.error(f"thread {a.thread} is not waiting for a human (finished, or never started)")
            result = graph.invoke(Command(resume=a.decision), config)
        else:
            if not a.question:
                p.error("give a question for a new thread, or --decision / --history")
            if snapshot.values:                    # Step 3 risk: never reuse a thread
                p.error(f"thread {a.thread} already exists; use a new thread id for a new question")
            result = graph.invoke(initial_state(a.question), config)

        print(f"thread: {a.thread}")
        if "__interrupt__" in result:
            print("PAUSED, waiting for a human:", json.dumps(result["__interrupt__"][0].value, indent=2))
            print(f"resume with: python -m copilot.agent_graph {a.thread} --decision approve   (or reject)")
        else:
            flag = "  [PARTIAL]" if result["partial"] else ""
            print("\nanswer:", result["answer"] + flag)
            print(f"steps: {result['steps']} | tokens: {result['tokens']} | messages: {len(result['messages'])}")

if __name__ == "__main__":
    main()