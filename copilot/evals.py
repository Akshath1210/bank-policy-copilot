"""Run a fixed set of questions through the agent and score each run."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from copilot.agent_graph import Context, build_graph, new_turn, set_tools
from copilot.mcp_bridge import REPORTS_SERVER, MCPBridge
from copilot.tool_pins import keep_approved

RUNS = 3

CASES = [
    {"name": "compare",
     "question": "Compare the FY 2026 revenue growth of TCS and Wipro",
     "must_say": ["4.58", "3.97"],
     "must_call": ["reports__get_financials"],
     "max_tokens": 8000},
    {"name": "lookup",
     "question": "What was TCS's revenue from operations in FY 2026?",
     "must_say": ["267,021"],
     "must_call": ["reports__get_financials"],
     "max_tokens": 5000},
    {"name": "forecast",
     "question": "What is TCS's revenue forecast for FY 2030?",
     "must_say": [],
     "must_call": ["create_review_ticket"],
     "max_tokens": 15000},
]


def tools_called(messages: list[dict]) -> list[str]:
    """The names of all the tools the model asked for, in order."""
    names = []
    for m in messages:
        if m["role"] == "model":
            for call in m["tool_calls"]:
                names.append(call["name"])
    return names


def score(case: dict, result: dict) -> dict:
    """Three yes/no checks: the answer, the path and the cost."""
    called = tools_called(result["messages"])
    return {
        "answer": all(text in result["answer"] for text in case["must_say"]),
        "path": all(name in called for name in case["must_call"]),
        "cost": result["tokens"] <= case["max_tokens"],
    }

def run_case(graph, case: dict, run: int, reports) -> dict:
    """Ask one question on a fresh thread. Every human pause is answered with 'reject'."""
    config = {"configurable": {"thread_id": f"{case['name']}-{run}"}, "recursion_limit": 30}
    context = Context(user_id="eval", reports=reports)
    result = graph.invoke(new_turn(case["question"], turn=1, user_id="eval"), config, context=context)
    while "__interrupt__" in result:
        result = graph.invoke(Command(resume="reject"), config, context=context)
    return result


def main() -> None:
    rows = []
    with MCPBridge(REPORTS_SERVER) as reports:
        set_tools(keep_approved(reports.list_tools()))
        graph = build_graph(InMemorySaver())
        for case in CASES:
            for run in range(1, RUNS + 1):
                print(f"\n=== {case['name']} run {run}")
                result = run_case(graph, case, run, reports)
                print("ANSWER:", result["answer"])
                rows.append((case["name"], run, score(case, result), result["steps"], result["tokens"]))

    print("\n=== SUMMARY")
    for name, run, marks, steps, tokens in rows:
        print(name, run, marks, "steps:", steps, "tokens:", tokens)


if __name__ == "__main__":
    main()