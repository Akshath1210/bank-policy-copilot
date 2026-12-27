"""Lets our ordinary (sync) agent use an MCP server, whose client is async."""
import sys

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters

REPORTS_SERVER = StdioServerParameters(
    command=sys.executable,
    args=["-m", "copilot.mcp_server"],
)


class MCPBridge:
    def __init__(self, server):
        self.server = server

    def __enter__(self):
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        self._client_cm = self._portal.wrap_async_context_manager(
            Client(self.server, read_timeout_seconds=120)
        )
        self._client = self._client_cm.__enter__()
        return self

    def __exit__(self, *error):
        self._client_cm.__exit__(*error)
        self._portal_cm.__exit__(*error)

    def list_tools(self) -> list[dict]:
        """Same shape as TOOLS in agent.py."""
        listing = self._portal.call(self._client.list_tools)
        return [
            {"name": t.name, "description": t.description, "parameters": t.input_schema}
            for t in listing.tools
        ]

    def call(self, name: str, args: dict) -> dict:
        """Same shape as execute() in agent.py: {"result": ...} or {"error": ...}."""
        try:
            reply = self._portal.call(self._client.call_tool, name, args)
        except Exception as e:
            return {"error": f"MCP call failed: {type(e).__name__}"}
        if reply.is_error:
            return {"error": reply.content[0].text}
        data = reply.structured_content
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        return {"result": data}

    # def call(self, name: str, args: dict) -> dict:
    #     """Same shape as execute() in agent.py: {"result": ...} or {"error": ...}."""
    #     print("\n===== call() starts =====")
    #     print("name =", name)
    #     print("args =", args)
    #     try:
    #         reply = self._portal.call(self._client.call_tool, name, args)
    #     except Exception as e:
    #         print("PART 2: no reply came back:", type(e).__name__)
    #         return {"error": f"MCP call failed: {type(e).__name__}"}
    #     print("reply.is_error =", reply.is_error)
    #     if reply.is_error:
    #         print("PART 3: the tool refused")
    #         return {"error": reply.content[0].text}
    #     data = reply.structured_content
    #     print("PART 4: it worked")
    #     print("type of data =", type(data).__name__)
    #     print("keys of data =", set(data))
    #     print("************************************")
    #     print(data)
    #     if isinstance(data, dict) and set(data) == {"result"}:
    #         data = data["result"]
    #         print("opened the box, now data is a", type(data).__name__, "with", len(data), "items")
    #     return {"result": data}