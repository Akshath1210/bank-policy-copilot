"""A human reviews the server's tools and approves them.  python -m copilot.approve_tools"""
from copilot.mcp_bridge import REPORTS_SERVER, MCPBridge
from copilot.tool_pins import save_approved

with MCPBridge(REPORTS_SERVER) as reports:
    tools = reports.list_tools()

for t in tools:
    print("\nTOOL:", t["name"])
    print(t["description"])
    print("PARAMETERS:", t["parameters"])

if input("\nType yes to approve these tools: ") == "yes":
    save_approved(tools)
    print("Approved and saved.")
else:
    print("Nothing saved.")