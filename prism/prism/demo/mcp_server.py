"""Demo: FastMCP server entry point — lists tools/resources, then starts server.

Introspects the server to show what's registered before handing off to the
FastMCP stdio transport loop.

Usage:
    python -m prism.demo.mcp_server
"""

from __future__ import annotations

import asyncio

from prism.mcp.server import create_server

_SEP = "─" * 60


async def _describe_server() -> None:
    """Print tool and resource names registered on the server."""
    mcp = create_server()

    tool_items = await mcp.list_tools()
    resource_items = await mcp.list_resources()

    tool_names = sorted(t.name for t in tool_items)
    resource_names = sorted(str(r.uri) for r in resource_items)

    print(f"Server name : {mcp.name}")  # type: ignore[attr-defined]
    print(f"\nAvailable tools ({len(tool_names)}):")
    for name in tool_names:
        print(f"  - {name}")

    print(f"\nAvailable resources ({len(resource_names)}):")
    for uri in resource_names:
        print(f"  - {uri}")


def main() -> None:
    print("=== Prism MCP Server ===\n")

    asyncio.run(_describe_server())

    print(f"\n{_SEP}")
    print("Starting server on stdio transport...")
    print("(Connect an MCP client or press Ctrl-C to exit)")
    print(_SEP)

    mcp = create_server()
    mcp.run()


if __name__ == "__main__":
    main()
