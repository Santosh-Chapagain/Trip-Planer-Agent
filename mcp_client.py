import asyncio
import json
import logging
import os
import sys

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

# Shows each search in the server terminal, to check what the agents found
logger = logging.getLogger("uvicorn.error")

# Connects to Tavily's MCP server
client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": "https://mcp.tavily.com/mcp/",
            "headers": {"Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}"},
        },
        "nepal": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["custom_nepal_mcp.py"],
            "env": {
                "OPENWEATHER_API_KEY": f"{os.getenv('OPENWEATHER_API_KEY')}"
            }
        },
        "expense": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["expense_mcp.py"],
            "env": {
                "DATABASE_URL": f"{os.getenv('DATABASE_URL')}"
            }
        }
    }
)


async def search_with_mcp(query, domains):
    tools = await client.get_tools(server_name="tavily")
    search_tool = next(tool for tool in tools if tool.name == "tavily_search")
    args = {"query": query, "max_results": 5}
    if domains:
        args["include_domains"] = domains  # only search these websites
    return await search_tool.ainvoke(args)


# Search results with their links: [{"title", "url", "content"}, ...]
def tavily_results(query, domains=None):
    result = asyncio.run(search_with_mcp(query, domains))
    data = json.loads(result[0]["text"])
    results = [
        {"title": item.get("title", ""), "url": item["url"], "content": item["content"]}
        for item in data["results"]
    ]
    logger.info("Search: %s\n  %s", query, "\n  ".join(r["url"] for r in results) or "no results")
    return results



async def nepal_with_mcp(tool_name, args):
    tools = await client.get_tools(server_name="nepal")
    tool = next(tool for tool in tools if tool.name == tool_name)
    result = await tool.ainvoke(args)
    return result[0]["text"]


# Calls one tool of the Nepal MCP server, for example
# nepal_tool("nearby", lat=27.71, lon=85.31, kind="hotel")
def nepal_tool(tool_name, **args):
    return json.loads(asyncio.run(nepal_with_mcp(tool_name, args)))


async def expense_tools_with_mcp():
    return await client.get_tools(server_name="expense")


# The expense tools as the LLM sees them: name, description and arguments.
# They come from the MCP server, so they are written in one place only.
def expense_tool_list():
    tools = asyncio.run(expense_tools_with_mcp())
    return [{"name": tool.name, "description": tool.description, "parameters": tool.args_schema}
            for tool in tools]


async def expense_with_mcp(tool_name, args):
    tools = await client.get_tools(server_name="expense")
    tool = next(tool for tool in tools if tool.name == tool_name)
    result = await tool.ainvoke(args)
    return result[0]["text"]


# Calls one tool of the expense MCP server, for example
# expense_tool("add_expense", trip_id="...", amount=800, category="food", note="dinner")
def expense_tool(tool_name, **args):
    text = asyncio.run(expense_with_mcp(tool_name, args))
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Not JSON: an error from the MCP server, such as a wrong category.
        # It goes back to the LLM, which can fix the call.
        return {"error": text[:300]}
