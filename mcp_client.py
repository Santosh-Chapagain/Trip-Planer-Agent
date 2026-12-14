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


# lat and lon find the right place when a name is unclear, such as "Rara"
def get_weather(city, lat=None, lon=None):
    args = {"city": city, "lat": lat, "lon": lon}
    current = asyncio.run(nepal_with_mcp("get_current_weather", args))
    forecast = asyncio.run(nepal_with_mcp("get_forecast", args))
    return current + "\n" + forecast
