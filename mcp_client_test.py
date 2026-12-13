import asyncio
import json
import os
import sys

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

# Connects to Tavily's MCP server
client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": "https://mcp.tavily.com/mcp/",
            "headers": {"Authorization": f"Bearer {os.getenv('TAVILY_API_KEY')}"},
        },
        "aviationstack": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "aviationstack_mcp"],
            "env": {
                "AVIATION_STACK_API_KEY": f"{os.getenv('AVIATIONSTACK_API_KEY')}"
            }
        },
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["custom_weather_mcp.py"],
            "env": {
                "OPENWEATHER_API_KEY": f"{os.getenv('OPENWEATHER_API_KEY')}"
            }
        }
    }
)


async def search_with_mcp(query):
    tools = await client.get_tools(server_name="tavily")
    search_tool = next(tool for tool in tools if tool.name == "tavily_search")
    return await search_tool.ainvoke({"query": query, "max_results": 5})


def tavily_search(query):
    result = asyncio.run(search_with_mcp(query))
    data = json.loads(result[0]["text"])
    contents = [item["content"] for item in data["results"]]
    return "\n\n".join(contents)


async def routes_with_mcp(departure, arrival):
    tools = await client.get_tools(server_name="aviationstack")
    routes_tool = next(tool for tool in tools if tool.name == "list_routes")
    return await routes_tool.ainvoke({"dep_iata": departure, "arr_iata": arrival, "limit": 20})


def airline_routes(departure, arrival):
    result = asyncio.run(routes_with_mcp(departure, arrival))
    return result[0]["text"]


async def weather_with_mcp(city):
    tools = await client.get_tools(server_name="weather")
    current_tool = next(tool for tool in tools if tool.name == "get_current_weather")
    forecast_tool = next(tool for tool in tools if tool.name == "get_forecast")
    current = await current_tool.ainvoke({"city": city})
    forecast = await forecast_tool.ainvoke({"city": city})
    return current[0]["text"] + "\n" + forecast[0]["text"]


def get_weather(city):
    return asyncio.run(weather_with_mcp(city))
