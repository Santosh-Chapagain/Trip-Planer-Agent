import asyncio
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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


search_tool = None  # Tavily's search tool, asked for once and then reused


async def search_with_mcp(query, domains):
    global search_tool
    if search_tool is None:
        tools = await client.get_tools(server_name="tavily")
        search_tool = next(tool for tool in tools if tool.name == "tavily_search")
    args = {"query": query, "max_results": 5}
    if domains:
        args["include_domains"] = domains  # only search these websites
    return await search_tool.ainvoke(args)


# Search results with their links: [{"title", "url", "content"}, ...]
def tavily_results(query, domains=None):
    started = time.perf_counter()
    result = asyncio.run(search_with_mcp(query, domains))
    data = json.loads(result[0]["text"])
    results = [
        {"title": item.get("title", ""), "url": item["url"], "content": item["content"]}
        for item in data["results"]
    ]
    logger.info("%.1f s  Search: %s\n  %s", time.perf_counter() - started, query,
                "\n  ".join(r["url"] for r in results) or "no results")
    return results


# Does several searches at the same time: [(query, domains), ...].
# Gives the results of each search, in the same order. A failed search gives [].
def search_all(searches):
    def search(query_and_domains):
        try:
            return tavily_results(*query_and_domains)
        except Exception:
            logger.warning("Search failed: %s", query_and_domains[0])
            return []

    with ThreadPoolExecutor() as pool:
        return list(pool.map(search, searches))


# Starting the Nepal MCP server takes seconds, so it is started once and stays open.
# It lives in its own background thread, and every map and weather call goes to it.
nepal_loop = asyncio.new_event_loop()
threading.Thread(target=nepal_loop.run_forever, daemon=True).start()
nepal_server = None  # {"session": the open connection, "task": what keeps it open}


async def keep_nepal_open(session_ready):
    try:
        async with client.session("nepal") as session:
            session_ready.set_result(session)
            await asyncio.Event().wait()  # wait forever: leaving this block closes the server
    except Exception as error:
        if not session_ready.done():
            session_ready.set_exception(error)


async def nepal_with_mcp(tool_name, args):
    global nepal_server
    if nepal_server is None:
        session_ready = nepal_loop.create_future()
        nepal_server = {"session": session_ready, "task": asyncio.create_task(keep_nepal_open(session_ready))}

    server = nepal_server
    try:
        session = await server["session"]
        result = await session.call_tool(tool_name, args)
    except Exception:
        # The server stopped: close what is left of it, so the next call starts a new one
        server["task"].cancel()
        if nepal_server is server:
            nepal_server = None
        raise
    return result.content[0].text


# Calls one tool of the Nepal MCP server, for example
# nepal_tool("nearby", lat=27.71, lon=85.31, kind="hotel")
def nepal_tool(tool_name, **args):
    started = time.perf_counter()

    def call():
        return asyncio.run_coroutine_threadsafe(nepal_with_mcp(tool_name, args), nepal_loop).result()

    try:
        text = call()
    except Exception:
        text = call()  # one more try, with a new server
    logger.info("%.1f s  Map or weather: %s", time.perf_counter() - started, tool_name)
    return json.loads(text)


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
