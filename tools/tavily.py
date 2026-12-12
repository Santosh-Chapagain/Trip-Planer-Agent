from tavily import TavilyClient
from dotenv import load_dotenv
import os

load_dotenv()

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


def tavily_search(query):
    response = client.search(query=query, max_results=5)
    contents = [result["content"] for result in response["results"]]
    return "\n\n".join(contents)
