from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.github import GithubTools
from agno.tools.giphy import GiphyTools

import os
from dotenv import load_dotenv


load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")


# Web Agent (DuckDuckGo)
web_agent = Agent(
    name="Web Agent",
    role="Search the web for information about programming concepts.",
    model=OpenAIChat(id="gpt-4o"),
    tools=[DuckDuckGoTools()],
    instructions="Find relevant information on the web. Always include sources.",
    markdown=True,
)

# GitHub Code Agent
github_agent = Agent(
    name="GitHub Code Agent",
    role="Find code examples on GitHub",
    model=OpenAIChat(id="gpt-4o"),
    tools=[GithubTools(include_tools=["search_repositories"])],
    instructions="Find code examples on GitHub related to the user's query. Explain what the code does, Limit to 3 GitHub repos in English",
    markdown=True,
)

# Giphy Agent
giphy_agent = Agent(
    name="Giphy Agent",
    role="Find relevant GIFs",
    model=OpenAIChat(id="gpt-4o"),
    tools=[GiphyTools(
        api_key=os.getenv("GIPHY_API_KEY"),
        limit=1 # Limit to 1 GIF per query
    )],
    instructions="Find relevant and appropriate GIFs related to the query.",
    markdown=True,
)
