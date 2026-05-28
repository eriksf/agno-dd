from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.github import GithubTools
from agno.tools.giphy import GiphyTools
from agno.os import AgentOS
from agno.team import Team

import os
from dotenv import load_dotenv


load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Web Agent (DuckDuckGo)
web_agent = Agent(
    name="Web Agent",
    role="Search the web for information about programming concepts",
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

# Agent Team (managing all three agents)
agent_team = Team(
    members=[
        web_agent,
        github_agent,
        giphy_agent
    ],
    model=OpenAIChat(id="gpt-4o"),
    instructions=[
        "Combine the information from the Web Agent, GitHub Code Agent, and Giphy Agent",
        "Present the information in a clear and organized way",
        "Include relevant GIFs where appropriate to illustrate concepts",
        "Always include sources",
    ],
    markdown=True,
)

agent_os = AgentOS(
    description="An agent OS that manages multiple agents to provide comprehensive information on programming concepts.",
    agents=[web_agent, github_agent, giphy_agent],
    teams=[agent_team]
)

app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(app="playground1:app", reload=True)
