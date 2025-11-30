from typing import List

from pydantic import BaseModel, Field

# env-variables
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources used to generate the answer",
    )


# LLM – adjust model name if you want
llm = ChatOpenAI(model="gpt-5-mini")

# Tavily search tool (LangChain community tool)
tools = [TavilySearchResults(max_results=3)]

# Agent with structured response
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse,
)


def main():
    print("Running search agent...\n")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Search for  5job postings for an AI engineer/ ML roles which were posted under 1 week form today's date"
                        "in Banglore - India on LinkedIn and list their details."
                    )
                )
            ]
        }
    )

    # Try to print structured response if present
    structured = result.get("structured_response", None)
    if structured is not None:
        print("Structured response:")
        print(structured)
    else:
        print("Raw result:")
        print(result)


if __name__ == "__main__":
    main()
