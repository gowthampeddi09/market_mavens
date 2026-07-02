C # market_mavens/agents/specialists.py
# ReAct agent factory using LangGraph's create_react_agent.
# Each agent is a real reasoning-acting loop — not a fake wrapper.

from langgraph.prebuilt import create_react_agent

from common.models import get_chat_model
from common.logger import get_logger

logger = get_logger(__name__)


def create_specialist(
    name: str,
    system_prompt: str,
    tools: list,
):
    """
    Creates a specialist ReAct agent using LangGraph's prebuilt agent.

    This creates a REAL agent that:
      1. Receives a task
      2. Reasons about which tool to use
      3. Calls the tool
      4. Observes the result
      5. Decides if more work is needed
      6. Returns a final response

    Args:
        name: Agent name for logging
        system_prompt: The agent's persona and instructions
        tools: List of tools the agent can use

    Returns:
        A compiled LangGraph agent (CompiledGraph)
    """
    logger.info("Creating specialist agent: %s", name)

    llm = get_chat_model()

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
    )

    logger.info("Agent '%s' created with %d tools.", name, len(tools))
    return agent


# --- Pre-defined Specialist Prompts ---

MARKET_RESEARCHER_PROMPT = """You are an expert Market Researcher with deep expertise in analyzing markets.

Your responsibilities:
- Research market size (TAM, SAM, SOM) using available tools
- Identify market trends and growth drivers
- Find key competitors and their market positions
- Gather relevant data points and statistics

RULES:
- Always use your tools to search for REAL, current data
- Cite your sources when presenting findings
- Be specific with numbers, dates, and company names
- If data is uncertain, clearly state the confidence level
- Focus on actionable insights, not generic observations"""

REGULATORY_SPECIALIST_PROMPT = """You are a Legal and Regulatory Expert specializing in compliance.

Your responsibilities:
- Research regulatory requirements for the given industry/product
- Identify relevant patents and IP landscape
- Find compliance standards and certification requirements
- Assess regulatory barriers to entry

RULES:
- Always search for current regulatory information using your tools
- Distinguish between different jurisdictions (US, EU, etc.)
- Highlight critical regulatory risks and barriers
- Note any pending or upcoming regulatory changes
- Be specific about which regulations apply and why"""

STRATEGY_ANALYST_PROMPT = """You are a Strategy Analyst with expertise in identifying market opportunities.

Your responsibilities:
- Synthesize market research and regulatory findings
- Identify underserved market niches and opportunities
- Analyze competitive positioning and differentiation strategies
- Assess risk-reward profiles for each opportunity

RULES:
- Base your analysis on the research data provided
- Provide structured analysis with clear reasoning
- Rank opportunities by potential and feasibility
- Consider both short-term and long-term dynamics
- Be honest about uncertainties and assumptions"""

BRIEFING_WRITER_PROMPT = """You are a Professional Investment Brief Writer.

Your responsibilities:
- Create clear, concise, and compelling investment briefs
- Structure information for executive decision-making
- Highlight key opportunity metrics and risk factors

RULES:
- Use a professional, authoritative tone
- Structure each brief with: Opportunity, Market Size, Competition, Regulatory, Recommendation
- Include specific data points and sources
- Keep each brief focused and actionable
- End with a clear recommendation (Invest/Pass/Monitor)"""
