# market_mavens/graph/orchestrator.py
# LangGraph orchestrator with a real Supervisor agent that dynamically routes.
# The supervisor LLM decides which agent to call next based on the current state.

from typing import Literal
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

from common.models import get_chat_model
from common.logger import get_logger
from market_mavens.graph.state import CrewState
from market_mavens.agents.specialists import (
    create_specialist,
    MARKET_RESEARCHER_PROMPT,
    REGULATORY_SPECIALIST_PROMPT,
    STRATEGY_ANALYST_PROMPT,
    BRIEFING_WRITER_PROMPT,
)
from market_mavens.tools.custom_tools import (
    web_search_tool,
    analyze_market_data,
    research_regulations,
    competitive_intelligence,
)

logger = get_logger(__name__)

# Maximum iterations to prevent infinite loops
MAX_ITERATIONS = 10

# --- Create Specialist Agents ---
market_researcher = create_specialist(
    name="MarketResearcher",
    system_prompt=MARKET_RESEARCHER_PROMPT,
    tools=[web_search_tool, analyze_market_data, competitive_intelligence],
)

regulatory_specialist = create_specialist(
    name="RegulatorySpecialist",
    system_prompt=REGULATORY_SPECIALIST_PROMPT,
    tools=[research_regulations, web_search_tool],
)

strategy_analyst = create_specialist(
    name="StrategyAnalyst",
    system_prompt=STRATEGY_ANALYST_PROMPT,
    tools=[web_search_tool],
)

briefing_writer = create_specialist(
    name="BriefingWriter",
    system_prompt=BRIEFING_WRITER_PROMPT,
    tools=[web_search_tool],
)


# --- Node Functions ---

def research_node(state: CrewState) -> dict:
    """Market Researcher agent — gathers real market data via tools."""
    logger.info("--- NODE: Market Researcher ---")
    task = state["task"]

    result = market_researcher.invoke({
        "messages": [HumanMessage(content=(
            f"Research the following market opportunity: {task}\n\n"
            "Find: market size, trends, key competitors, and growth drivers. "
            "Use your tools to search for real, current data."
        ))]
    })

    # Extract the agent's final response
    response_text = result["messages"][-1].content if result["messages"] else "No research results."
    logger.info("Market Researcher completed. Response length: %d chars", len(response_text))

    return {
        "research_notes": [response_text],
        "messages": [{"role": "MarketResearcher", "content": response_text}],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def regulatory_node(state: CrewState) -> dict:
    """Regulatory Specialist agent — researches compliance and patents."""
    logger.info("--- NODE: Regulatory Specialist ---")
    task = state["task"]

    result = regulatory_specialist.invoke({
        "messages": [HumanMessage(content=(
            f"Research the regulatory landscape for: {task}\n\n"
            "Find: regulatory requirements, patent landscape, compliance standards, "
            "and barriers to entry. Use your tools to search for real data."
        ))]
    })

    response_text = result["messages"][-1].content if result["messages"] else "No regulatory data."
    logger.info("Regulatory Specialist completed. Response length: %d chars", len(response_text))

    return {
        "regulatory_summary": response_text,
        "messages": [{"role": "RegulatorySpecialist", "content": response_text}],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def strategy_node(state: CrewState) -> dict:
    """Strategy Analyst — synthesizes research into niche opportunities."""
    logger.info("--- NODE: Strategy Analyst ---")

    # Build context from previous agents' work
    research = "\n\n".join(state.get("research_notes", ["No research available."]))
    regulatory = state.get("regulatory_summary", "No regulatory data available.")

    result = strategy_analyst.invoke({
        "messages": [HumanMessage(content=(
            f"Original task: {state['task']}\n\n"
            f"MARKET RESEARCH:\n{research}\n\n"
            f"REGULATORY ANALYSIS:\n{regulatory}\n\n"
            "Based on this data, identify the top 2-3 underserved market niches. "
            "For each niche provide: name, opportunity description, competition level, "
            "regulatory risk, and estimated attractiveness (1-10)."
        ))]
    })

    response_text = result["messages"][-1].content if result["messages"] else "No strategy analysis."
    logger.info("Strategy Analyst completed. Response length: %d chars", len(response_text))

    return {
        "identified_niches": [{"analysis": response_text}],
        "messages": [{"role": "StrategyAnalyst", "content": response_text}],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def writer_node(state: CrewState) -> dict:
    """Briefing Writer — generates professional investment briefs."""
    logger.info("--- NODE: Briefing Writer ---")

    research = "\n\n".join(state.get("research_notes", []))
    regulatory = state.get("regulatory_summary", "")
    niches = str(state.get("identified_niches", []))

    result = briefing_writer.invoke({
        "messages": [HumanMessage(content=(
            f"Original task: {state['task']}\n\n"
            f"MARKET RESEARCH:\n{research}\n\n"
            f"REGULATORY ANALYSIS:\n{regulatory}\n\n"
            f"IDENTIFIED NICHES:\n{niches}\n\n"
            "Create a professional investment brief covering: "
            "Executive Summary, Market Opportunity, Competitive Landscape, "
            "Regulatory Considerations, Risk Assessment, and Recommendation."
        ))]
    })

    response_text = result["messages"][-1].content if result["messages"] else "No brief generated."
    logger.info("Briefing Writer completed. Response length: %d chars", len(response_text))

    return {
        "final_briefs": [response_text],
        "messages": [{"role": "BriefingWriter", "content": response_text}],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def supervisor_node(state: CrewState) -> dict:
    """
    Supervisor — LLM-powered router that decides which agent to call next.
    This is the brain of the operation.
    """
    logger.info("--- NODE: Supervisor ---")

    iteration = state.get("iteration_count", 0)
    if iteration >= MAX_ITERATIONS:
        logger.warning("Max iterations reached. Forcing FINISH.")
        return {"next_agent": "FINISH"}

    llm = get_chat_model()

    # Build summary of what's been done
    has_research = bool(state.get("research_notes"))
    has_regulatory = bool(state.get("regulatory_summary"))
    has_niches = bool(state.get("identified_niches"))
    has_briefs = bool(state.get("final_briefs"))

    prompt = (
        f"You are the Supervisor of a market analysis crew. Your task: {state['task']}\n\n"
        f"Current status:\n"
        f"- Market Research: {'DONE' if has_research else 'PENDING'}\n"
        f"- Regulatory Analysis: {'DONE' if has_regulatory else 'PENDING'}\n"
        f"- Strategy Analysis: {'DONE' if has_niches else 'PENDING'}\n"
        f"- Investment Brief: {'DONE' if has_briefs else 'PENDING'}\n"
        f"- Iteration: {iteration}/{MAX_ITERATIONS}\n\n"
        "Decide which agent should work next. Choose ONE:\n"
        "- MarketResearcher (if market data is needed)\n"
        "- RegulatorySpecialist (if regulatory info is needed)\n"
        "- StrategyAnalyst (if research is done and synthesis is needed)\n"
        "- BriefingWriter (if analysis is done and brief is needed)\n"
        "- FINISH (if all work is complete)\n\n"
        "Respond with ONLY the agent name, nothing else."
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    next_agent = response.content.strip()

    # Validate the response
    valid_agents = {"MarketResearcher", "RegulatorySpecialist", "StrategyAnalyst", "BriefingWriter", "FINISH"}
    if next_agent not in valid_agents:
        # Default routing logic if LLM gives unexpected output
        if not has_research:
            next_agent = "MarketResearcher"
        elif not has_regulatory:
            next_agent = "RegulatorySpecialist"
        elif not has_niches:
            next_agent = "StrategyAnalyst"
        elif not has_briefs:
            next_agent = "BriefingWriter"
        else:
            next_agent = "FINISH"

    logger.info("Supervisor decision: %s", next_agent)
    return {"next_agent": next_agent}


# --- Router Function ---

def route_from_supervisor(state: CrewState) -> str:
    """Routes to the next agent based on supervisor's decision."""
    return state["next_agent"]


# --- Build the Graph ---

def build_agent_crew():
    """Compiles the Market Mavens agent crew graph."""
    logger.info("Building Market Mavens agent crew...")

    workflow = StateGraph(CrewState)

    # Add nodes
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("MarketResearcher", research_node)
    workflow.add_node("RegulatorySpecialist", regulatory_node)
    workflow.add_node("StrategyAnalyst", strategy_node)
    workflow.add_node("BriefingWriter", writer_node)

    # Entry point: always start with Supervisor
    workflow.set_entry_point("Supervisor")

    # Supervisor routes to agents or END
    workflow.add_conditional_edges(
        "Supervisor",
        route_from_supervisor,
        {
            "MarketResearcher": "MarketResearcher",
            "RegulatorySpecialist": "RegulatorySpecialist",
            "StrategyAnalyst": "StrategyAnalyst",
            "BriefingWriter": "BriefingWriter",
            "FINISH": END,
        },
    )

    # All agents route back to Supervisor for next decision
    for agent in ["MarketResearcher", "RegulatorySpecialist", "StrategyAnalyst", "BriefingWriter"]:
        workflow.add_edge(agent, "Supervisor")

    crew = workflow.compile()
    logger.info("Market Mavens crew compiled successfully.")
    return crew


# Build the crew at module load (singleton)
agent_crew = build_agent_crew()
