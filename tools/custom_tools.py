# market_mavens/tools/custom_tools.py
# Real tools for the Market Mavens agent crew.
# Each tool performs actual work — no hardcoded/simulated responses.

from langchain_core.tools import tool
from langchain_tavily import TavilySearch

from common.config import get_settings
from common.logger import get_logger

logger = get_logger(__name__)

# Initialize settings to ensure API keys are in env
get_settings()


# --- Tool 1: Web Search (Tavily) ---
web_search_tool = TavilySearch(
    max_results=5,
    search_depth="advanced",
)
web_search_tool.name = "web_search"
web_search_tool.description = (
    "Search the web for current market data, competitor analysis, industry trends, "
    "news, and financial information. Use for any real-time research needs."
)


# --- Tool 2: Market Analysis ---
@tool
def analyze_market_data(query: str) -> str:
    """
    Performs a focused market analysis search and synthesizes findings.
    Use this to find market size (TAM/SAM/SOM), growth rates, and competitive landscape data.
    Input should describe the specific market or niche to analyze.
    """
    logger.info("Analyzing market data for: %s", query[:100])
    search = TavilySearch(max_results=5, search_depth="advanced")
    results = search.invoke(f"market size TAM analysis {query}")
    return f"Market Analysis Results:\n{results}"


# --- Tool 3: Regulatory Research ---
@tool
def research_regulations(industry_or_product: str) -> str:
    """
    Searches for regulatory requirements, compliance standards, patent landscape,
    and legal considerations for a given industry or product.
    Input should describe the industry, product, or regulatory domain.
    """
    logger.info("Researching regulations for: %s", industry_or_product[:100])
    search = TavilySearch(max_results=5, search_depth="advanced")
    results = search.invoke(
        f"regulations compliance requirements patents {industry_or_product}"
    )
    return f"Regulatory Research Results:\n{results}"


# --- Tool 4: Competitive Intelligence ---
@tool
def competitive_intelligence(market_or_company: str) -> str:
    """
    Gathers competitive intelligence including key players, market share,
    recent funding, and strategic moves in a given market.
    Input should describe the market segment or specific companies to research.
    """
    logger.info("Gathering competitive intel: %s", market_or_company[:100])
    search = TavilySearch(max_results=5, search_depth="advanced")
    results = search.invoke(
        f"competitors market share funding strategy {market_or_company}"
    )
    return f"Competitive Intelligence:\n{results}"


def get_all_tools() -> list:
    """Returns all available tools for agent binding."""
    return [web_search_tool, analyze_market_data, research_regulations, competitive_intelligence]
