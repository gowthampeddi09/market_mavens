# market_mavens/server.py
# FastAPI server for the Market Mavens agent crew.

import contextlib

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from common.config import get_settings
from common.logger import get_logger

logger = get_logger(__name__)

# --- Pydantic Models ---

class AnalysisRequest(BaseModel):
    """Request body for market analysis."""
    task: str = Field(..., min_length=5, max_length=5000, description="Market analysis task description")

class AnalysisResponse(BaseModel):
    """Response from the Market Mavens crew."""
    task: str
    research_notes: list[str]
    regulatory_summary: str
    identified_niches: list[dict]
    final_briefs: list[str]
    iterations_used: int

class HealthResponse(BaseModel):
    status: str
    version: str


# --- Application ---

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: import and validate the agent crew."""
    logger.info("Market Mavens API starting up...")
    # Import here to trigger agent compilation at startup (fail fast)
    from market_mavens.graph.orchestrator import agent_crew  # noqa: F401
    logger.info("Agent crew compiled and ready.")
    yield
    logger.info("Market Mavens API shutting down.")


app = FastAPI(
    title="Market Mavens API",
    description="Autonomous AI agent crew for market analysis — powered by Gemini + LangGraph.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, summary="Health Check")
def health_check():
    return HealthResponse(status="healthy", version="1.0.0")


@app.post("/analyze", response_model=AnalysisResponse, summary="Run Market Analysis")
async def run_analysis(request: AnalysisRequest):
    """
    Submits a market analysis task to the autonomous agent crew.
    The Supervisor agent will coordinate Market Researcher, Regulatory Specialist,
    Strategy Analyst, and Briefing Writer to produce a comprehensive analysis.
    """
    from market_mavens.graph.orchestrator import agent_crew

    logger.info("Received analysis task: %s", request.task[:100])

    initial_state = {
        "task": request.task,
        "messages": [],
        "research_notes": [],
        "regulatory_summary": "",
        "identified_niches": [],
        "final_briefs": [],
        "next_agent": "",
        "iteration_count": 0,
    }

    try:
        result = agent_crew.invoke(initial_state)

        return AnalysisResponse(
            task=request.task,
            research_notes=result.get("research_notes", []),
            regulatory_summary=result.get("regulatory_summary", ""),
            identified_niches=result.get("identified_niches", []),
            final_briefs=result.get("final_briefs", []),
            iterations_used=result.get("iteration_count", 0),
        )
    except Exception as e:
        logger.error("Analysis failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
