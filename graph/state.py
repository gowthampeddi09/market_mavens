# market_mavens/graph/state.py
# Typed state definitions for the Market Mavens agent crew.
# Each field is explicitly typed — no ambiguous 'any' types.

from typing import TypedDict, Annotated, Literal
import operator


class CrewState(TypedDict):
    """
    Shared state across all agents in the Market Mavens crew.

    Fields:
        task: The original user task/question.
        messages: Conversation history for the supervisor.
        research_notes: Accumulated market research findings (append-only).
        regulatory_summary: Summary of regulatory/legal findings.
        identified_niches: List of identified market niches with analysis.
        final_briefs: Accumulated investment briefs (append-only).
        next_agent: The next agent to route to (set by supervisor).
        iteration_count: Safety counter to prevent infinite loops.
    """
    task: str
    messages: Annotated[list[dict], operator.add]
    research_notes: Annotated[list[str], operator.add]
    regulatory_summary: str
    identified_niches: list[dict]
    final_briefs: Annotated[list[str], operator.add]
    next_agent: str
    iteration_count: int
