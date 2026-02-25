"""
pipeline.py - LangGraph pipeline that connects the four agents.

The graph is linear:
    START -> Summarizer -> Analyst -> Critic -> Report Generator -> END

Each node reads from shared state and writes its output back.
LangGraph handles passing state between nodes automatically.
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END

from agents import (
    summarize_document,
    analyze_document,
    critique_document,
    generate_report,
)


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
# This TypedDict defines the data that flows through the pipeline.
# Each agent reads what it needs and adds its own key.
class PolicyState(TypedDict):
    document: str       # input: raw policy text
    summary: str        # filled by Summarizer
    analysis: str       # filled by Analyst
    critique: str       # filled by Critic
    final_report: str   # filled by Report Generator


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
def build_pipeline():
    """Create and compile the LangGraph pipeline."""

    graph = StateGraph(PolicyState)

    # Register each agent as a node in the graph
    graph.add_node("summarizer", summarize_document)
    graph.add_node("analyst", analyze_document)
    graph.add_node("critic", critique_document)
    graph.add_node("reporter", generate_report)

    # Wire them in order: START -> summarizer -> analyst -> critic -> reporter -> END
    graph.add_edge(START, "summarizer")
    graph.add_edge("summarizer", "analyst")
    graph.add_edge("analyst", "critic")
    graph.add_edge("critic", "reporter")
    graph.add_edge("reporter", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Run helper
# ---------------------------------------------------------------------------
def run_pipeline(document_text: str) -> dict:
    """Run the full pipeline on a document string and return all results."""

    pipeline = build_pipeline()

    # Kick off the graph with just the raw document
    result = pipeline.invoke({"document": document_text})
    return result
