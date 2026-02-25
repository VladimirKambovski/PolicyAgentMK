"""
app.py - FastAPI endpoint for the policy analysis pipeline.

Run with:  uvicorn app:app --reload
Then POST a JSON body to http://localhost:8000/analyze
"""

from fastapi import FastAPI
from pydantic import BaseModel

from pipeline import run_pipeline

app = FastAPI(
    title="PolicyAgentMk",
    description="Multi-agent system for analyzing Macedonian policy documents",
)


# -- Request / Response schemas -----------------------------------------------

class AnalyzeRequest(BaseModel):
    document: str


class AnalyzeResponse(BaseModel):
    summary: str
    analysis: str
    critique: str
    final_report: str


# -- Endpoint ------------------------------------------------------------------

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    """Send a policy document through the full agent pipeline."""

    result = run_pipeline(request.document)

    return AnalyzeResponse(
        summary=result["summary"],
        analysis=result["analysis"],
        critique=result["critique"],
        final_report=result["final_report"],
    )
