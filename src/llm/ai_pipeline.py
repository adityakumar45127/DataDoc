"""
AI Analysis Pipeline Entry Point.

Purpose:
Acts as the high-level orchestration interface for running dataset AI analysis,
delegating data profiling and structured insight generation to insight_generator.

Key Functions:
- run_ai_analysis(df): Entry point for dataset analysis called by Streamlit UI.
"""

from src.llm.insight_generator import generate_ai_insights


def run_ai_analysis(df):
    """Executes AI business insight generation pipeline for the given dataset."""
    insights = generate_ai_insights(df)
    return insights