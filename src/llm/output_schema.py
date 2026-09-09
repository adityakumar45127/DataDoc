"""
Pydantic Output Schemas.

Purpose:
Defines structured response contracts for LLM outputs. Enforces strict schema validation
for AI Business Insights (executive summary, trends, business risks, recommendations)
to guarantee consistent formatting across all model providers (Gemini, Groq, Ollama).

Classes:
- BusinessInsight: Pydantic model containing executive_summary, important_trends, business_risks, and recommendations.
"""

from pydantic import BaseModel, Field


class BusinessInsight(BaseModel):
    executive_summary: str = Field(
        description="A concise executive summary of the dataset."
    )
    important_trends: list[str] = Field(
        description="Important trends identified from the dataset."
    )
    business_risks: list[str] = Field(
        description="Potential business or operational risks."
    )
    recommendations: list[str] = Field(
        description="Actionable recommendations based on the analysis."
    )