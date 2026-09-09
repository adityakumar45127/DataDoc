"""
AI Business Insights Generator.

Purpose:
Coordinates the generation of structured business insights from a DataFrame.
Profiles the dataset using profile_dataset(), formats the INSIGHT_PROMPT,
and invokes the multi-tier LLM router requesting validated BusinessInsight Pydantic objects.

Key Functions:
- generate_ai_insights(df): Profiles df, constructs prompt, invokes LLM with fallback, and returns BusinessInsight.
"""

from src.llm.llm_router import generate_structured_with_fallback
from src.llm.prompts import SYSTEM_PROMPT, INSIGHT_PROMPT
from src.data_processing.dataset_profiler import profile_dataset
from src.llm.output_schema import BusinessInsight


def generate_ai_insights(df):
    """Profiles a dataset and generates validated structured AI business insights."""
    dataset_profile = profile_dataset(df)

    prompt = INSIGHT_PROMPT.format(
        system_prompt=SYSTEM_PROMPT,
        rows=dataset_profile["rows"],
        columns=dataset_profile["columns"],
        column_names=dataset_profile["column_names"],
        missing_values=dataset_profile["missing_values"],
        duplicate_rows=dataset_profile["duplicate_rows"],
        numerical_columns=dataset_profile["numerical_columns"],
        categorical_columns=dataset_profile["categorical_columns"],
        numerical_summary=dataset_profile["numerical_summary"],
        unique_values=dataset_profile["unique_values"],
    )

    response = generate_structured_with_fallback(
        prompt,
        BusinessInsight
    )

    if not isinstance(response, BusinessInsight):
        raise RuntimeError(
            "The LLM returned an invalid BusinessInsight response."
        )

    return response