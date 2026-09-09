"""
Google Gemini LLM Client.

Purpose:
Initializes and manages the primary cloud Large Language Model (Google Gemini 1.5/flash)
using langchain-google-genai, configured with deterministic low temperature (0.2)
for analytical accuracy.

Key Functions:
- get_llm(): Creates and returns an authenticated ChatGoogleGenerativeAI instance.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from src.utils.env_loader import get_google_api_key


def get_llm():
    """Returns configured Gemini model instance."""
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=get_google_api_key(),
        temperature=0.2
    )


llm = get_llm()