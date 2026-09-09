"""
LLM Connection Smoke Test.

Purpose:
A simple diagnostic script to verify active API connectivity and response validity
from Google Gemini LLM before launching the main Streamlit application.
"""

from src.llm.gemini_client import get_llm

llm = get_llm()
response = llm.invoke("Introduce yourself as DataDoc AI in exactly two sentences.")
print(response.content)