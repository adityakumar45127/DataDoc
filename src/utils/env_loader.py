"""
Environment Loader Utility.

Purpose:
Securely loads and retrieves environment variables and API keys (such as GOOGLE_API_KEY)
supporting both local execution (via .env file) and Streamlit Cloud deployment (via st.secrets).

Key Functions:
- get_google_api_key(): Fetches the Google Gemini API key from environment or secrets.
"""

import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()


def get_google_api_key():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        api_key = st.secrets.get("GOOGLE_API_KEY")
    return api_key