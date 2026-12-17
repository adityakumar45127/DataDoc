"""
Environment Loader Utility.

Explicitly loads .env from the DataDoc project root directory and retrieves API
keys/config values from environment variables (case-insensitively) or Streamlit
Cloud secrets (st.secrets) without requiring a Streamlit runtime at import time.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = PROJECT_ROOT / ".env"


def reload_project_env() -> None:
    """Explicitly load .env from the project root directory if it exists."""
    if ENV_FILE_PATH.exists():
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)
    else:
        load_dotenv(override=False)


reload_project_env()


def _clean_secret(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = str(value).strip().strip('"').strip("'")
    return cleaned or None


def get_secret(key: str, default: str | None = None) -> str | None:
    """Fetch a config value from env vars (exact/lower/upper), then st.secrets."""
    reload_project_env()

    for candidate_key in (key, key.upper(), key.lower()):
        env_val = _clean_secret(os.getenv(candidate_key))
        if env_val:
            return env_val

    try:
        import streamlit as st

        for candidate_key in (key, key.upper(), key.lower()):
            secret_val = _clean_secret(st.secrets.get(candidate_key))
            if secret_val:
                return secret_val
    except Exception:
        pass

    return default


def get_google_api_key() -> str | None:
    """Fetch the Google Gemini API key from environment or Streamlit secrets."""
    return get_secret("GOOGLE_API_KEY") or get_secret("GEMINI_API_KEY")


def get_groq_api_key() -> str | None:
    """Fetch the Groq API key from environment or Streamlit secrets."""
    return get_secret("GROQ_API_KEY")
