"""
Multi-Tier LLM Router & Fallback Engine.

Purpose:
Implements high-availability (zero-downtime) AI inference by intelligently routing
requests across three tiers:
  Tier 1: Google Gemini (Primary Cloud LLM)
  Tier 2: Groq / LLaMA 3.3 70B (Secondary High-Throughput Cloud LLM)
  Tier 3: Ollama / LLaMA 3.2 (Local Offline LLM)

Features:
- Automatic exception catching for 429 Rate Limits, Network Outages, and API downtime.
- Non-answer validation via is_invalid_answer() to trigger fallback if an LLM yields unhelpful context.
- Support for both free-form text generation and Pydantic structured output with fallback.

Key Functions:
- generate_with_fallback(prompt): Cascades prompt across Gemini -> Groq -> Ollama.
- generate_structured_with_fallback(prompt, output_schema): Generates validated Pydantic models.
"""

import os
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from src.llm.gemini_client import llm as gemini_llm

# Local Ollama configuration
local_llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

# Groq cloud model configuration
groq_api_key = os.getenv("GROQ_API_KEY")
groq_llm = None
if groq_api_key:
    groq_llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=groq_api_key
    )


def is_invalid_answer(response):
    """Checks if the LLM returned a refusal or failure string."""
    if not response:
        return True

    answer = response.content

    if isinstance(answer, list):
        text_parts = []
        for item in answer:
            if isinstance(item, dict) and "text" in item:
                text_parts.append(item["text"])
            elif isinstance(item, str):
                text_parts.append(item)
        answer = "\n".join(text_parts)
    else:
        answer = str(answer)

    answer = answer.strip().lower()

    invalid_phrases = [
        "i could not find this information",
        "i could not find this information in the provided document",
        "the information is not provided",
        "not found in the provided context",
        "cannot find this information"
    ]

    for phrase in invalid_phrases:
        if phrase in answer:
            return True

    return False


def generate_with_fallback(prompt):
    """Executes text generation cascading across Gemini, Groq, and Ollama."""
    # Tier 1: Try Gemini
    try:
        print("\nLLM PROVIDER: GEMINI")
        gemini_response = gemini_llm.invoke(prompt)
        print("Gemini response generated successfully.")
        if not is_invalid_answer(gemini_response):
            return gemini_response
        print("\nGemini returned an invalid/non-answer response.")
    except Exception as e:
        print(f"\nGEMINI FAILED: {e}")

    # Tier 2: Try Groq
    if groq_llm:
        try:
            print("\nLLM PROVIDER: GROQ")
            groq_response = groq_llm.invoke(prompt)
            print("Groq response generated successfully.")
            if not is_invalid_answer(groq_response):
                return groq_response
        except Exception as e:
            print(f"\nGROQ FAILED: {e}")

    # Tier 3: Local Ollama fallback
    try:
        print("\nLLM PROVIDER: OLLAMA")
        local_response = local_llm.invoke(prompt)
        print("Ollama response generated successfully.")
        return local_response
    except Exception as e:
        print(f"\nOLLAMA FAILED: {e}")
        raise RuntimeError(
            "All available AI providers failed to generate a response."
        ) from e


def generate_structured_with_fallback(prompt, output_schema):
    """Executes Pydantic schema-validated structured output with fallback."""
    # Tier 1: Gemini structured output
    try:
        print("\nSTRUCTURED LLM: GEMINI")
        structured_gemini = gemini_llm.with_structured_output(output_schema)
        response = structured_gemini.invoke(prompt)
        print("Gemini structured response generated successfully.")
        if response is not None:
            return response
    except Exception as e:
        print(f"\nGEMINI STRUCTURED FAILED: {e}")

    # Tier 2: Groq structured output
    if groq_llm:
        try:
            print("\nSTRUCTURED LLM: GROQ")
            structured_groq = groq_llm.with_structured_output(output_schema)
            response = structured_groq.invoke(prompt)
            print("Groq structured response generated successfully.")
            if response is not None:
                return response
        except Exception as e:
            print(f"\nGROQ STRUCTURED FAILED: {e}")

    # Tier 3: Local Ollama structured fallback
    try:
        print("\nSTRUCTURED LLM: OLLAMA")
        structured_ollama = local_llm.with_structured_output(output_schema)
        response = structured_ollama.invoke(prompt)
        print("Ollama structured response generated successfully.")
        if response is not None:
            return response
    except Exception as e:
        print(f"\nOLLAMA STRUCTURED FAILED: {e}")
        raise RuntimeError(
            "All available AI providers failed to generate structured AI insights."
        ) from e