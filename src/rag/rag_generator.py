"""
RAG Answer Generation Engine.

Purpose:
Concatenates retrieved document context chunks, formats the RAG prompt with the user query,
invokes the multi-tier LLM router (Gemini -> Groq -> Ollama), and extracts clean string output.

Key Functions:
- generate_rag_answer(question, retrieved_documents): Formats context and executes LLM generation.
"""

from src.llm.llm_router import generate_with_fallback
from src.rag.rag_prompt import RAG_PROMPT


def generate_rag_answer(question, retrieved_documents):
    context = "\n\n".join(retrieved_documents)

    prompt = RAG_PROMPT.format(
        context=context,
        question=question
    )

    response = generate_with_fallback(prompt)

    if isinstance(response.content, str):
        return response.content

    if isinstance(response.content, list):
        text_parts = []
        for item in response.content:
            if isinstance(item, dict) and "text" in item:
                text_parts.append(item["text"])
            elif isinstance(item, str):
                text_parts.append(item)
        return "\n".join(text_parts)

    return str(response.content)