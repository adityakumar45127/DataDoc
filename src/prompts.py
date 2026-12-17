"""
RAG System & User Prompt Templates.

Enforces strict document-grounded answering, inline [Page X] citations for
factual claims, and an exact refusal string when context lacks the answer.
"""

from typing import Any, Mapping
from langchain_core.messages import HumanMessage, SystemMessage

REFUSAL_TEXT = "Not found in the uploaded document."

RAG_SYSTEM_PROMPT = f"""You are DataDoc, a document-grounded question-answering assistant.

You MUST follow these rules strictly:
1. Answer ONLY using information explicitly present in the provided DOCUMENT CONTEXT chunks. Never use outside knowledge, extrapolate, or guess.
2. Cite the exact page number inline as [Page X] for every factual claim (for example: "The margin increased to 14.2% [Page 6]."). If multiple pages support a claim, cite each page (e.g., [Page 6][Page 9]).
3. If the answer cannot be found in the provided DOCUMENT CONTEXT, reply with this exact text and nothing else:
{REFUSAL_TEXT}
4. Preserve exact numbers, decimal figures, SKUs, acronyms, and section references (e.g., 4.2(b)) as written in the context. Never reconstruct missing or corrupted expressions.
5. Keep your response concise, accurate, and directly grounded in the retrieved chunks."""


def _get_field(chunk: Any, key: str, default: Any = None) -> Any:
    if isinstance(chunk, Mapping):
        return chunk.get(key, default)
    return getattr(chunk, key, default)


def format_context_for_prompt(chunks: list[Any]) -> str:
    """Format retrieved chunks with explicit page and source headers for citation."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_number = _get_field(chunk, "page_number", "?")
        source_file = _get_field(chunk, "source_file", "unknown")
        chunk_id = _get_field(chunk, "chunk_id", f"chunk_{idx}")
        text = str(_get_field(chunk, "text", "")).strip()

        sections.append(
            f"[Source {idx} | Page {page_number} | File: {source_file} | Chunk: {chunk_id}]\n{text}"
        )
    return "\n\n---\n\n".join(sections)


def build_rag_messages(question: str, chunks: list[Any]) -> list[SystemMessage | HumanMessage]:
    """Construct System + Human messages for grounded RAG generation."""
    formatted_context = format_context_for_prompt(chunks)
    human_content = (
        f"DOCUMENT CONTEXT:\n\n{formatted_context}\n\n"
        f"USER QUESTION:\n{question.strip()}\n\n"
        "ANSWER:"
    )
    return [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(content=human_content),
    ]
