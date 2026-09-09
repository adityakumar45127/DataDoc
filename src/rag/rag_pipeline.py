"""
RAG Pipeline Orchestrator.

Purpose:
Coordinates the complete end-to-end Retrieval-Augmented Generation lifecycle:
  1. Document Ingestion: Loads PDF -> Chunks text -> Generates vector embeddings -> Indexes into ChromaDB.
  2. Question Answering: Embeds query -> Performs top-K similarity search in ChromaDB -> Synthesizes context-grounded answer via LLM router.

Key Functions:
- build_rag_index(pdf_path, document_id, document_name): Builds vector index for an uploaded PDF.
- ask_rag_question(collection, question, document_id, top_k): Retrieves relevant context and generates grounded response with sources.
"""

from src.rag.document_loader import load_pdf
from src.rag.chunker import create_chunks
from src.rag.embeddings import embed_chunks, get_embedding_model
from src.rag.vector_store import get_vector_store, add_documents, search_similar_documents
from src.rag.rag_generator import generate_rag_answer


def build_rag_index(pdf_path, document_id, document_name):
    """Parses, chunks, embeds, and indexes a PDF document into ChromaDB."""
    documents = load_pdf(pdf_path)

    chunks = create_chunks(documents)
    if not chunks:
        raise RuntimeError("No chunks were created from the PDF.")

    embedded_chunks = embed_chunks(chunks, document_id, document_name)
    if not embedded_chunks:
        raise RuntimeError(
            "Embedding generation failed. No document embeddings were created."
        )

    collection = get_vector_store()
    if collection is None:
        raise RuntimeError("Failed to create ChromaDB collection.")

    add_documents(collection, embedded_chunks)
    return collection


def ask_rag_question(collection, question, document_id, top_k=5):
    """Retrieves top-k context chunks and generates a grounded answer with sources."""
    embedding_model = get_embedding_model()
    query_embedding = embedding_model.encode(question).tolist()

    results = search_similar_documents(
        collection,
        query_embedding,
        top_k=top_k,
        document_id=document_id
    )

    retrieved_documents = results["documents"][0]
    sources = results["metadatas"][0]

    print("\nRETRIEVED CONTEXT:")
    for i, (document, source) in enumerate(zip(retrieved_documents, sources)):
        print(f"\nChunk {i + 1} | Document: {source.get('document_name')} | Page: {source.get('page_number')}")
        print(document)

    if not retrieved_documents:
        return (
            "I could not find relevant information in the provided document.",
            []
        )

    answer = generate_rag_answer(question, retrieved_documents)
    return answer, sources