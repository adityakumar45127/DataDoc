"""
Test: Full RAG Answer Generation.

Purpose:
End-to-end integration test verifying PDF loading, chunking, embedding,
ChromaDB indexing, similarity search, and grounded LLM answer generation.
"""

from src.rag.document_loader import load_pdf
from src.rag.chunker import create_chunks
from src.rag.embeddings import embed_chunks, get_embedding_model
from src.rag.vector_store import (
    get_vector_store,
    add_documents,
    search_similar_documents
)
from src.rag.rag_generator import generate_rag_answer

pdf_path = "tests/sample.pdf"
documents = load_pdf(pdf_path)
chunks = create_chunks(documents)
embedded_chunks = embed_chunks(chunks, "test_doc", "sample.pdf")

collection = get_vector_store()
if collection.count() == 0:
    add_documents(collection, embedded_chunks)

question = "What is discussed in this document?"
embedding_model = get_embedding_model()
query_embedding = embedding_model.encode(question).tolist()

results = search_similar_documents(
    collection,
    query_embedding,
    top_k=3,
    document_id="test_doc"
)

retrieved_documents = results["documents"][0]
answer = generate_rag_answer(question, retrieved_documents)

print("\nRAG ANSWER:\n")
print(answer)