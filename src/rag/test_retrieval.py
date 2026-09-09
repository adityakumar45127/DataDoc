"""
Test: Vector Retrieval Search.

Purpose:
Verifies that query text embedding and ChromaDB top-K nearest-neighbor
vector similarity retrieval function accurately.
"""

from src.rag.document_loader import load_pdf
from src.rag.chunker import create_chunks
from src.rag.embeddings import embed_chunks, get_embedding_model
from src.rag.vector_store import (
    get_vector_store,
    add_documents,
    search_similar_documents
)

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

print("Retrieved chunks:", len(results["documents"][0]))
for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}:")
    print("Text:", document)
    print("Metadata:", results["metadatas"][0][i])