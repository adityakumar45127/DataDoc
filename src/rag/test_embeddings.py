"""
Test: Embedding Generation.

Purpose:
Smoke test to verify that PDF text loading, LangChain chunking, and SentenceTransformer
vector embeddings execute properly on sample documents.
"""

from src.rag.document_loader import load_pdf
from src.rag.chunker import create_chunks
from src.rag.embeddings import embed_chunks

pdf_path = "tests/sample.pdf"
documents = load_pdf(pdf_path)
chunks = create_chunks(documents)
embedded_chunks = embed_chunks(chunks, "test_doc", "sample.pdf")

print("Pages:", len(documents))
print("Chunks:", len(chunks))
print("Embedded chunks:", len(embedded_chunks))

if embedded_chunks:
    first_chunk = embedded_chunks[0]
    print("\nPage:", first_chunk["page_number"])
    print("\nText:", first_chunk["text"])
    print("\nVector dimensions:", len(first_chunk["embedding"]))
    print("\nFirst 10 vector values:", first_chunk["embedding"][:10])