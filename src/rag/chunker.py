"""
Document Text Chunker.

Purpose:
Splits continuous extracted PDF text into semantically cohesive, overlapping text chunks
using LangChain's RecursiveCharacterTextSplitter. Maintains page metadata per chunk.

Configuration:
- chunk_size = 1000 characters
- chunk_overlap = 150 characters (ensures contextual continuity across chunk boundaries)

Key Functions:
- create_chunks(documents): Takes page documents and returns a list of chunk dictionaries with page numbers.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = []
    for document in documents:
        split_texts = text_splitter.split_text(document["text"])
        for chunk in split_texts:
            chunks.append({
                "page_number": document["page_number"],
                "text": chunk
            })

    return chunks