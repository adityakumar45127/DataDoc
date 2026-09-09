"""
PDF Document Loader.

Purpose:
Extracts raw text content from uploaded PDF files on a page-by-page basis using PyPDF.
Preserves page numbers in the document metadata for source attribution and citations.

Key Functions:
- load_pdf(file_path): Reads PDF and returns a list of dictionaries with page_number and text.
"""

from pypdf import PdfReader


def load_pdf(file_path):
    reader = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            documents.append({
                "page_number": page_number + 1,
                "text": text
            })

    return documents