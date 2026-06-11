"""
loader.py — Load PDF and text documents for LexBot
"""

import os
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


SUPPORTED = {".pdf", ".txt", ".md"}


def load_file(file_path: str) -> list[Document]:
    """Load a single file and return LangChain documents."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {SUPPORTED}")

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    else:
        loader = TextLoader(str(path), encoding="utf-8")

    documents = loader.load()

    # Add source metadata
    for doc in documents:
        doc.metadata["source"] = path.name

    print(f"  ✓ Loaded {len(documents)} page(s) from {path.name}")
    return documents


def load_uploaded_file(uploaded_file) -> list[Document]:
    """Load a Streamlit uploaded file object."""
    import tempfile

    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}")

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        documents = load_file(tmp_path)
        # Fix source name to original filename
        for doc in documents:
            doc.metadata["source"] = uploaded_file.name
        return documents
    finally:
        os.unlink(tmp_path)


def load_directory(dir_path: str) -> list[Document]:
    """Load all supported files from a directory."""
    documents = []
    path = Path(dir_path)
    for f in path.rglob("*"):
        if f.is_file() and f.suffix.lower() in SUPPORTED:
            documents.extend(load_file(str(f)))
    return documents
