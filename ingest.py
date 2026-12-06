"""
ingest.py - Loads .txt and .pdf medical documents from the data/ folder.

Handles missing folders, empty folders, corrupted files, and scanned PDFs
without crashing.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import pdfplumber
import config


def _read_txt_file(file_path: Path) -> str:
    """Read a plain text file safely using UTF-8 encoding."""
    return file_path.read_text(encoding="utf-8", errors="replace").strip()


def _read_pdf_file(file_path: Path) -> str:
    """
    Extract text from every page of a PDF using pdfplumber.

    Note: Scanned PDFs saved as images contain no selectable text, so this
    returns an empty string for them.
    """
    pages_text: List[str] = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages_text.append(page_text.strip())
    return "\n".join(pages_text).strip()


def load_documents(data_dir: Path = config.DATA_DIR) -> Tuple[List[Dict[str, str]], List[str]]:
    """
    Load all readable .txt and .pdf files from data_dir.

    Returns:
        documents: List of dicts like {"filename": "doc.txt", "text": "..."}
        warnings:  List of friendly warning messages for skipped/empty files.
    """
    documents: List[Dict[str, str]] = []
    warnings: List[str] = []

    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        warnings.append(f"Created empty data folder at '{data_dir}'. Please add .txt or .pdf files.")
        return documents, warnings

    supported_files = sorted(
        p for p in data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".pdf"}
    )

    if not supported_files:
        warnings.append("No .txt or .pdf documents found in the data/ folder.")
        return documents, warnings

    for file_path in supported_files:
        try:
            if file_path.suffix.lower() == ".txt":
                text = _read_txt_file(file_path)
            else:
                text = _read_pdf_file(file_path)

            if not text:
                warnings.append(
                    f"Skipped '{file_path.name}': no readable text found "
                    "(it may be empty or a scanned image PDF)."
                )
                continue

            documents.append({
                "filename": file_path.name,
                "text": text,
            })
        except Exception as exc:
            warnings.append(f"Could not read '{file_path.name}': {exc}")

    return documents, warnings


if __name__ == "__main__":
    docs, warns = load_documents()
    print(f"Loaded {len(docs)} document(s) from {config.DATA_DIR}")
    for doc in docs:
        word_count = len(doc["text"].split())
        print(f"  - {doc['filename']} ({word_count} words)")
    for w in warns:
        print(f"  [Warning] {w}")
