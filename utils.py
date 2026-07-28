# utils.py

import os
from typing import List


def ensure_directory(path: str):
    """
    Create directory if it doesn't exist.
    """
    os.makedirs(path, exist_ok=True)


def format_sources(docs) -> List[dict]:
    """
    Convert retrieved LangChain documents into a
    frontend-friendly format.
    """

    sources = []

    for doc in docs:

        sources.append(
            {
                "document": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "content": doc.page_content
            }
        )

    return sources


def build_context(docs) -> str:
    """
    Combine retrieved chunks into a single context string.
    """

    return "\n\n".join(
        doc.page_content
        for doc in docs
    )


def calculate_confidence(scores):
    """
    Convert similarity scores into a confidence value.

    Returns a number between 0 and 1.
    """

    if not scores:
        return 0.0

    avg_score = sum(scores) / len(scores)

    # Clamp to [0, 1]
    return max(0.0, min(1.0, avg_score))


def clean_text(text: str) -> str:
    """
    Remove unnecessary whitespace.
    """

    return " ".join(text.split())


def truncate_text(text: str, limit: int = 300) -> str:
    """
    Shorten long text for displaying sources.
    """

    if len(text) <= limit:
        return text

    return text[:limit] + "..."


def allowed_file(filename: str) -> bool:
    """
    Check whether uploaded file is a PDF.
    """

    return filename.lower().endswith(".pdf")
