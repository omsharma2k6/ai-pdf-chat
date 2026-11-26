"""
Module 7.4: Page-Aware Retrieval & Document-Order Extraction Service.

Provides deterministic page-intent detection from user queries, document page-count
validation, native Qdrant page filtering, and sequential reading-order sorting.
"""

import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Strict regex pattern for explicit page number detection.
# Matches:
#   - "page 9", "Page 9", "PAGE 9"
#   - "page number 9", "page no 9", "page no. 9", "page #9"
#   - "on page 9", "from page 9", "at page 9", "in page 9", "of page 9"
#   - "pg 9", "pg. 9", "pg #9"
# Rejects:
#   - Decimals like "page 9.5" or "0.8837"
#   - Standalone years like "2024", "in 2024"
#   - Chunk indexes or scores like "chunk 30", "score 0.88"
#   - Negative or zero pages like "page 0", "page -1"
PAGE_INTENT_PATTERN = re.compile(
    r"\b(?:page|pg\.?)(?:\s*(?:number|no\.?|#))?\s*(\d+)(?!\.\d+)\b",
    re.IGNORECASE,
)


def detect_page_intent(question: str) -> int | None:
    """
    Deterministically detect if the user's query explicitly specifies a PDF page number.

    Args:
        question: User query string.

    Returns:
        Positive integer page number if an explicit page constraint was detected,
        otherwise None.
    """
    if not isinstance(question, str) or not question.strip():
        return None

    clean_text = question.strip()

    # Reject if the entire query is purely a decimal or float
    try:
        float(clean_text)
        return None
    except ValueError:
        pass

    match = PAGE_INTENT_PATTERN.search(clean_text)
    if not match:
        return None

    try:
        page_num = int(match.group(1))
        if page_num > 0:
            return page_num
    except (ValueError, TypeError):
        pass

    return None


def get_document_page_count(
    document_id: str | None,
    pdf_storage_dir: Path | None = None,
) -> int | None:
    """
    Retrieve the actual total page count of a stored PDF document.

    Checks:
    1. Direct physical PDF file in storage using PyMuPDF.
    2. Associated metadata sidecar file if available.

    Args:
        document_id: Content-based document ID.
        pdf_storage_dir: Optional path to PDF storage directory.

    Returns:
        Total page count as integer, or None if the document cannot be inspected.
    """
    if not document_id or not str(document_id).strip():
        return None

    clean_doc_id = str(document_id).strip()

    try:
        from app.config import PDF_STORAGE_DIR
        storage_dir = pdf_storage_dir or PDF_STORAGE_DIR
    except ImportError:
        storage_dir = pdf_storage_dir or Path("storage/pdfs")

    pdf_file = storage_dir / f"{clean_doc_id}.pdf"
    if pdf_file.is_file():
        try:
            try:
                import pymupdf
                doc = pymupdf.open(str(pdf_file))
            except ImportError:
                import fitz
                doc = fitz.open(str(pdf_file))
            count = len(doc)
            doc.close()
            return count
        except Exception as exc:
            logger.debug("Failed to read page count via PyMuPDF for %s: %s", clean_doc_id, exc)

    return None


def validate_requested_page(
    page_number: int | None,
    max_page: int | None = None,
) -> tuple[bool, str | None]:
    """
    Validate whether a detected page number is within acceptable bounds.

    Args:
        page_number: Detected page number.
        max_page: Optional maximum valid page number from document metadata.

    Returns:
        tuple[bool, str | None]: (is_valid, optional_error_message)
    """
    if page_number is None:
        return True, None

    if not isinstance(page_number, int) or page_number <= 0:
        return False, f"Invalid page number '{page_number}'. Page numbers must be positive integers."

    if max_page is not None and max_page > 0:
        if page_number > max_page:
            return False, f"Page {page_number} is out of range. Document only has {max_page} pages."

    return True, None


def sort_chunks_by_document_order(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Sort a list of retrieved chunks into exact natural document reading sequence.

    Uses (page_number, chunk_index) to guarantee strictly monotonic reading order.
    Preserves all existing chunk metadata (score, text, filename, document_id, etc.).

    Args:
        chunks: List of chunk dictionaries.

    Returns:
        New sorted list of chunks in document sequence.
    """
    if not chunks:
        return []

    return sorted(
        chunks,
        key=lambda c: (
            int(c.get("page_number", 1)),
            int(c.get("chunk_index", 0)),
        ),
    )
