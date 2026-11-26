import pymupdf


def extract_pdf_pages_from_bytes(pdf_bytes: bytes) -> list[dict]:
    """
    Open PDF from raw in-memory bytes without writing to disk,
    extract text from each page, and return a list of page dictionaries
    with 1-based page numbers.
    """
    if not pdf_bytes:
        raise ValueError("PDF content is empty.")

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF magic bytes: file is not a valid PDF.")

    pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    pages = []

    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            text = page.get_text()
            pages.append({
                "page_number": page_index + 1,
                "text": text,
            })
    finally:
        pdf.close()

    return pages


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """
    Open a PDF file from a local path, extract text from each page,
    and return a list of page dictionaries with 1-based page numbers.
    """
    pdf = pymupdf.open(pdf_path)
    pages = []

    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            text = page.get_text()
            pages.append({
                "page_number": page_index + 1,
                "text": text,
            })
    finally:
        pdf.close()

    return pages

