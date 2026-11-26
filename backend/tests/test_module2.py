"""
Module 2 Test Suite: Live PDF Upload, Validation, and Text Extraction.

Tests:
1 & 2. Upload valid PDF & verify HTTP 200 response with document metadata.
3. Verify uploaded PDF is safely saved to storage directory.
4. Verify accurate page count calculation.
5. Verify page numbers are 1-indexed.
6. Verify extracted text is returned in response.
7. Verify multiple pages are extracted correctly.
8. Verify non-PDF upload is rejected with HTTP 400.
9. Verify invalid / corrupted PDF is rejected with HTTP 400.
10. Verify empty PDF is rejected with HTTP 400.
11. Verify scanned / empty-text PDF is accepted with HTTP 200 and empty text.

Executes 100% offline in-process using FastAPI TestClient with isolated
in-memory SQLite database and temporary file storage.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pymupdf
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Ensure backend directory is in sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.m8_database import Base
from app.database.m8_dependencies import get_db
from app.main import app


def run_tests():
    print("=== STARTING MODULE 2 BACKEND ACCEPTANCE TESTS ===")
    results = {}

    # Setup isolated temporary storage and in-memory SQLite database
    test_storage_dir = Path(tempfile.mkdtemp(prefix="aipdf_test_m2_storage_"))
    test_db_url = "sqlite:///:memory:"

    test_engine = create_engine(
        test_db_url,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    try:
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir), \
             patch("app.config.PDF_STORAGE_DIR", test_storage_dir):

            client = TestClient(app)

            def post_file(filename: str, file_bytes: bytes):
                content_type = "application/pdf" if filename.lower().endswith(".pdf") else "text/plain"
                resp = client.post(
                    "/documents/upload",
                    files={"file": (filename, file_bytes, content_type)},
                )
                try:
                    body = resp.json()
                except Exception:
                    body = {"detail": resp.text}
                return resp.status_code, body

            # Create a 3-page test PDF
            doc = pymupdf.open()
            p1 = doc.new_page()
            p1.insert_text((50, 72), "Operating Systems concepts - Page 1")
            p2 = doc.new_page()
            p2.insert_text((50, 72), "Memory Management and Paging - Page 2")
            p3 = doc.new_page()
            p3.insert_text((50, 72), "Virtual Memory and File Systems - Page 3")
            pdf_bytes = doc.tobytes()
            doc.close()

            # Test 1 & 2: Upload a valid PDF & Verify HTTP success (200)
            status, body = post_file("sample_os.pdf", pdf_bytes)
            print(f"Test 1 & 2 [Valid PDF Upload & HTTP 200]: Status={status}, Body={body}")
            assert status == 200, f"Expected 200, got {status}"
            results["test_1_and_2"] = "PASS"

            # Test 3: Verify PDF is saved in storage
            saved_file = test_storage_dir / "sample_os.pdf"
            assert saved_file.exists(), f"File was not saved at {saved_file}"
            assert saved_file.stat().st_size > 0, "Saved file is empty"
            print(f"Test 3 [PDF Saved to Storage]: Exists at {saved_file} with {saved_file.stat().st_size} bytes")
            results["test_3"] = "PASS"

            # Test 4: Verify page count
            page_count = body.get("page_count")
            assert page_count == 3, f"Expected page_count=3, got {page_count}"
            print(f"Test 4 [Page Count]: {page_count} pages")
            results["test_4"] = "PASS"

            # Test 5: Verify page numbers start at 1
            pages = body.get("pages", [])
            assert len(pages) == 3, f"Expected 3 pages, got {len(pages)}"
            assert pages[0]["page_number"] == 1, f"Expected page 1, got {pages[0]['page_number']}"
            assert pages[1]["page_number"] == 2, f"Expected page 2, got {pages[1]['page_number']}"
            assert pages[2]["page_number"] == 3, f"Expected page 3, got {pages[2]['page_number']}"
            print("Test 5 [Page Numbers Start at 1]: Verified [1, 2, 3]")
            results["test_5"] = "PASS"

            # Test 6: Verify extracted text is returned
            assert "Operating Systems concepts" in pages[0]["text"], "Page 1 text missing expected content"
            print(f"Test 6 [Extracted Text Returned]: Page 1 snippet: '{pages[0]['text'].strip()}'")
            results["test_6"] = "PASS"

            # Test 7: Verify multiple pages are extracted correctly
            assert "Memory Management" in pages[1]["text"], "Page 2 text missing"
            assert "Virtual Memory" in pages[2]["text"], "Page 3 text missing"
            print("Test 7 [Multiple Pages Correctly Extracted]: Pages 1, 2, 3 content verified")
            results["test_7"] = "PASS"

            # Test 8: Verify non-PDF upload is rejected (HTTP 400)
            non_pdf_status, non_pdf_body = post_file("notes.txt", b"This is a text file, not a PDF.")
            print(f"Test 8 [Non-PDF Rejected]: Status={non_pdf_status}, Body={non_pdf_body}")
            assert non_pdf_status == 400, f"Expected 400, got {non_pdf_status}"
            results["test_8"] = "PASS"

            # Test 9: Verify invalid / corrupted PDF is handled (HTTP 400)
            corrupt_status, corrupt_body = post_file("corrupt.pdf", b"%PDF-1.4 but corrupted content here...")
            print(f"Test 9 [Invalid PDF Handled]: Status={corrupt_status}, Body={corrupt_body}")
            assert corrupt_status == 400, f"Expected 400, got {corrupt_status}"
            results["test_9"] = "PASS"

            # Test 10: Verify empty PDF behavior (HTTP 400)
            empty_status, empty_body = post_file("empty.pdf", b"")
            print(f"Test 10 [Empty PDF Handled]: Status={empty_status}, Body={empty_body}")
            assert empty_status == 400, f"Expected 400, got {empty_status}"
            results["test_10"] = "PASS"

            # Additional Validation: Scanned / empty-text PDF handling
            doc_empty = pymupdf.open()
            doc_empty.new_page()
            scanned_bytes = doc_empty.tobytes()
            doc_empty.close()
            scanned_status, scanned_body = post_file("scanned_empty.pdf", scanned_bytes)
            print(f"Test 11 [Scanned PDF with No Text]: Status={scanned_status}, Body={scanned_body}")
            assert scanned_status == 200, f"Expected 200, got {scanned_status}"
            assert scanned_body["page_count"] == 1
            assert scanned_body["pages"][0]["text"].strip() == ""
            results["test_11_scanned_pdf"] = "PASS"

    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
        shutil.rmtree(test_storage_dir, ignore_errors=True)

    print("\nALL BACKEND ACCEPTANCE TESTS PASSED!")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_tests()
