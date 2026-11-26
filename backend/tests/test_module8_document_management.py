"""
Module 8 Test Suite: PostgreSQL Integration & Document Management.

Verifies:
1. Database connection configuration and password masking.
2. Document model creation, column definitions, and status enum.
3. Document registration in database.
4. Duplicate document registration (idempotency, no duplicate rows).
5. Document metadata update and timestamp tracking.
6. Document listing ordered newest first (created_at DESC).
7. Document listing pagination (skip and limit).
8. Document detail retrieval (GET /documents/{document_id}).
9. Missing document returns HTTP 404.
10. Successful multi-resource document deletion (DELETE /documents/{document_id}).
11. Qdrant document-scoped deletion (preserves other documents' vectors).
12. PDF file cleanup behavior upon deletion.
13. Extracted metadata sidecar cleanup upon deletion.
14. RAG indexing status transitions (extracted -> indexing -> indexed).
15. RAG indexing failure status transition (indexing -> failed with sanitized error).
16. Ask endpoint rejects unknown documents with HTTP 404.
17. Ask endpoint rejects unindexed documents with HTTP 400.
18. Existing Module 2 upload compatibility.
19. Existing Module 4 vector storage compatibility.
20. Existing Module 6 RAG pipeline compatibility.
21. Existing Module 7 page-aware retrieval compatibility.

Runs 100% offline using isolated in-memory test databases and mock providers.
"""

from datetime import datetime, timezone, timedelta
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pymupdf
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.m8_database import (
    Base,
    get_engine,
    mask_database_url,
    reset_engine,
)
from app.database.m8_dependencies import get_db
from app.database.m8_models import Document, DocumentStatus
from app.main import app as fastapi_app
from app.vector_service import delete_document_chunks, store_chunks, get_document_chunks


def create_test_pdf_bytes(text_lines: list[str]) -> bytes:
    """Generate in-memory test PDF with specified text lines."""
    doc = pymupdf.open()
    for text in text_lines:
        p = doc.new_page()
        p.insert_text((50, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_all_module8_tests():
    print("==================================================")
    print("Module 8 Unit & Acceptance Tests (Document Management)")
    print("==================================================")

    results = {}

    # Setup isolated temporary storage and test SQLite engine
    test_storage_dir = Path(tempfile.mkdtemp(prefix="aipdf_test_m8_storage_"))
    test_db_file = test_storage_dir / "test_module8.db"
    test_db_url = f"sqlite:///{test_db_file.as_posix()}"

    test_engine = create_engine(test_db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    fastapi_app.dependency_overrides[get_db] = override_get_db
    api_client = TestClient(fastapi_app)

    try:
        # ----------------------------------------------------
        # Test 1: Database connection configuration & masking
        # ----------------------------------------------------
        masked_pg = mask_database_url("postgresql+psycopg://admin:SuperSecret123@localhost:5432/aipdf_db")
        assert "SuperSecret123" not in masked_pg
        assert ":***@" in masked_pg
        assert mask_database_url(None) == "<not-configured>"

        # Production guard test
        with patch.dict(os.environ, {"ENVIRONMENT": "production", "DATABASE_URL": ""}, clear=False):
            with patch("app.config.load_environment"):
                reset_engine()
                try:
                    get_engine()
                    assert False, "Should raise ValueError in production without DATABASE_URL"
                except ValueError as err:
                    assert "DATABASE_URL is not configured in production" in str(err)
                finally:
                    reset_engine()

        results["1_db_connection_config"] = "PASS"
        print("1. Database connection configuration and password masking: PASS")

        # ----------------------------------------------------
        # Test 2: Document model creation & status enum
        # ----------------------------------------------------
        now = datetime.now(timezone.utc)
        test_doc = Document(
            id="doc_test_123",
            filename="sample.pdf",
            file_path="/storage/sample.pdf",
            file_size=1024,
            page_count=2,
            content_hash="abc123hash",
            status=DocumentStatus.EXTRACTED.value,
            error_message=None,
            created_at=now,
            updated_at=now,
        )
        d_dict = test_doc.to_dict()
        assert d_dict["id"] == "doc_test_123"
        assert d_dict["status"] == "extracted"
        assert d_dict["file_size"] == 1024
        assert DocumentStatus.UPLOADED.value == "uploaded"
        assert DocumentStatus.INDEXED.value == "indexed"
        assert DocumentStatus.FAILED.value == "failed"

        results["2_document_model_creation"] = "PASS"
        print("2. Document model creation and column definitions: PASS")

        # ----------------------------------------------------
        # Test 3: Document registration
        # ----------------------------------------------------
        with TestingSessionLocal() as session:
            doc_entry = Document(
                id="doc_reg_1",
                filename="doc1.pdf",
                file_path=str(test_storage_dir / "doc_reg_1.pdf"),
                file_size=2048,
                page_count=3,
                content_hash="hash1",
                status=DocumentStatus.EXTRACTED.value,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )
            session.add(doc_entry)
            session.commit()

            fetched = session.query(Document).filter(Document.id == "doc_reg_1").first()
            assert fetched is not None
            assert fetched.filename == "doc1.pdf"
            assert fetched.page_count == 3
            assert fetched.status == "extracted"

        results["3_document_registration"] = "PASS"
        print("3. Document registration in database: PASS")

        # ----------------------------------------------------
        # Test 4: Duplicate document registration (idempotency)
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            pdf_bytes = create_test_pdf_bytes(["Test duplicate content"])
            content_hash = hashlib.sha256(pdf_bytes).hexdigest()
            dup_doc_id = f"doc_{content_hash}"

            # Upload 1st time
            r1 = api_client.post(
                "/documents/upload",
                files={"file": ("first_name.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
            )
            assert r1.status_code == 200
            assert r1.json()["document_id"] == dup_doc_id

            # Upload 2nd time with different filename but identical content
            r2 = api_client.post(
                "/documents/upload",
                files={"file": ("second_name.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
            )
            assert r2.status_code == 200
            assert r2.json()["document_id"] == dup_doc_id

            with TestingSessionLocal() as session:
                matches = session.query(Document).filter(Document.id == dup_doc_id).all()
                assert len(matches) == 1, "Duplicate upload should update existing record, not create duplicates"
                assert matches[0].filename == "second_name.pdf"

        results["4_duplicate_document_registration"] = "PASS"
        print("4. Duplicate document registration is idempotent: PASS")

        # ----------------------------------------------------
        # Test 5: Document metadata update
        # ----------------------------------------------------
        with TestingSessionLocal() as session:
            doc = session.query(Document).filter(Document.id == "doc_reg_1").first()
            doc.filename = "updated_doc1.pdf"
            doc.status = DocumentStatus.INDEXING.value
            doc.updated_at = datetime.now(timezone.utc)
            session.commit()

            refetched = session.query(Document).filter(Document.id == "doc_reg_1").first()
            assert refetched.filename == "updated_doc1.pdf"
            assert refetched.status == "indexing"

        results["5_document_metadata_update"] = "PASS"
        print("5. Document metadata update and state transitions: PASS")

        # ----------------------------------------------------
        # Test 6: Document listing (newest first)
        # ----------------------------------------------------
        base_time = datetime.now(timezone.utc)
        with TestingSessionLocal() as session:
            # Clean documents table for clear listing test
            session.query(Document).delete()
            session.commit()

            d_old = Document(
                id="doc_old",
                filename="old.pdf",
                file_path="/old.pdf",
                created_at=base_time - timedelta(hours=2),
                updated_at=base_time - timedelta(hours=2),
                status=DocumentStatus.EXTRACTED.value,
            )
            d_mid = Document(
                id="doc_mid",
                filename="mid.pdf",
                file_path="/mid.pdf",
                created_at=base_time - timedelta(hours=1),
                updated_at=base_time - timedelta(hours=1),
                status=DocumentStatus.EXTRACTED.value,
            )
            d_new = Document(
                id="doc_new",
                filename="new.pdf",
                file_path="/new.pdf",
                created_at=base_time,
                updated_at=base_time,
                status=DocumentStatus.INDEXED.value,
            )
            session.add_all([d_old, d_mid, d_new])
            session.commit()

        r_list = api_client.get("/documents")
        assert r_list.status_code == 200
        list_data = r_list.json()
        assert list_data["total"] == 3
        ids_order = [d["id"] for d in list_data["documents"]]
        assert ids_order == ["doc_new", "doc_mid", "doc_old"], "Documents must be ordered newest first"

        results["6_document_listing"] = "PASS"
        print("6. Document listing ordered newest first (created_at DESC): PASS")

        # ----------------------------------------------------
        # Test 7: Pagination (skip & limit)
        # ----------------------------------------------------
        r_page = api_client.get("/documents?skip=1&limit=1")
        assert r_page.status_code == 200
        page_data = r_page.json()
        assert page_data["total"] == 3
        assert page_data["skip"] == 1
        assert page_data["limit"] == 1
        assert len(page_data["documents"]) == 1
        assert page_data["documents"][0]["id"] == "doc_mid"

        results["7_pagination"] = "PASS"
        print("7. Document listing pagination (skip & limit): PASS")

        # ----------------------------------------------------
        # Test 8: Document detail retrieval
        # ----------------------------------------------------
        r_detail = api_client.get("/documents/doc_new")
        assert r_detail.status_code == 200
        detail_data = r_detail.json()
        assert detail_data["id"] == "doc_new"
        assert detail_data["filename"] == "new.pdf"
        assert detail_data["status"] == "indexed"

        results["8_document_detail"] = "PASS"
        print("8. Document detail retrieval (GET /documents/{document_id}): PASS")

        # ----------------------------------------------------
        # Test 9: Missing document returns 404 and never creates DB records
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            # Place a physical PDF on disk matching the requested ID to ensure GET does not resurrect it
            orphan_id = "doc_orphan_on_disk"
            orphan_pdf = test_storage_dir / f"{orphan_id}.pdf"
            orphan_pdf.write_bytes(b"%PDF-1.4 orphan content")

            r_404 = api_client.get(f"/documents/{orphan_id}")
            assert r_404.status_code == 404, "GET for missing DB record must return 404 even if file exists on disk"
            assert "not found" in r_404.json()["detail"].lower()

            # Confirm GET never created a database record
            with TestingSessionLocal() as session:
                assert session.query(Document).filter(Document.id == orphan_id).first() is None, (
                    "GET /documents/{id} must never create a database record"
                )

            if orphan_pdf.exists():
                orphan_pdf.unlink()

        results["9_missing_document_404"] = "PASS"
        print("9. Missing document returns HTTP 404 (no auto-registration): PASS")

        # ----------------------------------------------------
        # Test 10, 11, 12, 13: Multi-resource safe deletion & alias safety
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            del_content = b"%PDF-1.4 dummy delete content for test 10"
            del_hash = hashlib.sha256(del_content).hexdigest().lower()
            del_id = f"doc_{del_hash}"

            del_pdf = test_storage_dir / f"{del_id}.pdf"
            del_meta = test_storage_dir / f"{del_id}.meta.json"
            del_legacy = test_storage_dir / "to_delete.pdf"
            del_alias = test_storage_dir / "unreferenced_alias.pdf"

            del_pdf.write_bytes(del_content)
            del_meta.write_text(json.dumps({"document_id": del_id, "filename": "to_delete.pdf"}))
            del_legacy.write_bytes(del_content)
            del_alias.write_bytes(del_content)

            # File referenced by ANOTHER document in PostgreSQL (must NOT be deleted)
            shared_pdf = test_storage_dir / "shared_referenced_file.pdf"
            shared_pdf.write_bytes(del_content)

            # Unrelated file in storage (different content hash, must NOT be deleted)
            unrelated_pdf = test_storage_dir / "completely_unrelated.pdf"
            unrelated_pdf.write_bytes(b"%PDF-1.4 different unrelated content")

            # Setup in-memory Qdrant client with 2 points for del_id, 1 point for doc_keep
            q_client = QdrantClient(":memory:")
            q_client.create_collection(
                collection_name="pdf_chunks",
                vectors_config=VectorParams(size=4, distance=Distance.COSINE),
            )
            store_chunks(
                client=q_client,
                chunks=[
                    {"page_number": 1, "text": "Del Chunk 1", "embedding": [1.0, 0.0, 0.0, 0.0], "chunk_index": 0},
                    {"page_number": 1, "text": "Del Chunk 2", "embedding": [0.0, 1.0, 0.0, 0.0], "chunk_index": 1},
                ],
                document_id=del_id,
                filename="to_delete.pdf",
            )
            store_chunks(
                client=q_client,
                chunks=[
                    {"page_number": 1, "text": "Keep Chunk", "embedding": [0.0, 0.0, 1.0, 0.0], "chunk_index": 0},
                ],
                document_id="doc_keep",
                filename="keep.pdf",
            )

            # Register del_id and doc_other in DB
            with TestingSessionLocal() as session:
                session.add(
                    Document(
                        id=del_id,
                        filename="to_delete.pdf",
                        file_path=str(del_pdf),
                        content_hash=del_hash,
                        status=DocumentStatus.INDEXED.value,
                        created_at=datetime.now(timezone.utc),
                        updated_at=datetime.now(timezone.utc),
                    )
                )
                session.add(
                    Document(
                        id="doc_other",
                        filename="shared_referenced_file.pdf",
                        file_path=str(shared_pdf),
                        status=DocumentStatus.EXTRACTED.value,
                        created_at=datetime.now(timezone.utc),
                        updated_at=datetime.now(timezone.utc),
                    )
                )
                session.commit()

            with patch("app.main.get_qdrant_client", return_value=q_client):
                r_del = api_client.delete(f"/documents/{del_id}")
                assert r_del.status_code == 200
                del_resp = r_del.json()
                assert del_resp["status"] == "success"
                assert del_resp["document_id"] == del_id

            # Verify 10: PostgreSQL record is deleted, but other doc record is preserved
            with TestingSessionLocal() as session:
                assert session.query(Document).filter(Document.id == del_id).first() is None
                assert session.query(Document).filter(Document.id == "doc_other").first() is not None

            # Verify 11: Qdrant document-scoped deletion (doc_keep remains intact)
            del_chunks_remaining = get_document_chunks(client=q_client, document_id=del_id)
            keep_chunks_remaining = get_document_chunks(client=q_client, document_id="doc_keep")
            assert len(del_chunks_remaining) == 0, "Deleted document points must be removed"
            assert len(keep_chunks_remaining) == 1, "Other documents' points must remain intact"

            # Verify 12 & 13: Filesystem files are cleaned up safely
            assert not del_pdf.exists(), "Canonical PDF file must be unlinked"
            assert not del_meta.exists(), "Meta JSON must be unlinked"
            assert not del_legacy.exists(), "Legacy filename file must be unlinked"
            assert not del_alias.exists(), "Unreferenced matching alias must be unlinked"
            assert shared_pdf.exists(), "File referenced by another document must be preserved"
            assert unrelated_pdf.exists(), "Unrelated PDF file must be preserved"

            # Subsequent GET returns HTTP 404 and does not revive document
            r_post_get = api_client.get(f"/documents/{del_id}")
            assert r_post_get.status_code == 404, "Subsequent GET must return 404"

            # Repeated DELETE returns HTTP 404
            with patch("app.main.get_qdrant_client", return_value=q_client):
                r_repeat_del = api_client.delete(f"/documents/{del_id}")
                assert r_repeat_del.status_code == 404, "Repeated DELETE must return 404"

            # Cleanup shared and unrelated test files
            if shared_pdf.exists():
                shared_pdf.unlink()
            if unrelated_pdf.exists():
                unrelated_pdf.unlink()

        results["10_doc_deletion"] = "PASS"
        results["11_qdrant_scoped_deletion"] = "PASS"
        results["12_pdf_cleanup"] = "PASS"
        results["13_metadata_cleanup"] = "PASS"
        print("10. Successful document deletion: PASS")
        print("11. Qdrant document-scoped deletion preserves other vectors: PASS")
        print("12. PDF file cleanup behavior verified: PASS")
        print("13. Extracted metadata sidecar cleanup verified: PASS")

        # ----------------------------------------------------
        # Test 14: Indexing status transitions (extracted -> indexing -> indexed)
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            idx_doc_id = "doc_to_index"
            with TestingSessionLocal() as session:
                session.add(
                    Document(
                        id=idx_doc_id,
                        filename="to_index.pdf",
                        file_path=str(test_storage_dir / f"{idx_doc_id}.pdf"),
                        status=DocumentStatus.EXTRACTED.value,
                        created_at=datetime.now(timezone.utc),
                        updated_at=datetime.now(timezone.utc),
                    )
                )
                session.commit()

            with patch("app.main.index_document_by_id") as mock_idx_func:
                mock_idx_func.return_value = {
                    "status": "success",
                    "document_id": idx_doc_id,
                    "filename": "to_index.pdf",
                    "chunks_indexed": 5,
                }
                r_idx = api_client.post("/rag/index", json={"document_id": idx_doc_id})
                assert r_idx.status_code == 200
                assert r_idx.json()["chunks_indexed"] == 5

            with TestingSessionLocal() as session:
                idx_record = session.query(Document).filter(Document.id == idx_doc_id).first()
                assert idx_record.status == DocumentStatus.INDEXED.value
                assert idx_record.indexed_at is not None
                assert idx_record.error_message is None

        results["14_indexing_status_transitions"] = "PASS"
        print("14. Indexing status transitions (extracted -> indexing -> indexed): PASS")

        # ----------------------------------------------------
        # Test 15: Indexing failure status transition
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            fail_doc_id = "doc_to_fail"
            with TestingSessionLocal() as session:
                session.add(
                    Document(
                        id=fail_doc_id,
                        filename="to_fail.pdf",
                        file_path=str(test_storage_dir / f"{fail_doc_id}.pdf"),
                        status=DocumentStatus.EXTRACTED.value,
                        created_at=datetime.now(timezone.utc),
                        updated_at=datetime.now(timezone.utc),
                    )
                )
                session.commit()

            with patch("app.main.index_document_by_id") as mock_fail_idx:
                mock_fail_idx.side_effect = RuntimeError("Embedding service network timeout")
                r_fail_idx = api_client.post("/rag/index", json={"document_id": fail_doc_id})
                assert r_fail_idx.status_code == 502

            with TestingSessionLocal() as session:
                fail_record = session.query(Document).filter(Document.id == fail_doc_id).first()
                assert fail_record.status == DocumentStatus.FAILED.value
                assert fail_record.error_message is not None
                assert "Embedding service" in fail_record.error_message

        results["15_indexing_failure_status"] = "PASS"
        print("15. Indexing failure transitions to 'failed' with error recorded: PASS")

        # ----------------------------------------------------
        # Test 16: Ask endpoint rejects unknown documents (404)
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            r_ask_unk = api_client.post(
                "/rag/ask",
                json={"question": "What is RAG?", "document_id": "doc_unknown_999"},
            )
            assert r_ask_unk.status_code == 404
            assert "not found" in r_ask_unk.json()["detail"].lower()

        results["16_ask_rejects_unknown_doc"] = "PASS"
        print("16. Ask endpoint rejects unknown documents with HTTP 404: PASS")

        # ----------------------------------------------------
        # Test 17: Ask endpoint rejects documents that are not indexed (400)
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            unidx_id = "doc_unindexed"
            with TestingSessionLocal() as session:
                session.add(
                    Document(
                        id=unidx_id,
                        filename="unindexed.pdf",
                        file_path=str(test_storage_dir / f"{unidx_id}.pdf"),
                        status=DocumentStatus.EXTRACTED.value,
                        created_at=datetime.now(timezone.utc),
                        updated_at=datetime.now(timezone.utc),
                    )
                )
                session.commit()

            r_ask_unidx = api_client.post(
                "/rag/ask",
                json={"question": "What is in this doc?", "document_id": unidx_id},
            )
            assert r_ask_unidx.status_code == 400
            assert "not indexed" in r_ask_unidx.json()["detail"].lower()

        results["17_ask_rejects_unindexed_doc"] = "PASS"
        print("17. Ask endpoint rejects unindexed documents with HTTP 400: PASS")

        # ----------------------------------------------------
        # Test 18: Existing Module 2 upload compatibility
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            valid_pdf = create_test_pdf_bytes(["OS Page 1", "OS Page 2"])
            r_up = api_client.post(
                "/documents/upload",
                files={"file": ("os_lecture.pdf", io.BytesIO(valid_pdf), "application/pdf")},
            )
            assert r_up.status_code == 200
            up_data = r_up.json()
            assert up_data["filename"] == "os_lecture.pdf"
            assert up_data["page_count"] == 2
            assert len(up_data["pages"]) == 2
            assert up_data["document_id"] is not None

        results["18_module2_upload_compat"] = "PASS"
        print("18. Existing Module 2 upload tests remain compatible: PASS")

        # ----------------------------------------------------
        # Test 19: Existing Module 4 vector-storage compatibility
        # ----------------------------------------------------
        q_mem = QdrantClient(":memory:")
        with patch("app.main.get_qdrant_client", return_value=q_mem):
            r_store = api_client.post(
                "/vectors/store",
                json={
                    "document_id": "doc_vec_test",
                    "filename": "vec.pdf",
                    "chunks": [
                        {"page_number": 1, "text": "Chunk A", "embedding": [0.1, 0.2, 0.3, 0.4]},
                    ],
                },
            )
            assert r_store.status_code == 200
            assert r_store.json()["chunks_stored"] == 1

            r_search = api_client.post(
                "/vectors/search",
                json={"query_vector": [0.1, 0.2, 0.3, 0.4], "top_k": 1, "document_id": "doc_vec_test"},
            )
            assert r_search.status_code == 200
            assert r_search.json()["results_count"] == 1

        results["19_module4_vector_storage_compat"] = "PASS"
        print("19. Existing Module 4 vector storage tests remain compatible: PASS")

        # ----------------------------------------------------
        # Test 20: Existing Module 6 RAG tests compatibility
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            rag_doc_id = "doc_rag_test"
            with TestingSessionLocal() as session:
                session.add(
                    Document(
                        id=rag_doc_id,
                        filename="rag.pdf",
                        file_path=str(test_storage_dir / f"{rag_doc_id}.pdf"),
                        status=DocumentStatus.INDEXED.value,
                        created_at=datetime.now(timezone.utc),
                        updated_at=datetime.now(timezone.utc),
                        indexed_at=datetime.now(timezone.utc),
                    )
                )
                session.commit()

            with patch("app.main.answer_question_with_rag") as mock_rag_ans:
                mock_rag_ans.return_value = {
                    "status": "success",
                    "answer": "RAG enhances LLM answers with retrieved documents.",
                    "document_id": rag_doc_id,
                    "has_context": True,
                    "sources": [{
                        "document_id": rag_doc_id,
                        "filename": "rag.pdf",
                        "page_number": 1,
                        "chunk_index": 0,
                        "text": "RAG enhances LLM answers.",
                        "score": 0.92,
                    }],
                    "model": "mistral-small-latest",
                }
                r_rag = api_client.post(
                    "/rag/ask",
                    json={"question": "What is RAG?", "document_id": rag_doc_id, "top_k": 3},
                )
                assert r_rag.status_code == 200
                assert r_rag.json()["answer"] == "RAG enhances LLM answers with retrieved documents."

        results["20_module6_rag_compat"] = "PASS"
        print("20. Existing Module 6 RAG tests remain compatible: PASS")

        # ----------------------------------------------------
        # Test 21: Existing Module 7 page-aware retrieval compatibility
        # ----------------------------------------------------
        with patch("app.main.PDF_STORAGE_DIR", test_storage_dir):
            p_doc_id = "doc_page_test"
            with TestingSessionLocal() as session:
                session.add(
                    Document(
                        id=p_doc_id,
                        filename="page_doc.pdf",
                        file_path=str(test_storage_dir / f"{p_doc_id}.pdf"),
                        status=DocumentStatus.INDEXED.value,
                        created_at=datetime.now(timezone.utc),
                        updated_at=datetime.now(timezone.utc),
                        indexed_at=datetime.now(timezone.utc),
                    )
                )
                session.commit()

            with patch("app.main.answer_question_with_rag") as mock_page_rag:
                mock_page_rag.return_value = {
                    "status": "success",
                    "answer": "Page 9 line 1: Anirudh Goyal\nPage 9 line 2: Anthony Hartshorn",
                    "document_id": p_doc_id,
                    "has_context": True,
                    "sources": [{
                        "document_id": p_doc_id,
                        "filename": "page_doc.pdf",
                        "page_number": 9,
                        "chunk_index": 30,
                        "text": "Anirudh Goyal, Anthony Hartshorn",
                        "score": 0.99,
                    }],
                    "model": "openai/gpt-oss-20b",
                }
                r_p_rag = api_client.post(
                    "/rag/ask",
                    json={"question": "page 9 give first 5 lines names", "document_id": p_doc_id},
                )
                assert r_p_rag.status_code == 200
                assert "Anirudh Goyal" in r_p_rag.json()["answer"]

        results["21_module7_page_retrieval_compat"] = "PASS"
        print("21. Existing Module 7 page-aware retrieval tests remain compatible: PASS")

        print(f"\nALL {len(results)} MODULE 8 TESTS PASSED SUCCESSFULLY!")
        return results

    finally:
        fastapi_app.dependency_overrides.clear()
        shutil.rmtree(test_storage_dir, ignore_errors=True)


if __name__ == "__main__":
    run_all_module8_tests()

