"""
Module 10.3 Test Suite: Vercel Blob Integration & Secure PDF Storage.

Verifies:
1. PDF storage mode configuration (local vs vercel_blob).
2. Configuration validation (rejects invalid modes and vercel_blob without token).
3. Vercel Blob token masking security.
4. SSRF protection and URL validation against private IPs, AWS metadata (169.254.169.254), and untrusted hosts.
5. In-memory PDF extraction (extract_pdf_pages_from_bytes) without writing to disk.
6. Extraction error handling (empty bytes, invalid magic bytes).
7. Client upload token generation (HMAC-SHA256 signing).
8. StorageService local filesystem operations (store, read, exists, delete).
9. StorageService Vercel Blob operations with mocked network calls (bounded streaming, size limits, deletion).
10. GET /documents/upload-config behavior in local and blob modes.
11. POST /documents/register endpoint (SSRF blocking, in-memory extraction, DB registration, idempotency).
12. DELETE /documents/{document_id} remote blob deletion.
13. RAG indexing workflow for remote blob documents (in-memory extraction -> chunking -> vector storage).

Runs 100% offline using isolated mocks and SQLite test database.
Preserves existing production data and local Qdrant vectors.
"""

import base64
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import (
    get_blob_token,
    get_pdf_storage_mode,
    mask_blob_token,
)
from app.database import Base, Document, DocumentStatus, get_db

from app.main import app
from app.pdf_service import extract_pdf_pages_from_bytes
from app.storage_service import (
    MAX_PDF_SIZE_BYTES,
    StorageService,
    generate_client_upload_token,
    is_safe_blob_url,
)


def create_minimal_pdf_bytes(text_content: str = "Test document content for Module 10.3") -> bytes:
    """Generate valid in-memory PDF bytes with extractable text using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text_content, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestModule103BlobStorageConfig(unittest.TestCase):
    """Test storage configuration and token security."""

    def test_default_storage_mode_is_local(self):
        with patch.dict(os.environ, {}, clear=True):
            mode = get_pdf_storage_mode()
            self.assertEqual(mode, "local")

    def test_explicit_local_storage_mode(self):
        with patch.dict(os.environ, {"PDF_STORAGE_MODE": "LOCAL"}, clear=True):
            mode = get_pdf_storage_mode()
            self.assertEqual(mode, "local")

    def test_unsupported_storage_mode_raises_error(self):
        with patch.dict(os.environ, {"PDF_STORAGE_MODE": "amazon_s3"}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                get_pdf_storage_mode()
            self.assertIn("Unsupported PDF_STORAGE_MODE", str(ctx.exception))

    def test_vercel_blob_mode_without_token_raises_error(self):
        with patch.dict(os.environ, {"PDF_STORAGE_MODE": "vercel_blob", "BLOB_READ_WRITE_TOKEN": ""}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                get_pdf_storage_mode()
            self.assertIn("BLOB_READ_WRITE_TOKEN is missing or empty", str(ctx.exception))

    def test_vercel_blob_mode_with_token_succeeds(self):
        env = {
            "PDF_STORAGE_MODE": "vercel_blob",
            "BLOB_READ_WRITE_TOKEN": "vercel_blob_rw_teststore_abc123xyz456",
        }
        with patch.dict(os.environ, env, clear=True):
            mode = get_pdf_storage_mode()
            self.assertEqual(mode, "vercel_blob")
            token = get_blob_token()
            self.assertEqual(token, "vercel_blob_rw_teststore_abc123xyz456")

    def test_mask_blob_token(self):
        self.assertEqual(mask_blob_token(None), "<none>")
        self.assertEqual(mask_blob_token(""), "<none>")
        self.assertEqual(mask_blob_token("short123"), "***")
        masked = mask_blob_token("vercel_blob_rw_store123_supersecretkey999")
        self.assertTrue(masked.startswith("vercel_b"))
        self.assertTrue(masked.endswith("y999"))
        self.assertNotIn("supersecretkey", masked)


class TestModule103SSRFProtection(unittest.TestCase):
    """Verify SSRF protection and URL validation."""

    def test_rejects_non_https(self):
        self.assertFalse(is_safe_blob_url("http://blob.vercel-storage.com/doc.pdf"))
        self.assertFalse(is_safe_blob_url("ftp://blob.vercel-storage.com/doc.pdf"))

    def test_rejects_localhost_and_loopback(self):
        self.assertFalse(is_safe_blob_url("https://localhost/doc.pdf"))
        self.assertFalse(is_safe_blob_url("https://127.0.0.1/doc.pdf"))
        self.assertFalse(is_safe_blob_url("https://127.0.0.1:8000/doc.pdf"))
        self.assertFalse(is_safe_blob_url("https://0.0.0.0/doc.pdf"))

    def test_rejects_aws_metadata_service(self):
        # 169.254.169.254 is the AWS/cloud link-local metadata address
        self.assertFalse(is_safe_blob_url("https://169.254.169.254/latest/meta-data/"))

    def test_rejects_private_network_ips(self):
        self.assertFalse(is_safe_blob_url("https://10.0.0.1/file.pdf"))
        self.assertFalse(is_safe_blob_url("https://192.168.1.1/file.pdf"))
        self.assertFalse(is_safe_blob_url("https://172.16.0.1/file.pdf"))

    def test_rejects_untrusted_domains(self):
        self.assertFalse(is_safe_blob_url("https://malicious-domain.com/evil.pdf"))
        self.assertFalse(is_safe_blob_url("https://evil-blob-vercel-storage.com/file.pdf"))

    def test_accepts_valid_vercel_blob_urls(self):
        # Custom mock domain for tests
        self.assertTrue(
            is_safe_blob_url(
                "https://teststore.public.blob.vercel-storage.com/document.pdf",
                custom_allowed_hosts=["teststore.public.blob.vercel-storage.com"],
            )
        )
        self.assertTrue(
            is_safe_blob_url(
                "https://blob.vercel-storage.com/document.pdf",
                custom_allowed_hosts=["blob.vercel-storage.com"],
            )
        )


class TestModule103InMemoryExtraction(unittest.TestCase):
    """Test in-memory PDF extraction without writing to disk."""

    def test_extracts_text_from_valid_bytes(self):
        sample_text = "PyMuPDF in-memory stream extraction verified."
        pdf_bytes = create_minimal_pdf_bytes(sample_text)

        pages = extract_pdf_pages_from_bytes(pdf_bytes)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["page_number"], 1)
        self.assertIn("PyMuPDF in-memory stream extraction", pages[0]["text"])

    def test_rejects_empty_bytes(self):
        with self.assertRaises(ValueError) as ctx:
            extract_pdf_pages_from_bytes(b"")
        self.assertIn("empty", str(ctx.exception).lower())

    def test_rejects_corrupted_magic_bytes(self):
        with self.assertRaises(ValueError) as ctx:
            extract_pdf_pages_from_bytes(b"NOT A REAL PDF FILE")
        self.assertIn("magic bytes", str(ctx.exception).lower())


class TestModule103ClientTokenGeneration(unittest.TestCase):
    """Test client upload token generation."""

    def test_generates_valid_signed_client_token(self):
        env = {"BLOB_READ_WRITE_TOKEN": "vercel_blob_rw_mystore_supersecretkey12345"}
        with patch.dict(os.environ, env, clear=True):
            token = generate_client_upload_token("test-document.pdf", client_payload="test_payload", multipart=True)
            self.assertTrue(token.startswith("vercel_blob_client_mystore_"))
            parts = token.split("_", 4)
            outer_b64 = parts[4]
            raw = base64.b64decode(outer_b64).decode("utf-8")
            self.assertIn(".", raw)
            sig_hex, payload_b64 = raw.split(".", 1)
            payload = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
            self.assertEqual(payload["pathname"], "test-document.pdf")
            self.assertEqual(payload["clientPayload"], "test_payload")
            self.assertTrue(payload["multipart"])

    def test_raises_when_blob_token_missing(self):
        with patch.dict(os.environ, {"BLOB_READ_WRITE_TOKEN": ""}, clear=True):
            with self.assertRaises(ValueError):
                generate_client_upload_token("doc.pdf")


class TestModule103StorageService(unittest.TestCase):
    """Test StorageService operations across local and Vercel Blob modes."""

    def test_local_storage_lifecycle(self):
        service = StorageService(mode="local")
        pdf_bytes = create_minimal_pdf_bytes("Lifecycle test content")
        doc_hash = hashlib.sha256(pdf_bytes).hexdigest()
        doc_id = f"doc_{doc_hash}"

        # Store
        saved_path = service.store_pdf(pdf_bytes, "lifecycle_test.pdf", doc_id)
        self.assertTrue(os.path.exists(saved_path))
        self.assertTrue(service.pdf_exists(saved_path))

        # Read
        read_bytes = service.read_pdf(saved_path)
        self.assertEqual(read_bytes, pdf_bytes)

        # Delete
        deleted = service.delete_pdf(saved_path)
        self.assertTrue(deleted)
        self.assertFalse(service.pdf_exists(saved_path))

    @patch("httpx.Client")
    def test_blob_storage_read_streaming(self, mock_client_cls):
        service = StorageService(mode="vercel_blob", token="vercel_blob_rw_store_sec")
        pdf_bytes = create_minimal_pdf_bytes("Remote stream test")

        # Mock streaming response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.is_redirect = False
        mock_response.iter_bytes.return_value = [pdf_bytes[:50], pdf_bytes[50:]]
        mock_client = MagicMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_response
        mock_client_cls.return_value.__enter__.return_value = mock_client

        with patch("app.storage_service.is_safe_blob_url", return_value=True):
            result = service.read_pdf("https://mockstore.public.blob.vercel-storage.com/remote.pdf")
            self.assertEqual(result, pdf_bytes)

    @patch("httpx.Client")
    def test_blob_storage_oversized_rejection(self, mock_client_cls):
        service = StorageService(mode="vercel_blob", token="vercel_blob_rw_store_sec")

        # Mock oversized streaming response (> 50 MB)
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.is_redirect = False
        large_chunk = b"X" * (MAX_PDF_SIZE_BYTES + 1024)
        mock_response.iter_bytes.return_value = [large_chunk]
        mock_client = MagicMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_response
        mock_client_cls.return_value.__enter__.return_value = mock_client

        with patch("app.storage_service.is_safe_blob_url", return_value=True):
            with self.assertRaises(ValueError) as ctx:
                service.read_pdf("https://mockstore.public.blob.vercel-storage.com/huge.pdf")
            self.assertIn("exceeds maximum allowed size", str(ctx.exception))

    @patch("httpx.Client")
    def test_blob_storage_read_redirect_ssrf_blocked(self, mock_client_cls):
        service = StorageService(mode="vercel_blob", token="vercel_blob_rw_store_sec")

        mock_redirect_response = MagicMock()
        mock_redirect_response.status_code = 302
        mock_redirect_response.is_redirect = True
        mock_redirect_response.headers = {"Location": "http://169.254.169.254/latest/meta-data/"}

        mock_client = MagicMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_redirect_response
        mock_client_cls.return_value.__enter__.return_value = mock_client

        with patch("app.storage_service.is_safe_blob_url", side_effect=[True, False]):
            with self.assertRaises(ValueError) as ctx:
                service.read_pdf("https://mockstore.public.blob.vercel-storage.com/initial.pdf")
            self.assertIn("Blocked unsafe redirect URL", str(ctx.exception))

    @patch("httpx.Client")
    def test_blob_storage_delete(self, mock_client_cls):
        service = StorageService(mode="vercel_blob", token="vercel_blob_rw_store_sec")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_client = MagicMock()
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value.__enter__.return_value = mock_client

        with patch("app.storage_service.is_safe_blob_url", return_value=True):
            deleted = service.delete_pdf("https://mockstore.public.blob.vercel-storage.com/to_delete.pdf")
            self.assertTrue(deleted)
            mock_client.post.assert_called_once()


class TestModule103APIEndpoints(unittest.TestCase):
    """Test FastAPI upload-config, register, delete, and RAG indexing endpoints."""

    @classmethod
    def setUpClass(cls):
        # Create isolated temporary directory and file-backed SQLite database
        cls.temp_dir = tempfile.mkdtemp(prefix="aipdf_test_m10_3_")
        db_path = Path(cls.temp_dir) / "test_m10_3.db"
        cls.test_engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=cls.test_engine)
        cls.TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=cls.test_engine)

        def override_get_db():
            db = cls.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        app.dependency_overrides.clear()
        cls.test_engine.dispose()
        try:
            shutil.rmtree(cls.temp_dir, ignore_errors=True)
        except Exception:
            pass

    def setUp(self):
        # Clean table between tests
        session = self.TestingSessionLocal()
        session.query(Document).delete()
        session.commit()
        session.close()

    def test_get_upload_config_local_mode(self):
        with patch.dict(os.environ, {"PDF_STORAGE_MODE": "local"}, clear=False):
            resp = self.client.get("/documents/upload-config")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["storage_mode"], "local")
            self.assertFalse(data["direct_upload"])

    def test_get_upload_config_vercel_blob_mode(self):
        env = {
            "PDF_STORAGE_MODE": "vercel_blob",
            "BLOB_READ_WRITE_TOKEN": "vercel_blob_rw_store_key123",
        }
        with patch.dict(os.environ, env, clear=False):
            resp = self.client.get("/documents/upload-config")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["storage_mode"], "vercel_blob")
            self.assertTrue(data["direct_upload"])
            self.assertIsNotNone(data["client_token"])
            self.assertTrue(data["client_token"].startswith("vercel_blob_client_"))
            self.assertEqual(data["upload_handler_url"], "/documents/blob-upload-handler")

    def test_blob_upload_handler_generate_token_success(self):
        env = {"BLOB_READ_WRITE_TOKEN": "vercel_blob_rw_store_key123"}
        with patch.dict(os.environ, env, clear=False):
            resp = self.client.post(
                "/documents/blob-upload-handler",
                json={
                    "type": "blob.generate-client-token",
                    "payload": {
                        "pathname": "test_upload.pdf",
                        "multipart": False,
                    },
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["type"], "blob.generate-client-token")
            self.assertTrue(data["clientToken"].startswith("vercel_blob_client_"))

    def test_blob_upload_handler_rejects_non_pdf(self):
        resp = self.client.post(
            "/documents/blob-upload-handler",
            json={
                "type": "blob.generate-client-token",
                "payload": {"pathname": "malicious.exe"},
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("only pdf files are allowed", resp.json()["detail"].lower())

    def test_blob_upload_handler_completed_event(self):
        resp = self.client.post(
            "/documents/blob-upload-handler",
            json={
                "type": "blob.upload-completed",
                "payload": {"blob": {"url": "https://blob.vercel-storage.com/uploaded.pdf"}},
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["type"], "blob.upload-completed")
        self.assertEqual(resp.json()["response"], "ok")

    def test_blob_upload_handler_unsupported_type(self):
        resp = self.client.post(
            "/documents/blob-upload-handler",
            json={"type": "unknown.event"},
        )
        self.assertEqual(resp.status_code, 400)


    def test_register_blob_document_ssrf_rejected(self):
        payload = {
            "blob_url": "https://169.254.169.254/secret.pdf",
            "filename": "secret.pdf",
        }
        resp = self.client.post("/documents/register", json=payload)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("untrusted blob_url", resp.json()["detail"].lower())

    def test_register_blob_document_non_pdf_rejected(self):
        payload = {
            "blob_url": "https://mockstore.public.blob.vercel-storage.com/data.txt",
            "filename": "data.txt",
        }
        with patch("app.main.is_safe_blob_url", return_value=True):
            resp = self.client.post("/documents/register", json=payload)
            self.assertEqual(resp.status_code, 400)
            self.assertIn("only pdf files are allowed", resp.json()["detail"].lower())

    def test_register_blob_document_corrupted_pdf_rejected(self):
        payload = {
            "blob_url": "https://mockstore.public.blob.vercel-storage.com/corrupt.pdf",
            "filename": "corrupt.pdf",
        }
        with patch("app.main.is_safe_blob_url", return_value=True), \
             patch.object(StorageService, "read_pdf", return_value=b"NOT A REAL PDF HEADER"):
            resp = self.client.post("/documents/register", json=payload)
            self.assertEqual(resp.status_code, 400)
            self.assertIn("invalid or corrupted pdf", resp.json()["detail"].lower())

    def test_register_blob_document_success_and_idempotence(self):
        pdf_bytes = create_minimal_pdf_bytes("Module 10.3 Registration Test Page Text")
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()
        expected_id = f"doc_{content_hash}"
        blob_url = "https://mockstore.public.blob.vercel-storage.com/sample.pdf"

        payload = {
            "blob_url": blob_url,
            "filename": "sample.pdf",
        }

        with patch("app.main.is_safe_blob_url", return_value=True), \
             patch.object(StorageService, "read_pdf", return_value=pdf_bytes):
            # First registration
            resp = self.client.post("/documents/register", json=payload)
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["document_id"], expected_id)
            self.assertEqual(data["filename"], "sample.pdf")
            self.assertEqual(data["page_count"], 1)
            self.assertEqual(data["status"], "extracted")

            # Verify PostgreSQL state
            session = self.TestingSessionLocal()
            doc_rec = session.query(Document).filter(Document.id == expected_id).first()
            self.assertIsNotNone(doc_rec)
            self.assertEqual(doc_rec.file_path, blob_url)
            self.assertEqual(doc_rec.status, DocumentStatus.EXTRACTED.value)
            session.close()

            # Second registration (idempotent re-upload)
            resp2 = self.client.post("/documents/register", json=payload)
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.json()["document_id"], expected_id)

    def test_delete_blob_document(self):
        pdf_bytes = create_minimal_pdf_bytes("To be deleted")
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()
        doc_id = f"doc_{content_hash}"
        blob_url = "https://mockstore.public.blob.vercel-storage.com/delete_me.pdf"

        # Pre-seed document
        session = self.TestingSessionLocal()
        doc = Document(
            id=doc_id,
            filename="delete_me.pdf",
            file_path=blob_url,
            file_size=len(pdf_bytes),
            page_count=1,
            content_hash=content_hash,
            status=DocumentStatus.EXTRACTED.value,
        )
        session.add(doc)
        session.commit()
        session.close()

        with patch("app.main.get_qdrant_client", return_value=MagicMock()), \
             patch("app.main.delete_document_chunks") as mock_qdrant_del, \
             patch.object(StorageService, "delete_pdf", return_value=True) as mock_blob_del:

            resp = self.client.delete(f"/documents/{doc_id}")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "success")
            self.assertEqual(data["document_id"], doc_id)

            # Verify remote blob delete was called
            mock_blob_del.assert_called_once_with(blob_url)
            mock_qdrant_del.assert_called_once()

            # Verify DB record removed
            session = self.TestingSessionLocal()
            self.assertIsNone(session.query(Document).filter(Document.id == doc_id).first())
            session.close()

    def test_rag_indexing_remote_blob_document(self):
        """Verify indexing a cloud blob document: in-memory extract -> chunk -> embed -> store."""
        pdf_bytes = create_minimal_pdf_bytes("Content inside cloud blob for RAG indexing")
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()
        doc_id = f"doc_{content_hash}"
        blob_url = "https://mockstore.public.blob.vercel-storage.com/indexed_doc.pdf"

        session = self.TestingSessionLocal()
        doc = Document(
            id=doc_id,
            filename="indexed_doc.pdf",
            file_path=blob_url,
            file_size=len(pdf_bytes),
            page_count=1,
            content_hash=content_hash,
            status=DocumentStatus.EXTRACTED.value,
        )
        session.add(doc)
        session.commit()
        session.close()

        mock_embedding = [0.05] * 3072
        mock_gemini_client = MagicMock()

        with patch("app.main.get_storage_service") as mock_get_storage, \
             patch("app.storage_service.get_storage_service") as mock_get_storage2, \
             patch("app.m6_rag_service.get_storage_service") as mock_get_storage3, \
             patch("app.m6_rag_service.get_qdrant_client", return_value=MagicMock()), \
             patch("app.m6_rag_service.store_chunks", return_value=1), \
             patch("app.m6_rag_service.create_embeddings", return_value=[{"embedding": mock_embedding, "text": "Content", "page_number": 1}]):

            mock_storage_instance = MagicMock()
            mock_storage_instance.read_pdf.return_value = pdf_bytes
            mock_get_storage.return_value = mock_storage_instance
            mock_get_storage2.return_value = mock_storage_instance
            mock_get_storage3.return_value = mock_storage_instance

            resp = self.client.post("/rag/index", json={"document_id": doc_id})
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["status"], "success")
            self.assertEqual(data["document_id"], doc_id)

            # Verify PostgreSQL transition to 'indexed'
            session = self.TestingSessionLocal()
            updated_doc = session.query(Document).filter(Document.id == doc_id).first()
            self.assertEqual(updated_doc.status, DocumentStatus.INDEXED.value)
            self.assertIsNotNone(updated_doc.indexed_at)
            session.close()


if __name__ == "__main__":
    unittest.main()
