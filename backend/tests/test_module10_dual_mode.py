"""
Module 10.2 Test Suite: Cloud Infrastructure & Dual-Mode Services.

Verifies:
1. Qdrant dual-mode client selection (local embedded vs cloud).
2. Qdrant cloud configuration validation (missing URL, missing API key, invalid protocol).
3. Qdrant cloud client initialization without local filesystem locking.
4. Qdrant collection dimension validation (rejects mismatched dimensions).
5. Qdrant collection distance metric validation (rejects non-Cosine metrics).
6. Qdrant local retrieval and batch retrieval compatibility.
7. Qdrant document-scoped deletion behavior.
8. Qdrant API key masking safety.
9. PostgreSQL connection pool mode configuration (queue vs NullPool).
10. PostgreSQL NullPool session lifecycle and cleanup.
11. PostgreSQL SSL URL handling for remote cloud connections.
12. PostgreSQL credential masking safety.
13. Existing database models and status enum compatibility.

Runs 100% offline using isolated mock clients and in-memory test fixtures.
Never connects to remote cloud instances during automated testing.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool, QueuePool

from app.config import (
    DEFAULT_VECTOR_SIZE,
    QDRANT_COLLECTION_NAME,
    get_database_pool_mode,
    get_qdrant_cloud_config,
    is_qdrant_cloud_configured,
    mask_qdrant_api_key,
)
from app.database.m8_database import (
    Base,
    ensure_ssl_mode,
    get_engine,
    mask_database_url,
    reset_engine,
)
from app.database.m8_models import Document, DocumentStatus
from app.vector_service import (
    close_qdrant_client,
    delete_document_chunks,
    ensure_collection,
    generate_point_id,
    get_qdrant_client,
    reset_qdrant_client,
    search_chunks,
    search_chunks_batch,
    store_chunks,
)


def run_all_module10_tests():
    print("==================================================")
    print("Module 10.2 Unit & Acceptance Tests (Dual-Mode Services)")
    print("==================================================")

    results = {}

    try:
        # ----------------------------------------------------
        # Test 1: Qdrant Local Mode Selection (Default)
        # ----------------------------------------------------
        with patch.dict(os.environ, {"QDRANT_URL": "", "QDRANT_API_KEY": ""}, clear=False):
            reset_qdrant_client()
            url, key = get_qdrant_cloud_config()
            assert url is None and key is None, "Should return (None, None) when cloud env vars are absent"
            assert is_qdrant_cloud_configured() is False

            # With patch on QdrantClient to verify local path is used
            with patch("app.vector_service.QdrantClient") as mock_qc_class:
                mock_qc_class.return_value = MagicMock()
                client = get_qdrant_client()
                mock_qc_class.assert_called_once()
                call_kwargs = mock_qc_class.call_args[1]
                assert "path" in call_kwargs, "Local mode must pass 'path' to QdrantClient"
                assert "url" not in call_kwargs, "Local mode must not pass 'url'"
                assert "api_key" not in call_kwargs, "Local mode must not pass 'api_key'"

        results["1_qdrant_local_mode_selection"] = "PASS"
        print("1. Qdrant local embedded mode selection when cloud vars absent: PASS")

        # ----------------------------------------------------
        # Test 2: Qdrant Cloud Mode Selection
        # ----------------------------------------------------
        test_url = "https://xyz-test-cluster.qdrant.io:6333"
        test_key = "qdrant-secret-test-key-12345678"
        with patch.dict(os.environ, {"QDRANT_URL": test_url, "QDRANT_API_KEY": test_key}, clear=False):
            reset_qdrant_client()
            url, key = get_qdrant_cloud_config()
            assert url == test_url
            assert key == test_key
            assert is_qdrant_cloud_configured() is True

            with patch("app.vector_service.QdrantClient") as mock_qc_class:
                mock_qc_class.return_value = MagicMock()
                client = get_qdrant_client()
                mock_qc_class.assert_called_once()
                call_kwargs = mock_qc_class.call_args[1]
                assert call_kwargs.get("url") == test_url, "Cloud mode must pass url"
                assert call_kwargs.get("api_key") == test_key, "Cloud mode must pass api_key"
                assert "path" not in call_kwargs, "Cloud mode must not pass local filesystem path"

        results["2_qdrant_cloud_mode_selection"] = "PASS"
        print("2. Qdrant cloud mode selection when both cloud vars configured: PASS")

        # ----------------------------------------------------
        # Test 3: Missing QDRANT_URL when QDRANT_API_KEY is present
        # ----------------------------------------------------
        with patch.dict(os.environ, {"QDRANT_URL": "", "QDRANT_API_KEY": "some-key"}, clear=False):
            reset_qdrant_client()
            try:
                get_qdrant_cloud_config()
                assert False, "Should raise ValueError when only QDRANT_API_KEY is provided"
            except ValueError as err:
                assert "Incomplete Qdrant Cloud configuration" in str(err)
                assert "QDRANT_URL is missing" in str(err)

        results["3_qdrant_missing_url_raises_error"] = "PASS"
        print("3. Incomplete cloud configuration (missing URL) raises clear error: PASS")

        # ----------------------------------------------------
        # Test 4: Missing QDRANT_API_KEY when QDRANT_URL is present
        # ----------------------------------------------------
        with patch.dict(os.environ, {"QDRANT_URL": "https://cluster.qdrant.io", "QDRANT_API_KEY": ""}, clear=False):
            reset_qdrant_client()
            try:
                get_qdrant_cloud_config()
                assert False, "Should raise ValueError when only QDRANT_URL is provided"
            except ValueError as err:
                assert "Incomplete Qdrant Cloud configuration" in str(err)
                assert "QDRANT_API_KEY is missing" in str(err)

        results["4_qdrant_missing_api_key_raises_error"] = "PASS"
        print("4. Incomplete cloud configuration (missing API key) raises clear error: PASS")

        # ----------------------------------------------------
        # Test 5: Invalid QDRANT_URL Protocol
        # ----------------------------------------------------
        with patch.dict(os.environ, {"QDRANT_URL": "ftp://cluster.qdrant.io", "QDRANT_API_KEY": "valid-key"}, clear=False):
            reset_qdrant_client()
            try:
                get_qdrant_cloud_config()
                assert False, "Should raise ValueError when URL protocol is not http/https"
            except ValueError as err:
                assert "Invalid QDRANT_URL" in str(err)

        results["5_qdrant_invalid_url_protocol"] = "PASS"
        print("5. Invalid QDRANT_URL protocol validation: PASS")

        # ----------------------------------------------------
        # Test 6: Cloud Mode Initializes Without Filesystem Locks
        # ----------------------------------------------------
        with patch.dict(os.environ, {"QDRANT_URL": "https://cluster.qdrant.io", "QDRANT_API_KEY": "valid-key"}, clear=False):
            reset_qdrant_client()
            # Explicit call with parameters
            with patch("app.vector_service.QdrantClient") as mock_qc_class:
                mock_qc_class.return_value = MagicMock()
                c = get_qdrant_client(url="https://explicit-cluster.qdrant.io", api_key="explicit-key", timeout=15.0)
                mock_qc_class.assert_called_with(
                    url="https://explicit-cluster.qdrant.io",
                    api_key="explicit-key",
                    timeout=15.0,
                )

        results["6_qdrant_cloud_no_filesystem_locks"] = "PASS"
        print("6. Cloud mode initializes without acquiring local filesystem locks: PASS")

        # ----------------------------------------------------
        # Test 7: Qdrant Collection Dimension Validation
        # ----------------------------------------------------
        mock_client = MagicMock(spec=QdrantClient)
        mock_client.collection_exists.return_value = True
        mock_info = MagicMock()
        mock_info.config.params.vectors.size = 1536  # Mismatched dimension (expected 3072)
        mock_info.config.params.vectors.distance = Distance.COSINE
        mock_client.get_collection.return_value = mock_info

        try:
            ensure_collection(mock_client, collection_name="pdf_chunks", vector_size=3072)
            assert False, "Should raise ValueError on mismatched vector dimensions"
        except ValueError as err:
            assert "already exists with vector size 1536" in str(err)

        results["7_qdrant_dimension_validation"] = "PASS"
        print("7. Existing collection dimension validation rejects schema mismatch: PASS")

        # ----------------------------------------------------
        # Test 8: Qdrant Collection Distance Metric Validation
        # ----------------------------------------------------
        mock_client_dist = MagicMock(spec=QdrantClient)
        mock_client_dist.collection_exists.return_value = True
        mock_info_dist = MagicMock()
        mock_info_dist.config.params.vectors.size = 3072
        mock_info_dist.config.params.vectors.distance = Distance.DOT  # Mismatched distance (expected Cosine)
        mock_client_dist.get_collection.return_value = mock_info_dist

        try:
            ensure_collection(mock_client_dist, collection_name="pdf_chunks", vector_size=3072)
            assert False, "Should raise ValueError on mismatched distance metric"
        except ValueError as err:
            assert "already exists with distance metric" in str(err)
            assert "Cosine" in str(err)

        results["8_qdrant_distance_metric_validation"] = "PASS"
        print("8. Existing collection distance metric validation rejects non-Cosine metric: PASS")

        # ----------------------------------------------------
        # Test 9: Qdrant Local Retrieval and Batch Search Compatibility
        # ----------------------------------------------------
        # Run using an isolated in-memory client
        in_memory_client = QdrantClient(":memory:")
        ensure_collection(in_memory_client, collection_name="test_col", vector_size=4)

        test_chunks = [
            {"chunk_index": 0, "page_number": 1, "text": "Doc 1 text", "embedding": [1.0, 0.0, 0.0, 0.0]},
            {"chunk_index": 1, "page_number": 1, "text": "Doc 1 text continued", "embedding": [0.8, 0.2, 0.0, 0.0]},
        ]
        store_chunks(
            client=in_memory_client,
            chunks=test_chunks,
            document_id="doc_test_01",
            filename="test1.pdf",
            collection_name="test_col",
        )

        test_chunks_doc2 = [
            {"chunk_index": 0, "page_number": 1, "text": "Doc 2 text", "embedding": [0.0, 1.0, 0.0, 0.0]},
        ]
        store_chunks(
            client=in_memory_client,
            chunks=test_chunks_doc2,
            document_id="doc_test_02",
            filename="test2.pdf",
            collection_name="test_col",
        )

        # Single search
        single_res = search_chunks(
            client=in_memory_client,
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=2,
            document_id="doc_test_01",
            collection_name="test_col",
        )
        assert len(single_res) == 2
        assert single_res[0]["document_id"] == "doc_test_01"

        # Batch search
        batch_res = search_chunks_batch(
            client=in_memory_client,
            query_vector=[1.0, 0.0, 0.0, 0.0],
            document_ids=["doc_test_01", "doc_test_02"],
            k_per_doc=2,
            collection_name="test_col",
        )
        assert "doc_test_01" in batch_res
        assert "doc_test_02" in batch_res
        assert len(batch_res["doc_test_01"]) == 2
        assert len(batch_res["doc_test_02"]) == 1

        results["9_qdrant_retrieval_and_batch_compatibility"] = "PASS"
        print("9. Qdrant local retrieval and batch query operations verified: PASS")

        # ----------------------------------------------------
        # Test 10: Qdrant Deletion Compatibility
        # ----------------------------------------------------
        deleted_count = delete_document_chunks(
            client=in_memory_client,
            document_id="doc_test_01",
            collection_name="test_col",
        )
        assert deleted_count == 2
        # Verify doc_test_02 chunks are untouched
        doc2_chunks = search_chunks(
            client=in_memory_client,
            query_vector=[0.0, 1.0, 0.0, 0.0],
            top_k=5,
            document_id="doc_test_02",
            collection_name="test_col",
        )
        assert len(doc2_chunks) == 1

        results["10_qdrant_deletion_compatibility"] = "PASS"
        print("10. Qdrant document-scoped deletion preserves other documents' vectors: PASS")

        # ----------------------------------------------------
        # Test 11: Qdrant API Key Masking
        # ----------------------------------------------------
        assert mask_qdrant_api_key(None) == "<none>"
        assert mask_qdrant_api_key("") == "<none>"
        assert mask_qdrant_api_key("short") == "***"
        masked_cloud_key = mask_qdrant_api_key("th1s-1s-a-very-secret-qdrant-api-key-999")
        assert "secret" not in masked_cloud_key
        assert masked_cloud_key.startswith("th1s")
        assert masked_cloud_key.endswith("-999")
        assert "***" in masked_cloud_key

        results["11_qdrant_api_key_masking"] = "PASS"
        print("11. Qdrant API key masking safety verified: PASS")

        # ----------------------------------------------------
        # Test 12: PostgreSQL Local Pool Mode (QueuePool)
        # ----------------------------------------------------
        reset_engine()
        with patch.dict(os.environ, {"DATABASE_POOL_MODE": "queue"}, clear=False):
            assert get_database_pool_mode() == "queue"

        # Test engine creation with SQLite test URL
        test_sqlite = "sqlite:///:memory:"
        eng_sqlite = get_engine(database_url=test_sqlite, pool_mode="queue")
        assert eng_sqlite is not None

        # Test with mock PostgreSQL URL in queue mode
        mock_pg_url = "postgresql+psycopg://user:pass@localhost:5432/testdb"
        with patch("app.database.m8_database.create_engine") as mock_ce:
            mock_ce.return_value = MagicMock()
            reset_engine()
            eng_pg_queue = get_engine(database_url=mock_pg_url, pool_mode="queue")
            mock_ce.assert_called_once()
            kwargs = mock_ce.call_args[1]
            assert kwargs.get("pool_size") == 5
            assert kwargs.get("max_overflow") == 10
            assert kwargs.get("pool_pre_ping") is True
            assert kwargs.get("poolclass") is None or kwargs.get("poolclass") != NullPool

        results["12_postgres_local_pool_configuration"] = "PASS"
        print("12. PostgreSQL local pool configuration (QueuePool, pool_size=5): PASS")

        # ----------------------------------------------------
        # Test 13: PostgreSQL Production NullPool Configuration
        # ----------------------------------------------------
        reset_engine()
        with patch.dict(os.environ, {"DATABASE_POOL_MODE": "nullpool"}, clear=False):
            assert get_database_pool_mode() == "nullpool"

        with patch("app.database.m8_database.create_engine") as mock_ce:
            mock_ce.return_value = MagicMock()
            reset_engine()
            eng_pg_null = get_engine(database_url=mock_pg_url, pool_mode="nullpool")
            mock_ce.assert_called_once()
            kwargs_null = mock_ce.call_args[1]
            assert kwargs_null.get("poolclass") is NullPool, "Must use NullPool for serverless mode"
            assert "pool_size" not in kwargs_null, "NullPool does not accept pool_size"

        results["13_postgres_nullpool_configuration"] = "PASS"
        print("13. PostgreSQL production NullPool configuration for serverless: PASS")

        # ----------------------------------------------------
        # Test 14: PostgreSQL NullPool Session Lifecycle & Cleanup
        # ----------------------------------------------------
        # Use isolated file-backed SQLite engine configured with NullPool
        temp_dir = Path(tempfile.mkdtemp(prefix="aipdf_test_m10_"))
        temp_db_file = temp_dir / "test_m10_lifecycle.db"
        temp_db_url = f"sqlite:///{temp_db_file.as_posix()}"

        null_engine = create_engine(temp_db_url, poolclass=NullPool, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=null_engine)
        NullSession = sessionmaker(bind=null_engine)

        # Execute session lifecycle
        session = NullSession()
        test_doc = Document(
            id="doc_nullpool_test",
            filename="lifecycle.pdf",
            file_path="/tmp/lifecycle.pdf",
            file_size=1024,
            page_count=2,
            content_hash="hash_nullpool",
            status=DocumentStatus.INDEXED.value,
        )
        session.add(test_doc)
        session.commit()

        # Query back
        fetched = session.query(Document).filter(Document.id == "doc_nullpool_test").first()
        assert fetched is not None
        assert fetched.filename == "lifecycle.pdf"
        assert fetched.status == "indexed"
        session.close()

        # Confirm another session reads committed data cleanly under NullPool
        session2 = NullSession()
        fetched2 = session2.query(Document).filter(Document.id == "doc_nullpool_test").first()
        assert fetched2 is not None
        session2.close()

        null_engine.dispose()
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

        results["14_postgres_nullpool_session_lifecycle"] = "PASS"
        print("14. PostgreSQL NullPool session lifecycle, transactions, and cleanup: PASS")

        # ----------------------------------------------------
        # Test 15: PostgreSQL SSL URL Handling for Remote Cloud
        # ----------------------------------------------------
        # Local connections must NOT have sslmode appended
        assert ensure_ssl_mode("postgresql+psycopg://user:pass@localhost:5432/db") == "postgresql+psycopg://user:pass@localhost:5432/db"
        assert ensure_ssl_mode("postgresql+psycopg://user:pass@127.0.0.1:5432/db") == "postgresql+psycopg://user:pass@127.0.0.1:5432/db"
        assert ensure_ssl_mode("sqlite:///storage/dev.db") == "sqlite:///storage/dev.db"

        # Remote cloud connection without sslmode -> must safely append sslmode=require
        remote_plain = "postgresql+psycopg://user:pass@ep-cool-lake.us-east-2.aws.neon.tech/neondb"
        ssl_applied = ensure_ssl_mode(remote_plain)
        assert "sslmode=require" in ssl_applied

        # Remote cloud connection with existing sslmode -> must preserve without duplicate
        remote_with_ssl = "postgresql+psycopg://user:pass@ep-cool-lake.us-east-2.aws.neon.tech/neondb?sslmode=require"
        assert ensure_ssl_mode(remote_with_ssl) == remote_with_ssl
        assert ssl_applied.count("sslmode") == 1

        # Remote cloud connection with existing query parameters -> appends with &
        remote_with_other = "postgresql+psycopg://user:pass@ep-cool-lake.us-east-2.aws.neon.tech/neondb?channel_binding=prefer"
        ssl_with_other = ensure_ssl_mode(remote_with_other)
        assert "channel_binding=prefer" in ssl_with_other
        assert "sslmode=require" in ssl_with_other
        assert "&sslmode=require" in ssl_with_other

        results["15_postgres_ssl_url_handling"] = "PASS"
        print("15. PostgreSQL SSL URL handling ensures safe sslmode configuration: PASS")

        # ----------------------------------------------------
        # Test 16: PostgreSQL Credential Masking
        # ----------------------------------------------------
        raw_pg_secret = "postgresql+psycopg://neon_admin:SuperSecretPassword999@ep-lake.neon.tech:5432/neondb?sslmode=require"
        masked_pg = mask_database_url(raw_pg_secret)
        assert "SuperSecretPassword999" not in masked_pg
        assert ":***@" in masked_pg
        assert "neon_admin" in masked_pg
        assert "neondb" in masked_pg

        results["16_postgres_credential_masking"] = "PASS"
        print("16. PostgreSQL credential masking safety verified: PASS")

        # ----------------------------------------------------
        # Test 17: Existing Database Models & Status Enum
        # ----------------------------------------------------
        assert DocumentStatus.UPLOADED.value == "uploaded"
        assert DocumentStatus.EXTRACTED.value == "extracted"
        assert DocumentStatus.INDEXING.value == "indexing"
        assert DocumentStatus.INDEXED.value == "indexed"
        assert DocumentStatus.FAILED.value == "failed"

        doc = Document(
            id="doc_test_dict",
            filename="test.pdf",
            file_path="/path/test.pdf",
            file_size=500,
            page_count=1,
            content_hash="h1",
            status=DocumentStatus.INDEXED.value,
        )
        d_dict = doc.to_dict()
        assert d_dict["id"] == "doc_test_dict"
        assert d_dict["status"] == "indexed"

        results["17_database_models_compatibility"] = "PASS"
        print("17. Existing database models and status enum compatibility: PASS")

        print(f"\nALL {len(results)} MODULE 10.2 TESTS PASSED SUCCESSFULLY!")
        return results

    finally:
        reset_engine()
        reset_qdrant_client()


if __name__ == "__main__":
    run_all_module10_tests()
