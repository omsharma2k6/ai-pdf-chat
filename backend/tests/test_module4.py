"""
Module 4 Test Suite: Qdrant Vector Storage and Semantic Retrieval.

Tests:
1. Client and collection initialization.
2. Repeated initialization without collection deletion.
3. Inserting vectors and payload metadata.
4. Correct retrieval of page numbers and chunk text.
5. Similarity search ranking with controlled test vectors.
6. Top-k behavior.
7. Document-level filtering and isolation.
8. Stable point IDs and repeated insertion without duplicates.
9. Rejection of invalid dimensions, NaN and infinite vector values.
10. Empty result behavior.
11. Persistence across client close and reopen.
12. FastAPI endpoint validation (/vectors/store, /vectors/search, /vectors/documents/{id}, /health).
13. Verification that Module 4 tests execute completely offline without Google API calls.
14. Content-based document ID generation and collision prevention across uploads (Fix 1).
15. Safe document-scoped stale-chunk cleanup during re-indexing (Fix 2).
"""

import hashlib
import math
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

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.m8_database import Base
from app.database.m8_dependencies import get_db
from app.main import app
from app.vector_service import (
    close_qdrant_client,
    ensure_collection,
    generate_point_id,
    get_document_chunks,
    get_qdrant_client,
    search_chunks,
    store_chunks,
    validate_vector,
)
from qdrant_client import QdrantClient


def run_all_tests() -> dict:
    print("==================================================")
    print("Module 4 Unit & Acceptance Tests (Qdrant Storage)")
    print("==================================================")
    results = {}

    # ----------------------------------------------------
    # Test 1: Client and collection initialization
    # ----------------------------------------------------
    client = QdrantClient(":memory:")
    ensure_collection(client, collection_name="test_col_init", vector_size=4)
    assert client.collection_exists("test_col_init"), "Collection was not created"
    info = client.get_collection("test_col_init")
    assert info.config.params.vectors.size == 4, "Incorrect vector dimension"
    results["1_client_and_collection_init"] = "PASS"
    print("1. Client and collection initialization: PASS")

    # ----------------------------------------------------
    # Test 2: Repeated initialization without collection deletion
    # ----------------------------------------------------
    # Insert a dummy point first
    sample_chunk = [
        {"embedding": [0.1, 0.2, 0.3, 0.4], "page_number": 1, "text": "initial content"}
    ]
    store_chunks(client, sample_chunk, document_id="doc_init", collection_name="test_col_init")

    # Calling ensure_collection again on existing collection must not delete data
    ensure_collection(client, collection_name="test_col_init", vector_size=4)
    res_after = search_chunks(client, [0.1, 0.2, 0.3, 0.4], top_k=1, collection_name="test_col_init")
    assert len(res_after) == 1, "Repeated initialization wiped existing data"
    assert res_after[0]["text"] == "initial content"
    results["2_repeated_init_preserves_data"] = "PASS"
    print("2. Repeated initialization without collection deletion: PASS")

    # ----------------------------------------------------
    # Test 3: Inserting vectors and payload metadata
    # ----------------------------------------------------
    client_3 = QdrantClient(":memory:")
    chunks_3 = [
        {"embedding": [1.0, 0.0, 0.0, 0.0], "page_number": 1, "text": "Chunk on page 1", "chunk_index": 0},
        {"embedding": [0.0, 1.0, 0.0, 0.0], "page_number": 2, "text": "Chunk on page 2", "chunk_index": 1},
    ]
    count_3 = store_chunks(
        client_3,
        chunks_3,
        document_id="doc_3",
        filename="lecture_notes.pdf",
        collection_name="col_3",
    )
    assert count_3 == 2, f"Expected 2 stored chunks, got {count_3}"
    results["3_inserting_vectors_and_metadata"] = "PASS"
    print("3. Inserting vectors and payload metadata: PASS")

    # ----------------------------------------------------
    # Test 4: Correct retrieval of page numbers and chunk text
    # ----------------------------------------------------
    res_4 = search_chunks(client_3, [1.0, 0.0, 0.0, 0.0], top_k=1, collection_name="col_3")
    assert len(res_4) == 1
    assert res_4[0]["page_number"] == 1
    assert res_4[0]["text"] == "Chunk on page 1"
    assert res_4[0]["filename"] == "lecture_notes.pdf"
    assert res_4[0]["document_id"] == "doc_3"
    results["4_correct_retrieval_of_page_and_text"] = "PASS"
    print("4. Correct retrieval of page numbers and chunk text: PASS")

    # ----------------------------------------------------
    # Test 5: Similarity search ranking with controlled test vectors
    # ----------------------------------------------------
    client_5 = QdrantClient(":memory:")
    controlled_chunks = [
        {"embedding": [1.0, 0.0, 0.0, 0.0], "page_number": 1, "text": "Direct match vector"},
        {"embedding": [0.7, 0.7, 0.0, 0.0], "page_number": 1, "text": "Partial match vector"},
        {"embedding": [0.0, 1.0, 0.0, 0.0], "page_number": 1, "text": "Orthogonal vector"},
    ]
    store_chunks(client_5, controlled_chunks, document_id="doc_rank", collection_name="col_rank")

    query_v = [1.0, 0.0, 0.0, 0.0]
    rank_res = search_chunks(client_5, query_v, top_k=3, collection_name="col_rank")
    assert len(rank_res) == 3
    assert rank_res[0]["text"] == "Direct match vector"
    assert rank_res[1]["text"] == "Partial match vector"
    assert rank_res[2]["text"] == "Orthogonal vector"
    assert rank_res[0]["score"] > rank_res[1]["score"] > rank_res[2]["score"]
    results["5_similarity_ranking_controlled"] = "PASS"
    print("5. Similarity search ranking with controlled vectors: PASS")

    # ----------------------------------------------------
    # Test 6: Top-k behavior
    # ----------------------------------------------------
    top1 = search_chunks(client_5, query_v, top_k=1, collection_name="col_rank")
    assert len(top1) == 1
    top2 = search_chunks(client_5, query_v, top_k=2, collection_name="col_rank")
    assert len(top2) == 2
    top10 = search_chunks(client_5, query_v, top_k=10, collection_name="col_rank")
    assert len(top10) == 3  # Only 3 points exist
    results["6_top_k_behavior"] = "PASS"
    print("6. Top-k behavior: PASS")

    # ----------------------------------------------------
    # Test 7: Document-level filtering and isolation
    # ----------------------------------------------------
    client_7 = QdrantClient(":memory:")
    # doc_A has an orthogonal chunk
    store_chunks(
        client_7,
        [{"embedding": [0.0, 1.0, 0.0, 0.0], "page_number": 1, "text": "docA chunk"}],
        document_id="doc_A",
        collection_name="col_filter",
    )
    # doc_B has a perfect match chunk
    store_chunks(
        client_7,
        [{"embedding": [1.0, 0.0, 0.0, 0.0], "page_number": 1, "text": "docB chunk"}],
        document_id="doc_B",
        collection_name="col_filter",
    )

    # Search with document filter for doc_A: must NOT return doc_B chunk even though doc_B is a better match
    filtered_res = search_chunks(
        client_7,
        query_vector=[1.0, 0.0, 0.0, 0.0],
        top_k=5,
        document_id="doc_A",
        collection_name="col_filter",
    )
    assert len(filtered_res) == 1
    assert filtered_res[0]["document_id"] == "doc_A"
    assert filtered_res[0]["text"] == "docA chunk"
    results["7_document_filtering_isolation"] = "PASS"
    print("7. Document-level filtering and isolation: PASS")

    # ----------------------------------------------------
    # Test 8: Stable point IDs and repeated insertion without duplicates
    # ----------------------------------------------------
    client_8 = QdrantClient(":memory:")
    chunks_dup = [
        {"embedding": [0.5, 0.5, 0.5, 0.5], "page_number": 1, "text": "stable chunk 0", "chunk_index": 0},
        {"embedding": [0.5, 0.5, 0.5, 0.5], "page_number": 1, "text": "stable chunk 1", "chunk_index": 1},
    ]
    # Insert once
    store_chunks(client_8, chunks_dup, document_id="doc_dup", collection_name="col_dup")
    # Insert again (identical doc and chunk indices)
    store_chunks(client_8, chunks_dup, document_id="doc_dup", collection_name="col_dup")

    # Verify deterministic UUID point IDs
    expected_id_0 = generate_point_id("doc_dup", 0)
    expected_id_1 = generate_point_id("doc_dup", 1)
    all_chunks = get_document_chunks(client_8, document_id="doc_dup", collection_name="col_dup")
    assert len(all_chunks) == 2, f"Expected exactly 2 points without duplicates, got {len(all_chunks)}"
    assert all_chunks[0]["point_id"] == expected_id_0
    assert all_chunks[1]["point_id"] == expected_id_1
    results["8_stable_point_ids_no_duplicates"] = "PASS"
    print("8. Stable point IDs and duplicate prevention: PASS")

    # ----------------------------------------------------
    # Test 9: Rejection of invalid dimensions, NaN and infinite vector values
    # ----------------------------------------------------
    # Case A: NaN in vector
    try:
        validate_vector([0.1, float("nan"), 0.3])
        assert False, "Expected ValueError on NaN"
    except ValueError as err:
        assert "finite" in str(err)

    # Case B: Inf in vector
    try:
        validate_vector([0.1, float("inf"), 0.3])
        assert False, "Expected ValueError on Inf"
    except ValueError as err:
        assert "finite" in str(err)

    # Case C: Dimension mismatch
    try:
        validate_vector([0.1, 0.2], expected_dim=4)
        assert False, "Expected ValueError on dimension mismatch"
    except ValueError as err:
        assert "does not match expected dimension" in str(err)

    # Case D: Empty vector
    try:
        validate_vector([])
        assert False, "Expected ValueError on empty vector"
    except ValueError as err:
        assert "non-empty" in str(err)

    # Case E: Empty document_id in store_chunks
    try:
        store_chunks(client_8, [{"embedding": [0.1, 0.2], "page_number": 1, "text": "t"}], document_id="")
        assert False, "Expected ValueError on empty document_id"
    except ValueError as err:
        assert "document_id" in str(err)

    results["9_rejection_of_invalid_vectors"] = "PASS"
    print("9. Rejection of invalid dimensions, NaN, and infinite vector values: PASS")

    # ----------------------------------------------------
    # Test 10: Empty result behavior
    # ----------------------------------------------------
    client_10 = QdrantClient(":memory:")
    # Search on non-existent collection
    empty_res_1 = search_chunks(client_10, [0.1, 0.2, 0.3, 0.4], collection_name="ghost_col")
    assert empty_res_1 == [], "Expected [] on non-existent collection"

    # Search with non-matching filter
    ensure_collection(client_10, collection_name="empty_test_col", vector_size=2)
    empty_res_2 = search_chunks(client_10, [0.1, 0.2], document_id="non_existent", collection_name="empty_test_col")
    assert empty_res_2 == [], "Expected [] on empty search result"
    results["10_empty_result_behavior"] = "PASS"
    print("10. Empty result behavior: PASS")

    # ----------------------------------------------------
    # Test 11: Persistence across client close and reopen
    # ----------------------------------------------------
    tmp_persist_dir = tempfile.mkdtemp()
    try:
        # Create persistent client 1
        p_client_1 = get_qdrant_client(storage_path=tmp_persist_dir)
        store_chunks(
            p_client_1,
            [{"embedding": [0.8, 0.6], "page_number": 1, "text": "Persistent knowledge chunk"}],
            document_id="doc_persist",
            collection_name="col_persist",
        )
        p_client_1.close()

        # Reopen persistent client 2 at the exact same directory
        p_client_2 = get_qdrant_client(storage_path=tmp_persist_dir)
        persisted_res = search_chunks(
            p_client_2,
            query_vector=[0.8, 0.6],
            top_k=1,
            collection_name="col_persist",
        )
        assert len(persisted_res) == 1, "Data did not persist across close and reopen"
        assert persisted_res[0]["text"] == "Persistent knowledge chunk"
        assert persisted_res[0]["document_id"] == "doc_persist"
        p_client_2.close()
    finally:
        shutil.rmtree(tmp_persist_dir, ignore_errors=True)

    results["11_persistence_across_close_and_reopen"] = "PASS"
    print("11. Persistence across client close and reopen: PASS")

    # ----------------------------------------------------
    # Test 12: FastAPI endpoint validation
    # ----------------------------------------------------
    # Create an isolated test client with in-memory Qdrant instance
    api_test_qdrant = QdrantClient(":memory:")

    with patch("app.main.get_qdrant_client", return_value=api_test_qdrant):
        api_client = TestClient(app)

        # 12.A: Health check endpoint
        health_resp = api_client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        # 12.B: POST /vectors/store (valid request)
        store_payload = {
            "document_id": "api_doc_1",
            "filename": "os_syllabus.pdf",
            "chunks": [
                {
                    "page_number": 1,
                    "text": "Processes and threads in operating systems.",
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                    "chunk_index": 0,
                },
                {
                    "page_number": 2,
                    "text": "Virtual memory and page replacement policies.",
                    "embedding": [0.0, 1.0, 0.0, 0.0],
                    "chunk_index": 1,
                },
            ],
        }
        store_resp = api_client.post("/vectors/store", json=store_payload)
        assert store_resp.status_code == 200, f"Expected 200, got {store_resp.status_code}: {store_resp.text}"
        store_data = store_resp.json()
        assert store_data["status"] == "success"
        assert store_data["document_id"] == "api_doc_1"
        assert store_data["chunks_stored"] == 2

        # 12.C: POST /vectors/store (empty chunks list -> 400)
        empty_store_resp = api_client.post(
            "/vectors/store",
            json={"document_id": "api_doc_1", "chunks": []},
        )
        assert empty_store_resp.status_code == 400

        # 12.D: POST /vectors/search (valid query)
        search_payload = {
            "query_vector": [1.0, 0.0, 0.0, 0.0],
            "top_k": 2,
            "document_id": "api_doc_1",
        }
        search_resp = api_client.post("/vectors/search", json=search_payload)
        assert search_resp.status_code == 200
        search_data = search_resp.json()
        assert search_data["results_count"] == 2
        assert search_data["results"][0]["page_number"] == 1
        assert "Processes" in search_data["results"][0]["text"]

        # 12.E: POST /vectors/search (invalid dimension -> 400)
        invalid_search_resp = api_client.post(
            "/vectors/search",
            json={"query_vector": [1.0, 0.0], "top_k": 2},  # Dimension 2 vs Collection 4
        )
        assert invalid_search_resp.status_code == 400

        # 12.F: GET /vectors/documents/{document_id}
        doc_chunks_resp = api_client.get("/vectors/documents/api_doc_1")
        assert doc_chunks_resp.status_code == 200
        doc_chunks_data = doc_chunks_resp.json()
        assert doc_chunks_data["document_id"] == "api_doc_1"
        assert doc_chunks_data["total_chunks"] == 2
        assert doc_chunks_data["chunks"][0]["chunk_index"] == 0
        assert doc_chunks_data["chunks"][1]["chunk_index"] == 1

    results["12_fastapi_endpoints_validation"] = "PASS"
    print("12. FastAPI endpoint validation (/vectors/store, /vectors/search, /vectors/documents/{id}): PASS")

    # ----------------------------------------------------
    # Test 13: Offline safety assertion (No Google API calls in Module 4)
    # ----------------------------------------------------
    # Ensure vector_service does not import or call Google genai
    import app.vector_service as vs
    assert not hasattr(vs, "genai"), "vector_service must not import google genai"
    results["13_offline_safety_no_google_api_calls"] = "PASS"
    print("13. Offline safety verification (no Google API calls): PASS")

    # ----------------------------------------------------
    # Test 14: Content-based document ID generation (Fix 1)
    # ----------------------------------------------------
    # Generate two distinct test PDFs using PyMuPDF
    doc_a = pymupdf.open()
    p_a = doc_a.new_page()
    p_a.insert_text((50, 72), "Document A unique content for hashing test")
    pdf_bytes_a = doc_a.tobytes()
    doc_a.close()

    doc_b = pymupdf.open()
    p_b = doc_b.new_page()
    p_b.insert_text((50, 72), "Document B distinct content for hashing test")
    pdf_bytes_b = doc_b.tobytes()
    doc_b.close()

    expected_id_a = f"doc_{hashlib.sha256(pdf_bytes_a).hexdigest()}"
    expected_id_b = f"doc_{hashlib.sha256(pdf_bytes_b).hexdigest()}"
    assert expected_id_a != expected_id_b, "Hash collision between distinct PDFs"

    # Set up isolated in-memory SQLite database and temporary storage directory
    temp_storage_dir = Path(tempfile.mkdtemp(prefix="aipdf_test_m4_storage_"))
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
        with patch("app.main.PDF_STORAGE_DIR", temp_storage_dir), \
             patch("app.config.PDF_STORAGE_DIR", temp_storage_dir):

            upload_client = TestClient(app)

            # 14.1: Same PDF bytes and same filename produce the same document ID
            resp_a1 = upload_client.post(
                "/documents/upload",
                files={"file": ("same_name.pdf", pdf_bytes_a, "application/pdf")},
            )
            assert resp_a1.status_code == 200, f"Upload failed: {resp_a1.text}"
            data_a1 = resp_a1.json()
            assert data_a1["document_id"] == expected_id_a

            resp_a2 = upload_client.post(
                "/documents/upload",
                files={"file": ("same_name.pdf", pdf_bytes_a, "application/pdf")},
            )
            assert resp_a2.status_code == 200
            data_a2 = resp_a2.json()
            assert data_a2["document_id"] == expected_id_a
            assert data_a1["document_id"] == data_a2["document_id"], "Repeated upload did not yield identical document_id"

            # 14.2: Different PDF bytes with the same filename produce different document IDs
            resp_b1 = upload_client.post(
                "/documents/upload",
                files={"file": ("same_name.pdf", pdf_bytes_b, "application/pdf")},
            )
            assert resp_b1.status_code == 200
            data_b1 = resp_b1.json()
            assert data_b1["document_id"] == expected_id_b
            assert data_b1["document_id"] != data_a1["document_id"], "Different PDF bytes produced the same document_id"
            # Verify filename display metadata is preserved
            assert data_b1["filename"] == "same_name.pdf"

            # 14.3: Changing the filename without changing PDF bytes does not change the content-based ID
            resp_a_renamed = upload_client.post(
                "/documents/upload",
                files={"file": ("completely_different_name.pdf", pdf_bytes_a, "application/pdf")},
            )
            assert resp_a_renamed.status_code == 200
            data_a_renamed = resp_a_renamed.json()
            assert data_a_renamed["document_id"] == expected_id_a, "Document ID changed when only filename differed"
            assert data_a_renamed["filename"] == "completely_different_name.pdf"

            # 14.4: Existing upload response structure regression check
            assert "page_count" in data_a1 and data_a1["page_count"] == 1
            assert "pages" in data_a1 and len(data_a1["pages"]) == 1
            assert "Document A unique content" in data_a1["pages"][0]["text"]
            assert "document_id" in data_a1 and data_a1["document_id"].startswith("doc_")
            results["14_content_based_document_id"] = "PASS"
            print("14. Content-based document ID generation & collision prevention: PASS")
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()
        shutil.rmtree(temp_storage_dir, ignore_errors=True)

    # ----------------------------------------------------
    # Test 15: Safe stale-chunk cleanup during re-indexing (Fix 2)
    # ----------------------------------------------------
    client_15 = QdrantClient(":memory:")
    col_reindex = "col_reindex_test"

    # 15.1: Store 10 chunks, then re-index 4 chunks under the same document ID; verify only 4 remain
    ten_chunks = [
        {
            "embedding": [float(i + 1), 0.0, 0.0, 0.0],
            "page_number": (i // 2) + 1,
            "text": f"Initial chunk content {i}",
            "chunk_index": i,
        }
        for i in range(10)
    ]
    count_10 = store_chunks(
        client_15,
        ten_chunks,
        document_id="doc_shrink_test",
        filename="shrink.pdf",
        collection_name=col_reindex,
    )
    assert count_10 == 10
    chunks_before = get_document_chunks(client_15, document_id="doc_shrink_test", collection_name=col_reindex)
    assert len(chunks_before) == 10, f"Expected 10 chunks, found {len(chunks_before)}"

    # Re-index with only 4 chunks (indices 0..3) under the exact same document ID
    four_chunks = [
        {
            "embedding": [float(i + 1), 0.5, 0.0, 0.0],
            "page_number": 1,
            "text": f"Updated chunk content {i}",
            "chunk_index": i,
        }
        for i in range(4)
    ]
    count_4 = store_chunks(
        client_15,
        four_chunks,
        document_id="doc_shrink_test",
        filename="shrink.pdf",
        collection_name=col_reindex,
    )
    assert count_4 == 4
    chunks_after = get_document_chunks(client_15, document_id="doc_shrink_test", collection_name=col_reindex)
    assert len(chunks_after) == 4, f"Expected 4 chunks after re-index, found {len(chunks_after)}"
    stored_indices = {c["chunk_index"] for c in chunks_after}
    assert stored_indices == {0, 1, 2, 3}, f"Unexpected chunk indices remaining: {stored_indices}"
    for c in chunks_after:
        assert c["text"].startswith("Updated chunk content"), f"Stale chunk content found: {c['text']}"

    # 15.2: Verify a search cannot return the stale trailing chunks (chunks 4-9)
    # Search for vector closest to old chunk 9: [10.0, 0.0, 0.0, 0.0]
    search_stale = search_chunks(
        client_15,
        query_vector=[10.0, 0.0, 0.0, 0.0],
        top_k=10,
        document_id="doc_shrink_test",
        collection_name=col_reindex,
    )
    assert len(search_stale) == 4, f"Search returned {len(search_stale)} points, expected only 4 active points"
    search_texts = [r["text"] for r in search_stale]
    for stale_idx in range(4, 10):
        assert f"Initial chunk content {stale_idx}" not in search_texts, f"Stale chunk {stale_idx} returned in search!"

    # 15.3: Store chunks for two documents, re-index one, and verify the other document remains unchanged
    doc_alpha_chunks = [
        {"embedding": [1.0, 0.0, 0.0, 0.0], "page_number": 1, "text": "Alpha chunk 0", "chunk_index": 0},
        {"embedding": [0.0, 1.0, 0.0, 0.0], "page_number": 1, "text": "Alpha chunk 1", "chunk_index": 1},
        {"embedding": [0.0, 0.0, 1.0, 0.0], "page_number": 2, "text": "Alpha chunk 2", "chunk_index": 2},
    ]
    doc_beta_chunks = [
        {"embedding": [0.5, 0.5, 0.0, 0.0], "page_number": 1, "text": "Beta chunk 0", "chunk_index": 0},
        {"embedding": [0.0, 0.5, 0.5, 0.0], "page_number": 2, "text": "Beta chunk 1", "chunk_index": 1},
        {"embedding": [0.0, 0.0, 0.5, 0.5], "page_number": 3, "text": "Beta chunk 2", "chunk_index": 2},
    ]
    store_chunks(client_15, doc_alpha_chunks, document_id="doc_alpha", collection_name=col_reindex)
    store_chunks(client_15, doc_beta_chunks, document_id="doc_beta", collection_name=col_reindex)

    # Re-index doc_alpha with only 1 chunk
    store_chunks(
        client_15,
        [{"embedding": [1.0, 1.0, 0.0, 0.0], "page_number": 1, "text": "Alpha updated single chunk", "chunk_index": 0}],
        document_id="doc_alpha",
        collection_name=col_reindex,
    )
    alpha_remaining = get_document_chunks(client_15, document_id="doc_alpha", collection_name=col_reindex)
    assert len(alpha_remaining) == 1
    assert alpha_remaining[0]["text"] == "Alpha updated single chunk"

    # Verify doc_beta points are completely untouched
    beta_remaining = get_document_chunks(client_15, document_id="doc_beta", collection_name=col_reindex)
    assert len(beta_remaining) == 3, f"doc_beta was modified! Found {len(beta_remaining)} chunks"
    beta_texts = [b["text"] for b in beta_remaining]
    assert beta_texts == ["Beta chunk 0", "Beta chunk 1", "Beta chunk 2"]

    # 15.4: Verify invalid vectors do not trigger deletion of previously stored chunks
    doc_safe_chunks = [
        {"embedding": [0.1, 0.2, 0.3, 0.4], "page_number": 1, "text": "Safe chunk 0", "chunk_index": 0},
        {"embedding": [0.2, 0.3, 0.4, 0.5], "page_number": 1, "text": "Safe chunk 1", "chunk_index": 1},
    ]
    store_chunks(client_15, doc_safe_chunks, document_id="doc_safe", collection_name=col_reindex)
    assert len(get_document_chunks(client_15, document_id="doc_safe", collection_name=col_reindex)) == 2

    # Attempt re-indexing with an invalid vector containing NaN
    try:
        store_chunks(
            client_15,
            [
                {"embedding": [0.1, float("nan"), 0.3, 0.4], "page_number": 1, "text": "Bad chunk", "chunk_index": 0}
            ],
            document_id="doc_safe",
            collection_name=col_reindex,
        )
        assert False, "Expected ValueError on NaN vector during re-index"
    except ValueError:
        pass

    # Verify original chunks are completely intact
    safe_after_err = get_document_chunks(client_15, document_id="doc_safe", collection_name=col_reindex)
    assert len(safe_after_err) == 2, "Original chunks were lost during failed re-indexing"
    assert safe_after_err[0]["text"] == "Safe chunk 0"
    assert safe_after_err[1]["text"] == "Safe chunk 1"

    # 15.5: Verify repeated storage with the same chunk set remains idempotent
    store_chunks(client_15, four_chunks, document_id="doc_shrink_test", collection_name=col_reindex)
    chunks_idem = get_document_chunks(client_15, document_id="doc_shrink_test", collection_name=col_reindex)
    assert len(chunks_idem) == 4, f"Repeated storage changed count to {len(chunks_idem)}"

    # 15.6: Empty batch contract: store_chunks with empty list returns 0 and does not erase document
    empty_result = store_chunks(client_15, [], document_id="doc_shrink_test", collection_name=col_reindex)
    assert empty_result == 0
    chunks_after_empty = get_document_chunks(client_15, document_id="doc_shrink_test", collection_name=col_reindex)
    assert len(chunks_after_empty) == 4, "Empty batch erroneously erased document chunks"

    results["15_stale_chunk_cleanup_reindexing"] = "PASS"
    print("15. Safe document-scoped stale-chunk cleanup during re-indexing: PASS")

    close_qdrant_client()

    print("\nALL 15 MODULE 4 TESTS PASSED!")
    return results


if __name__ == "__main__":
    run_all_tests()
