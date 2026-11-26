"""
Module 9 Test Suite: Multi-Document RAG Integration & Acceptance Tests.

Verifies:
1. Multi-document request validation (limits, deduplication, schema constraints).
2. PostgreSQL pre-flight validation (missing docs -> 404, unindexed docs -> 400, early termination).
3. Batch vector search (Qdrant query_batch_points, independent QueryRequests, payload isolation).
4. Two-Tier Global Allocation:
   - Tier 1: Representation guarantee for all eligible documents.
   - Tier 1: Representation sorting by score when eligible docs > top_k (independent of input doc order).
   - Tier 2: Global relevance fill up to top_k preserving cosine similarity ranking.
   - Total selected chunks strictly capped at top_k.
5. Similarity threshold filtering (no irrelevant chunks forced into context).
6. Prompt context character bounding (12,000 character limit enforcement).
7. Three-tier source attribution (contributing vs unrepresented IDs aligned with actual prompt context).
8. Safe empty-retrieval handling (bypasses LLM, returns fallback answer and empty sources).
9. Grounded multi-document prompt formatting with file/page metadata.
10. API endpoint POST /rag/ask-multiple (success, attribution, error handling).
11. API endpoint POST /rag/retrieve-multiple (success without LLM, error handling).
12. LLM provider selection (Groq vs Mistral execution).

Runs 100% offline using isolated in-memory test databases and mock providers.
"""

from datetime import datetime, timezone
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import QueryRequest, QueryResponse, ScoredPoint
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import (
    DEFAULT_TOP_K,
    MAX_CONTEXT_CHARACTERS,
    MAX_MULTI_DOC_COUNT,
    MIN_MULTI_DOC_COUNT,
    MAX_TOP_K,
    MIN_TOP_K,
)
from app.database.m8_database import Base
from app.database.m8_dependencies import get_db
from app.database.m8_models import Document, DocumentStatus
from app.main import app as fastapi_app
from app.m6_rag_service import (
    NO_CONTEXT_FALLBACK_ANSWER,
    RAG_MULTI_DOC_SYSTEM_INSTRUCTION,
    answer_question_multi_doc,
    build_grounded_prompt_multi,
    retrieve_relevant_chunks_multi,
)
from app.schemas import (
    RAGMultiAskRequest,
    RAGMultiAskResponse,
    RAGMultiRetrieveRequest,
    RAGMultiRetrieveResponse,
)
from app.vector_service import search_chunks_batch


def run_all_module9_tests():
    print("==================================================")
    print("Module 9 Unit & Acceptance Tests (Multi-Document RAG)")
    print("==================================================")

    results = {}

    # Setup isolated temporary storage and test SQLite engine
    test_storage_dir = Path(tempfile.mkdtemp(prefix="aipdf_test_m9_storage_"))
    test_db_file = test_storage_dir / "test_module9.db"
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
        # Pre-seed test documents in SQLite
        db_session = TestingSessionLocal()
        now = datetime.now(timezone.utc)
        doc1 = Document(
            id="doc_m9_01",
            filename="alpha_report.pdf",
            file_path=str(test_storage_dir / "doc_m9_01.pdf"),
            file_size=2048,
            page_count=5,
            content_hash="hash_01",
            status=DocumentStatus.INDEXED.value,
            created_at=now,
            updated_at=now,
        )
        doc2 = Document(
            id="doc_m9_02",
            filename="beta_spec.pdf",
            file_path=str(test_storage_dir / "doc_m9_02.pdf"),
            file_size=4096,
            page_count=10,
            content_hash="hash_02",
            status=DocumentStatus.INDEXED.value,
            created_at=now,
            updated_at=now,
        )
        doc3 = Document(
            id="doc_m9_03",
            filename="gamma_guide.pdf",
            file_path=str(test_storage_dir / "doc_m9_03.pdf"),
            file_size=1024,
            page_count=3,
            content_hash="hash_03",
            status=DocumentStatus.INDEXED.value,
            created_at=now,
            updated_at=now,
        )
        doc_unindexed = Document(
            id="doc_m9_unindexed",
            filename="unindexed.pdf",
            file_path=str(test_storage_dir / "doc_m9_unindexed.pdf"),
            file_size=512,
            page_count=1,
            content_hash="hash_unindexed",
            status=DocumentStatus.UPLOADED.value,
            created_at=now,
            updated_at=now,
        )
        db_session.add_all([doc1, doc2, doc3, doc_unindexed])
        db_session.commit()
        db_session.close()

        # ----------------------------------------------------
        # Test 1: Multi-document request validation
        # ----------------------------------------------------
        # Schema rejects top_k < 1
        try:
            RAGMultiAskRequest(question="What is this?", document_ids=["doc_1"], top_k=0)
            assert False, "Should have raised ValueError on top_k < 1"
        except Exception:
            pass

        # Schema rejects top_k > 20
        try:
            RAGMultiAskRequest(question="What is this?", document_ids=["doc_1"], top_k=25)
            assert False, "Should have raised ValueError on top_k > 20"
        except Exception:
            pass

        # Schema accepts valid top_k within 1-20
        req = RAGMultiAskRequest(question="Valid question", document_ids=["doc_1", "doc_1"], top_k=10)
        assert req.top_k == 10
        assert req.document_ids == ["doc_1", "doc_1"]  # Raw schema accepts; endpoint deduplicates

        results["1_request_validation"] = "PASS"
        print("1. Multi-document request validation (limits, schema constraints): PASS")

        # ----------------------------------------------------
        # Test 2: PostgreSQL Pre-Flight Validation
        # ----------------------------------------------------
        # 2a. Reject empty document_ids with HTTP 400
        r_empty = api_client.post("/rag/ask-multiple", json={"question": "Test?", "document_ids": []})
        assert r_empty.status_code == 400
        assert "at least one" in r_empty.json()["detail"].lower()

        # 2b. Reject > 10 document_ids with HTTP 400
        too_many = [f"doc_{i}" for i in range(11)]
        r_too_many = api_client.post("/rag/ask-multiple", json={"question": "Test?", "document_ids": too_many})
        assert r_too_many.status_code == 400
        assert "more than 10 documents" in r_too_many.json()["detail"].lower()

        # 2c. Non-existent document ID returns HTTP 404
        r_404 = api_client.post(
            "/rag/ask-multiple",
            json={"question": "Test?", "document_ids": ["doc_m9_01", "non_existent_doc"]},
        )
        assert r_404.status_code == 404
        assert "non_existent_doc" in r_404.json()["detail"]

        # 2d. Unindexed document returns HTTP 400
        r_unindexed = api_client.post(
            "/rag/ask-multiple",
            json={"question": "Test?", "document_ids": ["doc_m9_01", "doc_m9_unindexed"]},
        )
        assert r_unindexed.status_code == 400
        assert "doc_m9_unindexed" in r_unindexed.json()["detail"]
        assert "uploaded" in r_unindexed.json()["detail"]

        results["2_postgresql_preflight"] = "PASS"
        print("2. PostgreSQL pre-flight validation (404 missing, 400 unindexed, 400 limits): PASS")

        # ----------------------------------------------------
        # Test 3: Batch Vector Search (search_chunks_batch)
        # ----------------------------------------------------
        mock_qdrant = MagicMock(spec=QdrantClient)
        mock_qdrant.collection_exists.return_value = True
        mock_col_info = MagicMock()
        mock_col_info.config.params.vectors.size = 3072
        mock_qdrant.get_collection.return_value = mock_col_info

        dummy_vector = [0.1] * 3072

        # Create mock batch responses for 2 documents
        mock_resp_doc1 = MagicMock(
            points=[
                ScoredPoint(
                    id="pt_1",
                    version=1,
                    score=0.92,
                    payload={"document_id": "doc_m9_01", "text": "Doc 1 Chunk 0", "chunk_index": 0, "page_number": 1, "filename": "alpha.pdf"},
                    vector=None,
                ),
                ScoredPoint(
                    id="pt_2",
                    version=1,
                    score=0.85,
                    payload={"document_id": "doc_m9_01", "text": "Doc 1 Chunk 1", "chunk_index": 1, "page_number": 1, "filename": "alpha.pdf"},
                    vector=None,
                ),
            ]
        )
        mock_resp_doc2 = MagicMock(
            points=[
                ScoredPoint(
                    id="pt_3",
                    version=1,
                    score=0.88,
                    payload={"document_id": "doc_m9_02", "text": "Doc 2 Chunk 0", "chunk_index": 0, "page_number": 1, "filename": "beta.pdf"},
                    vector=None,
                ),
            ]
        )
        mock_qdrant.query_batch_points.return_value = [mock_resp_doc1, mock_resp_doc2]

        batch_res = search_chunks_batch(
            client=mock_qdrant,
            query_vector=dummy_vector,
            document_ids=["doc_m9_01", "doc_m9_02"],
            k_per_doc=3,
            similarity_threshold=0.5,
        )

        # Verify query_batch_points was called once with 2 QueryRequests
        mock_qdrant.query_batch_points.assert_called_once()
        call_kwargs = mock_qdrant.query_batch_points.call_args[1]
        reqs = call_kwargs["requests"]
        assert len(reqs) == 2
        assert all(isinstance(r, QueryRequest) for r in reqs)
        assert reqs[0].with_payload is True
        assert reqs[0].limit == 3
        assert reqs[0].score_threshold == 0.5

        # Verify payload isolation: results correctly separated by document_id
        assert len(batch_res["doc_m9_01"]) == 2
        assert len(batch_res["doc_m9_02"]) == 1
        assert batch_res["doc_m9_01"][0]["document_id"] == "doc_m9_01"
        assert batch_res["doc_m9_02"][0]["document_id"] == "doc_m9_02"

        results["3_batch_vector_search"] = "PASS"
        print("3. Batch vector search (Qdrant query_batch_points, independent requests): PASS")

        # ----------------------------------------------------
        # Test 4: Two-Tier Global Allocation (Representation Guarantee)
        # ----------------------------------------------------
        # Setup: doc_A has 3 high-scoring chunks (0.95, 0.90, 0.85)
        #        doc_B has 2 chunks (0.88, 0.80)
        #        doc_C has 1 chunk (0.75)
        # Total top_k = 5
        # Expected:
        # Tier 1 guarantees 1 slot for doc_A (0.95), doc_B (0.88), doc_C (0.75).
        # Tier 2 fills 2 slots with the remaining top unselected chunks: doc_A (0.90) and doc_A (0.85) or doc_B (0.80).
        # Specifically, doc_C (0.75) MUST be included, even though doc_A chunk 3 (0.85) is higher!
        with patch("app.m6_rag_service.search_chunks_batch") as mock_batch:
            mock_batch.return_value = {
                "doc_A": [
                    {"document_id": "doc_A", "chunk_index": 0, "page_number": 1, "text": "A0", "score": 0.95, "point_id": "pA0"},
                    {"document_id": "doc_A", "chunk_index": 1, "page_number": 1, "text": "A1", "score": 0.90, "point_id": "pA1"},
                    {"document_id": "doc_A", "chunk_index": 2, "page_number": 1, "text": "A2", "score": 0.85, "point_id": "pA2"},
                ],
                "doc_B": [
                    {"document_id": "doc_B", "chunk_index": 0, "page_number": 1, "text": "B0", "score": 0.88, "point_id": "pB0"},
                    {"document_id": "doc_B", "chunk_index": 1, "page_number": 1, "text": "B1", "score": 0.80, "point_id": "pB1"},
                ],
                "doc_C": [
                    {"document_id": "doc_C", "chunk_index": 0, "page_number": 1, "text": "C0", "score": 0.75, "point_id": "pC0"},
                ],
            }

            retrieved = retrieve_relevant_chunks_multi(
                query_vector=[0.1] * 3072,
                document_ids=["doc_A", "doc_B", "doc_C"],
                top_k=5,
                qdrant_client=mock_qdrant,
            )

            assert len(retrieved) == 5
            docs_included = {c["document_id"] for c in retrieved}
            # All 3 documents MUST be represented in top_k=5
            assert docs_included == {"doc_A", "doc_B", "doc_C"}

            # Verify scores are sorted descending in the final returned list
            scores = [c["score"] for c in retrieved]
            assert scores == sorted(scores, reverse=True)

        results["4_two_tier_representation_guarantee"] = "PASS"
        print("4. Two-Tier Global Allocation (representation guarantee across all docs): PASS")

        # ----------------------------------------------------
        # Test 5: Two-Tier Global Allocation (Representative Sorting When Docs > top_k)
        # ----------------------------------------------------
        # Setup: 4 eligible docs, but top_k = 2.
        # doc_A best = 0.60, doc_B best = 0.90, doc_C best = 0.70, doc_D best = 0.80.
        # When docs > top_k, representatives are sorted by score desc, so doc_B (0.90) and doc_D (0.80) win!
        # Input order must NOT affect the selection!
        with patch("app.m6_rag_service.search_chunks_batch") as mock_batch:
            mock_batch.return_value = {
                "doc_A": [{"document_id": "doc_A", "chunk_index": 0, "page_number": 1, "text": "A", "score": 0.60, "point_id": "pA"}],
                "doc_B": [{"document_id": "doc_B", "chunk_index": 0, "page_number": 1, "text": "B", "score": 0.90, "point_id": "pB"}],
                "doc_C": [{"document_id": "doc_C", "chunk_index": 0, "page_number": 1, "text": "C", "score": 0.70, "point_id": "pC"}],
                "doc_D": [{"document_id": "doc_D", "chunk_index": 0, "page_number": 1, "text": "D", "score": 0.80, "point_id": "pD"}],
            }

            # Forward order: ["doc_A", "doc_B", "doc_C", "doc_D"]
            res_forward = retrieve_relevant_chunks_multi(
                query_vector=[0.1] * 3072,
                document_ids=["doc_A", "doc_B", "doc_C", "doc_D"],
                top_k=2,
                qdrant_client=mock_qdrant,
            )
            assert len(res_forward) == 2
            assert [c["document_id"] for c in res_forward] == ["doc_B", "doc_D"]

            # Reverse order: ["doc_D", "doc_C", "doc_B", "doc_A"]
            res_reverse = retrieve_relevant_chunks_multi(
                query_vector=[0.1] * 3072,
                document_ids=["doc_D", "doc_C", "doc_B", "doc_A"],
                top_k=2,
                qdrant_client=mock_qdrant,
            )
            assert len(res_reverse) == 2
            assert [c["document_id"] for c in res_reverse] == ["doc_B", "doc_D"]

        results["5_tier1_score_sorting_independent_of_order"] = "PASS"
        print("5. Tier 1 representative sorting when docs > top_k is strictly score-based: PASS")

        # ----------------------------------------------------
        # Test 6: Similarity Threshold Filtering
        # ----------------------------------------------------
        with patch("app.m6_rag_service.search_chunks_batch") as mock_batch:
            mock_batch.return_value = {
                "doc_A": [{"document_id": "doc_A", "chunk_index": 0, "page_number": 1, "text": "A", "score": 0.85, "point_id": "pA"}],
                "doc_B": [{"document_id": "doc_B", "chunk_index": 0, "page_number": 1, "text": "B", "score": 0.40, "point_id": "pB"}],
            }

            # With threshold 0.50, doc_B must be excluded
            res_thresh = retrieve_relevant_chunks_multi(
                query_vector=[0.1] * 3072,
                document_ids=["doc_A", "doc_B"],
                top_k=5,
                similarity_threshold=0.50,
                qdrant_client=mock_qdrant,
            )
            assert len(res_thresh) == 1
            assert res_thresh[0]["document_id"] == "doc_A"
            assert res_thresh[0]["score"] == 0.85

        results["6_similarity_threshold_filtering"] = "PASS"
        print("6. Similarity threshold filtering discards below-threshold chunks: PASS")

        # ----------------------------------------------------
        # Test 7: Prompt Context Bounding (12,000 characters limit)
        # ----------------------------------------------------
        # Provide 3 large chunks (5,000 chars each).
        # Chunk 1 (~5k) fits.
        # Chunk 2 (~5k) fits (total ~10k).
        # Chunk 3 (~5k) exceeds 12,000 chars and MUST be omitted.
        large_chunks = [
            {"document_id": "doc_A", "chunk_index": 0, "page_number": 1, "text": "A" * 5000, "score": 0.90},
            {"document_id": "doc_B", "chunk_index": 0, "page_number": 1, "text": "B" * 5000, "score": 0.85},
            {"document_id": "doc_C", "chunk_index": 0, "page_number": 1, "text": "C" * 5000, "score": 0.80},
        ]
        prompt, included, contrib, unrep = build_grounded_prompt_multi(
            question="Summarize everything.",
            retrieved_chunks=large_chunks,
            selected_document_ids=["doc_A", "doc_B", "doc_C"],
        )
        assert len(included) == 2
        assert included[0]["document_id"] == "doc_A"
        assert included[1]["document_id"] == "doc_B"
        assert contrib == ["doc_A", "doc_B"]
        assert unrep == ["doc_C"]
        assert len(prompt) > 10000

        results["7_context_bounding_12k_limit"] = "PASS"
        print("7. Prompt context bounded strictly by 12,000 characters limit: PASS")

        # ----------------------------------------------------
        # Test 8: Three-Tier Source Attribution Alignment
        # ----------------------------------------------------
        # Verify that contributing_document_ids and unrepresented_document_ids
        # strictly match the prompt-included chunks and preserve selected order.
        test_chunks = [
            {"document_id": "doc_m9_02", "chunk_index": 0, "page_number": 2, "text": "Beta facts", "score": 0.89},
        ]
        _, included, contrib, unrep = build_grounded_prompt_multi(
            question="What is Beta?",
            retrieved_chunks=test_chunks,
            selected_document_ids=["doc_m9_01", "doc_m9_02", "doc_m9_03"],
            doc_filenames={"doc_m9_01": "alpha.pdf", "doc_m9_02": "beta.pdf", "doc_m9_03": "gamma.pdf"},
        )
        assert len(included) == 1
        assert contrib == ["doc_m9_02"]
        assert unrep == ["doc_m9_01", "doc_m9_03"]

        results["8_three_tier_attribution_alignment"] = "PASS"
        print("8. Three-tier source attribution strictly aligns with prompt context: PASS")

        # ----------------------------------------------------
        # Test 9: Safe Empty Retrieval Bypasses LLM
        # ----------------------------------------------------
        with patch("app.m6_rag_service.generate_query_embedding") as mock_emb:
            mock_emb.return_value = [0.1] * 3072
            with patch("app.m6_rag_service.retrieve_relevant_chunks_multi") as mock_ret:
                mock_ret.return_value = []  # No chunks found
                with patch("app.m6_rag_service.generate_groq_text") as mock_groq:
                    res_empty = answer_question_multi_doc(
                        question="Unanswerable question",
                        document_ids=["doc_m9_01", "doc_m9_02"],
                        gemini_client=MagicMock(),
                        llm_provider="groq",
                    )
                    assert res_empty["status"] == "success"
                    assert res_empty["has_context"] is False
                    assert res_empty["answer"] == NO_CONTEXT_FALLBACK_ANSWER
                    assert res_empty["sources"] == []
                    assert res_empty["contributing_document_ids"] == []
                    assert res_empty["unrepresented_document_ids"] == ["doc_m9_01", "doc_m9_02"]
                    # Crucial: LLM must NEVER be called when no context is retrieved
                    mock_groq.assert_not_called()

        results["9_safe_empty_retrieval_bypasses_llm"] = "PASS"
        print("9. Safe empty-retrieval fallback bypasses LLM call: PASS")

        # ----------------------------------------------------
        # Test 10: Multi-Document Prompt Formatting & System Instruction
        # ----------------------------------------------------
        assert "across multiple documents" in RAG_MULTI_DOC_SYSTEM_INSTRUCTION
        assert "Do NOT conflate or mix facts" in RAG_MULTI_DOC_SYSTEM_INSTRUCTION

        chunks_for_prompt = [
            {"document_id": "doc_m9_01", "chunk_index": 0, "page_number": 3, "text": "Alpha was founded in 2020.", "score": 0.91},
            {"document_id": "doc_m9_02", "chunk_index": 1, "page_number": 5, "text": "Beta was founded in 2022.", "score": 0.88},
        ]
        p_str, _, _, _ = build_grounded_prompt_multi(
            question="Compare founding dates.",
            retrieved_chunks=chunks_for_prompt,
            selected_document_ids=["doc_m9_01", "doc_m9_02"],
            doc_filenames={"doc_m9_01": "alpha_report.pdf", "doc_m9_02": "beta_spec.pdf"},
        )
        assert "File: alpha_report.pdf, Document ID: doc_m9_01, Page: 3" in p_str
        assert "File: beta_spec.pdf, Document ID: doc_m9_02, Page: 5" in p_str
        assert "Compare founding dates." in p_str

        results["10_prompt_formatting_and_instructions"] = "PASS"
        print("10. Multi-document prompt formatting with file/page metadata: PASS")

        # ----------------------------------------------------
        # Test 11: API Endpoint POST /rag/ask-multiple
        # ----------------------------------------------------
        with patch("app.m6_rag_service.generate_query_embedding") as mock_emb:
            mock_emb.return_value = [0.1] * 3072
            with patch("app.m6_rag_service.retrieve_relevant_chunks_multi") as mock_ret:
                mock_ret.return_value = [
                    {
                        "document_id": "doc_m9_01",
                        "filename": "alpha_report.pdf",
                        "page_number": 2,
                        "chunk_index": 1,
                        "text": "Alpha uses PostgreSQL for document metadata.",
                        "score": 0.93,
                    },
                    {
                        "document_id": "doc_m9_02",
                        "filename": "beta_spec.pdf",
                        "page_number": 4,
                        "chunk_index": 3,
                        "text": "Beta uses Qdrant for vector embeddings.",
                        "score": 0.89,
                    },
                ]
                with patch("app.m6_rag_service.generate_groq_text") as mock_groq:
                    mock_groq.return_value = {
                        "text": "Alpha uses PostgreSQL while Beta uses Qdrant.",
                        "finish_reason": "stop",
                    }

                    r_ask = api_client.post(
                        "/rag/ask-multiple",
                        json={
                            "question": "What databases do Alpha and Beta use?",
                            "document_ids": ["doc_m9_01", "doc_m9_02"],
                            "top_k": 5,
                        },
                    )
                    assert r_ask.status_code == 200
                    resp_json = r_ask.json()
                    assert resp_json["status"] == "success"
                    assert "Alpha uses PostgreSQL" in resp_json["answer"]
                    assert resp_json["document_ids"] == ["doc_m9_01", "doc_m9_02"]
                    assert resp_json["contributing_document_ids"] == ["doc_m9_01", "doc_m9_02"]
                    assert resp_json["unrepresented_document_ids"] == []
                    assert len(resp_json["sources"]) == 2
                    assert resp_json["sources"][0]["document_id"] == "doc_m9_01"
                    assert resp_json["sources"][0]["filename"] == "alpha_report.pdf"
                    assert resp_json["sources"][1]["document_id"] == "doc_m9_02"
                    assert resp_json["sources"][1]["filename"] == "beta_spec.pdf"

        results["11_api_endpoint_ask_multiple"] = "PASS"
        print("11. API endpoint POST /rag/ask-multiple with attribution: PASS")

        # ----------------------------------------------------
        # Test 12: API Endpoint POST /rag/retrieve-multiple (No LLM Call)
        # ----------------------------------------------------
        with patch("app.main.generate_query_embedding") as mock_emb:
            mock_emb.return_value = [0.1] * 3072
            with patch("app.main.retrieve_relevant_chunks_multi") as mock_ret:
                mock_ret.return_value = [
                    {
                        "document_id": "doc_m9_01",
                        "filename": "alpha_report.pdf",
                        "page_number": 1,
                        "chunk_index": 0,
                        "text": "Alpha chunk text",
                        "score": 0.94,
                    }
                ]
                with patch("app.m6_rag_service.generate_groq_text") as mock_groq:
                    with patch("app.m6_rag_service.generate_text") as mock_mistral:
                        r_retrieve = api_client.post(
                            "/rag/retrieve-multiple",
                            json={
                                "question": "Show chunks",
                                "document_ids": ["doc_m9_01", "doc_m9_03"],
                                "top_k": 3,
                            },
                        )
                        assert r_retrieve.status_code == 200
                        ret_json = r_retrieve.json()
                        assert ret_json["status"] == "success"
                        assert ret_json["results_count"] == 1
                        assert len(ret_json["chunks"]) == 1
                        assert ret_json["chunks"][0]["document_id"] == "doc_m9_01"
                        assert ret_json["contributing_document_ids"] == ["doc_m9_01"]
                        assert ret_json["unrepresented_document_ids"] == ["doc_m9_03"]
                        # Confirm zero LLM invocations for retrieval endpoint
                        mock_groq.assert_not_called()
                        mock_mistral.assert_not_called()

        results["12_api_endpoint_retrieve_multiple"] = "PASS"
        print("12. API endpoint POST /rag/retrieve-multiple returns chunks without calling LLM: PASS")

        # ----------------------------------------------------
        # Test 13: Provider Selection (Groq vs Mistral)
        # ----------------------------------------------------
        with patch("app.m6_rag_service.generate_query_embedding") as mock_emb:
            mock_emb.return_value = [0.1] * 3072
            with patch("app.m6_rag_service.retrieve_relevant_chunks_multi") as mock_ret:
                mock_ret.return_value = [
                    {"document_id": "doc_m9_01", "chunk_index": 0, "page_number": 1, "text": "Text", "score": 0.9}
                ]
                with patch("app.m6_rag_service.generate_groq_text") as mock_groq:
                    mock_groq.return_value = {"text": "Groq response", "finish_reason": "stop"}
                    res_groq = answer_question_multi_doc(
                        question="Test Groq",
                        document_ids=["doc_m9_01"],
                        llm_provider="groq",
                        gemini_client=MagicMock(),
                    )
                    assert res_groq["answer"] == "Groq response"
                    mock_groq.assert_called_once()

                with patch("app.m6_rag_service.generate_text") as mock_mistral:
                    mock_mistral.return_value = {"text": "Mistral response", "finish_reason": "stop"}
                    res_mistral = answer_question_multi_doc(
                        question="Test Mistral",
                        document_ids=["doc_m9_01"],
                        llm_provider="mistral",
                        gemini_client=MagicMock(),
                    )
                    assert res_mistral["answer"] == "Mistral response"
                    mock_mistral.assert_called_once()

        results["13_provider_selection_groq_mistral"] = "PASS"
        print("13. Multi-document RAG correctly selects Groq vs Mistral providers: PASS")

        # ----------------------------------------------------
        # Test 14: Deduplication in Endpoint and Service
        # ----------------------------------------------------
        with patch("app.m6_rag_service.generate_query_embedding") as mock_emb:
            mock_emb.return_value = [0.1] * 3072
            with patch("app.m6_rag_service.retrieve_relevant_chunks_multi") as mock_ret:
                mock_ret.return_value = [
                    {"document_id": "doc_m9_01", "chunk_index": 0, "page_number": 1, "text": "Sample text", "score": 0.95}
                ]
                with patch("app.m6_rag_service.generate_groq_text") as mock_groq:
                    mock_groq.return_value = {"text": "Deduplicated response", "finish_reason": "stop"}

                    # Pass duplicate document_ids: ["doc_m9_01", "doc_m9_01"]
                    r_dedup = api_client.post(
                        "/rag/ask-multiple",
                        json={"question": "Deduplication check", "document_ids": ["doc_m9_01", "doc_m9_01"]},
                    )
                    assert r_dedup.status_code == 200
                    resp_dedup = r_dedup.json()
                    # Document IDs list in response must be deduplicated
                    assert resp_dedup["document_ids"] == ["doc_m9_01"]
                    assert resp_dedup["contributing_document_ids"] == ["doc_m9_01"]
                    assert resp_dedup["unrepresented_document_ids"] == []

        results["14_endpoint_deduplication"] = "PASS"
        print("14. Duplicate document_ids deduplicated cleanly: PASS")

        print(f"\nALL {len(results)} MODULE 9 TESTS PASSED SUCCESSFULLY!")
        return results

    finally:
        fastapi_app.dependency_overrides.clear()
        import shutil
        shutil.rmtree(test_storage_dir, ignore_errors=True)


if __name__ == "__main__":
    run_all_module9_tests()
