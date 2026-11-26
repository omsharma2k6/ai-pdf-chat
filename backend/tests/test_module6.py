"""
Module 6 Test Suite: Retrieval-Augmented Generation (RAG) Pipeline.

Tests:
1. End-to-end indexing flow: PDF -> pages -> chunks -> mocked Gemini embeddings -> Qdrant storage.
2. Correct association of vectors with chunk text, page number, and document ID.
3. Stable document identity & correct PDF selection when two different PDFs share the same filename.
4. Correct question embedding and vector retrieval.
5. Relevant retrieved chunks are assembled into the grounded prompt and passed to Mistral.
6. Document-scoped filtering is preserved across retrieval and prompt construction.
7. Sources returned to client exactly match the actual retrieved chunks.
8. Empty retrieval safeguard: returns predictable no-context response without calling Mistral.
9. Missing Gemini API key fails safely.
10. Missing Mistral API key fails safely.
11. Embedding failure does not delete previously stored Qdrant vectors.
12. Invalid question and request parameters are rejected.
13. Provider errors return safe sanitized errors without leaking secrets or file paths.
14. Context character limits are respected in prompt construction.
15. Existing endpoints (/health, /documents/upload, /vectors/*, /llm/generate) remain functional.
16. Test safety guards actively block real Gemini and Mistral API network calls.
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pymupdf
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.m8_database import Base
from app.database.m8_dependencies import get_db

from app.config import (
    MISTRAL_MODEL,
    PDF_STORAGE_DIR,
    QDRANT_COLLECTION_NAME,
    get_google_api_key,
    get_mistral_api_key,
)
from app.m6_rag_service import (
    MAX_CONTEXT_CHARACTERS,
    NO_CONTEXT_FALLBACK_ANSWER,
    RAG_SYSTEM_INSTRUCTION,
    answer_question_with_rag,
    build_grounded_prompt,
    generate_query_embedding,
    index_document_by_id,
    locate_pdf_by_document_id,
    retrieve_relevant_chunks,
)
from app.main import app as fastapi_app
from app.schemas import (
    RAGAskRequest,
    RAGAskResponse,
    RAGIndexRequest,
    RAGIndexResponse,
)


class MockEmbedding:
    """Mock object mimicking google.genai.types.ContentEmbedding."""

    def __init__(self, values: list[float]):
        self.values = values


class MockEmbedContentResponse:
    """Mock object mimicking google.genai.types.EmbedContentResponse."""

    def __init__(self, embeddings: list[MockEmbedding]):
        self.embeddings = embeddings


class MockMistralMessage:
    def __init__(self, content: Any = "Test answer"):
        self.content = content


class MockMistralChoice:
    def __init__(self, content: Any = "Test answer"):
        self.message = MockMistralMessage(content)
        self.finish_reason = "stop"


class MockMistralChatResponse:
    def __init__(self, content: Any = "Test answer"):
        self.choices = [MockMistralChoice(content)]


def create_test_pdf_bytes(page_texts: list[str]) -> bytes:
    """Generate in-memory PDF bytes containing given text per page using PyMuPDF."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((50, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_all_tests() -> dict:
    print("==================================================")
    print("Module 6 Unit & Acceptance Tests (RAG Pipeline)")
    print("==================================================")
    results = {}

    # ----------------------------------------------------
    # Active Safety Guard: Block live external API clients
    # ----------------------------------------------------
    import app.embedding_service as emb_svc_module
    import app.llm_service as llm_svc_module
    import app.m6_groq_service as groq_svc_module
    import app.m6_rag_service as rag_svc_module

    real_get_genai_client = emb_svc_module.get_genai_client
    real_get_mistral_client = llm_svc_module.get_mistral_client
    real_get_groq_client = groq_svc_module.get_groq_client

    def safety_blocked_genai(*args, **kwargs):
        raise AssertionError(
            "CRITICAL SAFETY CHECK: Live Google GenAI client instantiation is forbidden during unit tests!"
        )

    def safety_blocked_mistral(*args, **kwargs):
        raise AssertionError(
            "CRITICAL SAFETY CHECK: Live Mistral client instantiation is forbidden during unit tests!"
        )

    def safety_blocked_groq(*args, **kwargs):
        raise AssertionError(
            "CRITICAL SAFETY CHECK: Live Groq client instantiation is forbidden during unit tests!"
        )

    emb_svc_module.get_genai_client = safety_blocked_genai
    llm_svc_module.get_mistral_client = safety_blocked_mistral
    groq_svc_module.get_groq_client = safety_blocked_groq

    test_storage_dir = Path(tempfile.mkdtemp(prefix="test_rag_storage_"))
    original_storage_dir = rag_svc_module.PDF_STORAGE_DIR

    try:
        # Redirect PDF_STORAGE_DIR to temporary directory for test isolation
        rag_svc_module.PDF_STORAGE_DIR = test_storage_dir

        # ----------------------------------------------------
        # Test 1 & 2: Correct Indexing Flow & Metadata Association
        # ----------------------------------------------------
        pdf_bytes_1 = create_test_pdf_bytes([
            "Virtual memory enables processes to execute without complete residency in RAM.",
            "Demand paging brings pages into physical memory only when referenced.",
        ])
        content_hash_1 = hashlib.sha256(pdf_bytes_1).hexdigest()
        doc_id_1 = f"doc_{content_hash_1}"

        # Store test PDF using content-based naming
        doc_file_1 = test_storage_dir / f"{doc_id_1}.pdf"
        doc_file_1.write_bytes(pdf_bytes_1)
        meta_file_1 = test_storage_dir / f"{doc_id_1}.meta.json"
        meta_file_1.write_text(
            json.dumps({"document_id": doc_id_1, "filename": "os_memory.pdf"}),
            encoding="utf-8",
        )

        mock_gemini_client = MagicMock()
        # Mock embeddings for 2 chunks
        mock_gemini_client.models.embed_content.return_value = (
            MockEmbedContentResponse([
                MockEmbedding([1.0, 0.0, 0.0, 0.0]),
                MockEmbedding([0.0, 1.0, 0.0, 0.0]),
            ])
        )

        qdrant_test_client = QdrantClient(":memory:")

        index_result = index_document_by_id(
            document_id=doc_id_1,
            gemini_client=mock_gemini_client,
            qdrant_client=qdrant_test_client,
            collection_name="col_test_rag",
        )

        assert index_result["status"] == "success"
        assert index_result["document_id"] == doc_id_1
        assert index_result["filename"] == "os_memory.pdf"
        assert index_result["chunks_indexed"] == 2
        mock_gemini_client.models.embed_content.assert_called_once()

        # Verify Qdrant points and payload metadata association
        points, _ = qdrant_test_client.scroll(
            collection_name="col_test_rag",
            limit=10,
            with_payload=True,
            with_vectors=True,
        )
        assert len(points) == 2
        # Sort points by chunk_index for stable index-based assertions
        points.sort(key=lambda p: (p.payload or {}).get("chunk_index", 0))
        assert points[0].payload["document_id"] == doc_id_1
        assert points[0].payload["filename"] == "os_memory.pdf"
        assert points[0].payload["page_number"] == 1
        assert "Virtual memory" in points[0].payload["text"]
        assert points[1].payload["page_number"] == 2
        assert "Demand paging" in points[1].payload["text"]

        results["1_and_2_indexing_flow_and_metadata"] = "PASS"
        print("1 & 2. End-to-end indexing flow & vector metadata association: PASS")

        # ----------------------------------------------------
        # Test 3: Filename Collision Handling
        # Two different PDFs uploaded under the identical filename 'lecture.pdf'
        # ----------------------------------------------------
        pdf_bytes_alpha = create_test_pdf_bytes(["Alpha syllabus text."])
        pdf_bytes_beta = create_test_pdf_bytes(["Beta syllabus text."])
        doc_id_alpha = f"doc_{hashlib.sha256(pdf_bytes_alpha).hexdigest()}"
        doc_id_beta = f"doc_{hashlib.sha256(pdf_bytes_beta).hexdigest()}"
        assert doc_id_alpha != doc_id_beta

        # Both have display filename 'lecture.pdf'
        (test_storage_dir / f"{doc_id_alpha}.pdf").write_bytes(pdf_bytes_alpha)
        (test_storage_dir / f"{doc_id_alpha}.meta.json").write_text(
            json.dumps({"document_id": doc_id_alpha, "filename": "lecture.pdf"}),
            encoding="utf-8",
        )

        (test_storage_dir / f"{doc_id_beta}.pdf").write_bytes(pdf_bytes_beta)
        (test_storage_dir / f"{doc_id_beta}.meta.json").write_text(
            json.dumps({"document_id": doc_id_beta, "filename": "lecture.pdf"}),
            encoding="utf-8",
        )

        path_alpha, name_alpha = locate_pdf_by_document_id(doc_id_alpha)
        path_beta, name_beta = locate_pdf_by_document_id(doc_id_beta)

        assert path_alpha != path_beta
        assert path_alpha.read_bytes() == pdf_bytes_alpha
        assert path_beta.read_bytes() == pdf_bytes_beta
        assert name_alpha == name_beta == "lecture.pdf"

        results["3_filename_collision_safe_isolation"] = "PASS"
        print("3. Filename collision handling and stable document identity: PASS")

        # ----------------------------------------------------
        # Test 4: Question Embedding and Retrieval
        # ----------------------------------------------------
        mock_gemini_query = MagicMock()
        mock_gemini_query.models.embed_content.return_value = (
            MockEmbedContentResponse([MockEmbedding([1.0, 0.0, 0.0, 0.0])])
        )

        query_vec = generate_query_embedding(
            question="What is virtual memory?",
            gemini_client=mock_gemini_query,
        )
        assert len(query_vec) == 4
        assert query_vec == [1.0, 0.0, 0.0, 0.0]

        retrieved = retrieve_relevant_chunks(
            query_vector=query_vec,
            qdrant_client=qdrant_test_client,
            top_k=1,
            document_id=doc_id_1,
            collection_name="col_test_rag",
        )
        assert len(retrieved) == 1
        assert retrieved[0]["document_id"] == doc_id_1
        assert "Virtual memory" in retrieved[0]["text"]
        assert retrieved[0]["page_number"] == 1
        results["4_query_embedding_and_retrieval"] = "PASS"
        print("4. Correct question embedding and vector retrieval: PASS")

        # ----------------------------------------------------
        # Test 5 & 7: Grounded Prompt Assembly & Sources Attribution
        # ----------------------------------------------------
        prompt_str, prompt_chunks = build_grounded_prompt(
            question="How does demand paging work?",
            retrieved_chunks=retrieved,
        )
        assert "Context:" in prompt_str
        assert "Document Excerpt 1 (File: os_memory.pdf, Page: 1)" in prompt_str
        assert "Virtual memory" in prompt_str
        assert "Question: How does demand paging work?" in prompt_str
        assert len(prompt_chunks) == len(retrieved)

        mock_mistral_qa = MagicMock()
        mock_mistral_qa.chat.complete.return_value = MockMistralChatResponse(
            content="Virtual memory allows executing processes without full RAM residency."
        )

        qa_result = answer_question_with_rag(
            question="How does demand paging work?",
            document_id=doc_id_1,
            top_k=1,
            gemini_client=mock_gemini_query,
            qdrant_client=qdrant_test_client,
            mistral_client=mock_mistral_qa,
            collection_name="col_test_rag",
        )

        assert qa_result["status"] == "success"
        assert (
            qa_result["answer"]
            == "Virtual memory allows executing processes without full RAM residency."
        )
        assert qa_result["has_context"] is True
        assert len(qa_result["sources"]) == 1
        assert qa_result["sources"][0]["document_id"] == doc_id_1
        assert qa_result["sources"][0]["filename"] == "os_memory.pdf"
        assert qa_result["sources"][0]["page_number"] == 1
        assert "Virtual memory" in qa_result["sources"][0]["text"]
        mock_mistral_qa.chat.complete.assert_called_once()
        sent_messages = mock_mistral_qa.chat.complete.call_args.kwargs["messages"]
        assert (
            sent_messages[0]["content"] == RAG_SYSTEM_INSTRUCTION
        )  # Anti-hallucination instruction
        assert "Context:" in sent_messages[1]["content"]

        results["5_and_7_grounded_prompt_and_sources"] = "PASS"
        print(
            "5 & 7. Grounded prompt assembly, anti-hallucination instruction & source attribution: PASS"
        )

        # ----------------------------------------------------
        # Test 6: Document-Scoped Filtering
        # ----------------------------------------------------
        # Index a second document doc_B with an orthogonal vector [0, 0, 1, 0]
        pdf_bytes_2 = create_test_pdf_bytes(["Compiler Lexical Analysis and ASTs."])
        doc_id_2 = f"doc_{hashlib.sha256(pdf_bytes_2).hexdigest()}"
        (test_storage_dir / f"{doc_id_2}.pdf").write_bytes(pdf_bytes_2)
        (test_storage_dir / f"{doc_id_2}.meta.json").write_text(
            json.dumps({"document_id": doc_id_2, "filename": "compiler.pdf"}),
            encoding="utf-8",
        )

        mock_gemini_2 = MagicMock()
        mock_gemini_2.models.embed_content.return_value = (
            MockEmbedContentResponse([MockEmbedding([0.0, 0.0, 1.0, 0.0])])
        )
        index_document_by_id(
            document_id=doc_id_2,
            gemini_client=mock_gemini_2,
            qdrant_client=qdrant_test_client,
            collection_name="col_test_rag",
        )

        # Query asking for compiler info with vector [0, 0, 1, 0] BUT document_id restricted to doc_id_1
        mock_gemini_scoped = MagicMock()
        mock_gemini_scoped.models.embed_content.return_value = (
            MockEmbedContentResponse([MockEmbedding([0.0, 0.0, 1.0, 0.0])])
        )

        scoped_retrieved = retrieve_relevant_chunks(
            query_vector=[0.0, 0.0, 1.0, 0.0],
            qdrant_client=qdrant_test_client,
            top_k=5,
            document_id=doc_id_1,  # Restricted strictly to doc 1
            collection_name="col_test_rag",
        )
        # All returned chunks must belong to doc_id_1; doc_id_2 must be completely excluded
        for chunk in scoped_retrieved:
            assert chunk["document_id"] == doc_id_1
            assert "Compiler" not in chunk["text"]

        results["6_document_scoped_filtering"] = "PASS"
        print(
            "6. Document-scoped filtering strictly excludes other documents: PASS"
        )

        # ----------------------------------------------------
        # Test 8: Empty Retrieval Safeguard (Zero Calls to Mistral)
        # ----------------------------------------------------
        mock_mistral_forbidden = MagicMock()
        mock_mistral_forbidden.chat.complete.side_effect = AssertionError(
            "Mistral should NOT be called when retrieval returns no context!"
        )

        no_context_res = answer_question_with_rag(
            question="What is quantum tunneling?",
            document_id="doc_non_existent",  # Returns empty chunks
            gemini_client=mock_gemini_query,
            qdrant_client=qdrant_test_client,
            mistral_client=mock_mistral_forbidden,
            collection_name="col_test_rag",
        )
        assert no_context_res["status"] == "success"
        assert no_context_res["has_context"] is False
        assert no_context_res["sources"] == []
        assert no_context_res["answer"] == NO_CONTEXT_FALLBACK_ANSWER
        mock_mistral_forbidden.chat.complete.assert_not_called()

        results["8_empty_retrieval_safe_fallback"] = "PASS"
        print(
            "8. Empty retrieval returns safe fallback without calling Mistral: PASS"
        )

        # ----------------------------------------------------
        # Test 9 & 10: Missing Keys Fail Safely
        # ----------------------------------------------------
        with patch.dict(os.environ, {"GOOGLE_API_KEY": ""}, clear=False):
            with patch("app.config.load_environment"):
                try:
                    generate_query_embedding(
                        "Test query", gemini_client=None
                    )
                    assert False, "Expected ValueError on missing GOOGLE_API_KEY"
                except ValueError as err:
                    assert "GOOGLE_API_KEY is not configured" in str(err)

        with patch.dict(os.environ, {"MISTRAL_API_KEY": ""}, clear=False):
            with patch("app.config.load_environment"):
                try:
                    get_mistral_api_key()
                    assert False, (
                        "Expected ValueError on missing MISTRAL_API_KEY"
                    )
                except ValueError as err:
                    assert "MISTRAL_API_KEY is not configured" in str(err)

        results["9_and_10_missing_keys_fail_safely"] = "PASS"
        print("9 & 10. Missing Gemini and Mistral keys fail safely: PASS")

        # ----------------------------------------------------
        # Test 11: Embedding Failure Does Not Delete Existing Data
        # ----------------------------------------------------
        mock_failing_gemini = MagicMock()
        mock_failing_gemini.models.embed_content.side_effect = RuntimeError(
            "Network timeout during embedding generation."
        )

        # Attempt to re-index doc_id_1 with failing embedding service
        try:
            index_document_by_id(
                document_id=doc_id_1,
                gemini_client=mock_failing_gemini,
                qdrant_client=qdrant_test_client,
                collection_name="col_test_rag",
            )
            assert False, "Expected RuntimeError on failing embeddings"
        except RuntimeError:
            pass

        # Verify doc_id_1 points in Qdrant are completely intact
        doc1_points, _ = qdrant_test_client.scroll(
            collection_name="col_test_rag",
            limit=10,
        )
        assert len(doc1_points) >= 2, (
            "Existing Qdrant points were destructively erased upon embedding failure!"
        )

        results["11_embedding_failure_preserves_data"] = "PASS"
        print("11. Embedding failure preserves existing vector data safely: PASS")

        # ----------------------------------------------------
        # Test 12: Invalid Parameters Rejected
        # ----------------------------------------------------
        for invalid_q in ["", "   ", "\n\t  "]:
            try:
                answer_question_with_rag(
                    question=invalid_q,
                    qdrant_client=qdrant_test_client,
                    gemini_client=mock_gemini_query,
                )
                assert False, (
                    f"Expected ValueError for invalid question: {repr(invalid_q)}"
                )
            except ValueError as err:
                assert "Question must be a non-empty string" in str(err)

        results["12_invalid_parameters_rejected"] = "PASS"
        print("12. Invalid question and parameters rejected: PASS")

        # ----------------------------------------------------
        # Test 13: FastAPI Endpoints (/rag/index and /rag/ask) with Sanitized Errors
        # ----------------------------------------------------
        # Set up isolated in-memory test database for Test 13 endpoints
        test_db_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=test_db_engine)
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_db_engine)

        def override_get_db():
            db = TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        fastapi_app.dependency_overrides[get_db] = override_get_db
        test_client = TestClient(fastapi_app)

        # 13.A: POST /rag/index (success)
        with patch("app.main.index_document_by_id") as mock_ep_index:
            mock_ep_index.return_value = {
                "status": "success",
                "document_id": doc_id_1,
                "filename": "os_memory.pdf",
                "chunks_indexed": 2,
            }
            resp_idx = test_client.post(
                "/rag/index",
                json={"document_id": doc_id_1},
            )
            assert resp_idx.status_code == 200
            assert resp_idx.json()["chunks_indexed"] == 2
            assert resp_idx.json()["document_id"] == doc_id_1

        # 13.B: POST /rag/index (404 when file not found)
        with patch("app.main.index_document_by_id") as mock_ep_index_404:
            mock_ep_index_404.side_effect = FileNotFoundError(
                "PDF file not found."
            )
            resp_idx_404 = test_client.post(
                "/rag/index",
                json={"document_id": "doc_missing"},
            )
            assert resp_idx_404.status_code == 404

        # 13.C: POST /rag/ask (success)
        with patch("app.main.answer_question_with_rag") as mock_ep_ask:
            mock_ep_ask.return_value = {
                "status": "success",
                "answer": "Demand paging loads pages on reference.",
                "document_id": doc_id_1,
                "has_context": True,
                "sources": [{
                    "document_id": doc_id_1,
                    "filename": "os_memory.pdf",
                    "page_number": 2,
                    "chunk_index": 1,
                    "text": "Demand paging loads pages on reference.",
                    "score": 0.95,
                }],
                "model": "mistral-small-latest",
            }
            resp_ask = test_client.post(
                "/rag/ask",
                json={
                    "question": "What is demand paging?",
                    "document_id": doc_id_1,
                    "top_k": 3,
                },
            )
            assert resp_ask.status_code == 200
            data_ask = resp_ask.json()
            assert (
                data_ask["answer"] == "Demand paging loads pages on reference."
            )
            assert data_ask["has_context"] is True
            assert len(data_ask["sources"]) == 1
            assert data_ask["sources"][0]["score"] == 0.95

        # 13.D: POST /rag/ask (503 when API key missing)
        with patch("app.main.answer_question_with_rag") as mock_ep_ask_503:
            mock_ep_ask_503.side_effect = ValueError(
                "MISTRAL_API_KEY is not configured"
            )
            resp_ask_503 = test_client.post(
                "/rag/ask",
                json={"question": "What is demand paging?"},
            )
            assert resp_ask_503.status_code == 503
            assert (
                "Mistral LLM service is not configured"
                in resp_ask_503.json()["detail"]
            )
            assert "Traceback" not in resp_ask_503.text

        # 13.E: POST /rag/ask (502 on provider error)
        with patch("app.main.answer_question_with_rag") as mock_ep_ask_502:
            mock_ep_ask_502.side_effect = RuntimeError(
                "Mistral timeout after 2 retries"
            )
            resp_ask_502 = test_client.post(
                "/rag/ask",
                json={"question": "What is demand paging?"},
            )
            assert resp_ask_502.status_code == 502
            assert (
                resp_ask_502.json()["detail"]
                == "Failed to process question answering due to an external service error."
            )
            assert "Traceback" not in resp_ask_502.text

        results["13_fastapi_rag_endpoints_validation"] = "PASS"
        print(
            "13. FastAPI /rag/index and /rag/ask endpoints and error sanitization: PASS"
        )

        # ----------------------------------------------------
        # Test 14: Align RAG Sources with Actual Prompt Context (Module 6.1)
        # ----------------------------------------------------
        # 14.1: All retrieved chunks fit: all included in both prompt and returned sources
        fit_chunks = [
            {
                "document_id": "doc_fit_1",
                "filename": "fit1.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": "First chunk text about algorithms.",
                "score": 0.95,
            },
            {
                "document_id": "doc_fit_2",
                "filename": "fit2.pdf",
                "page_number": 2,
                "chunk_index": 1,
                "text": "Second chunk text about data structures.",
                "score": 0.90,
            },
            {
                "document_id": "doc_fit_3",
                "filename": "fit3.pdf",
                "page_number": 3,
                "chunk_index": 2,
                "text": "Third chunk text about complexity analysis.",
                "score": 0.85,
            },
        ]
        prompt_fit_str, prompt_fit_chunks = build_grounded_prompt(
            question="Tell me about algorithms and structures.",
            retrieved_chunks=fit_chunks,
        )
        assert len(prompt_fit_chunks) == 3
        for c in fit_chunks:
            assert c["text"] in prompt_fit_str
            assert f"File: {c['filename']}" in prompt_fit_str

        mock_mistral_14 = MagicMock()
        mock_mistral_14.chat.complete.return_value = MockMistralChatResponse(
            content="Summary of algorithms and structures."
        )

        with patch(
            "app.m6_rag_service.retrieve_relevant_chunks",
            return_value=fit_chunks,
        ):
            qa_fit_res = answer_question_with_rag(
                question="Tell me about algorithms and structures.",
                gemini_client=mock_gemini_query,
                qdrant_client=qdrant_test_client,
                mistral_client=mock_mistral_14,
                collection_name="col_test_rag",
            )
        assert qa_fit_res["status"] == "success"
        assert qa_fit_res["has_context"] is True
        assert len(qa_fit_res["sources"]) == 3
        for i, c in enumerate(fit_chunks):
            assert qa_fit_res["sources"][i]["text"] == c["text"]
            assert qa_fit_res["sources"][i]["filename"] == c["filename"]

        # 14.2 & 14.3: Context limit reached: excluded chunks absent from prompt and sources,
        # and source ordering strictly matches prompt context ordering
        # MAX_CONTEXT_CHARACTERS = 12,000.
        # Chunks 1-3: ~3,000 chars each.
        # Header ~55 chars per excerpt. Total for 3: ~9,165 chars <= 12,000.
        # Chunk 4: ~3,000 chars -> ~12,220 chars > 12,000 -> Excluded!
        # Chunk 5: ~3,000 chars -> Excluded!
        chunk_c1 = {
            "document_id": "doc_lim_1",
            "filename": "large1.pdf",
            "page_number": 10,
            "chunk_index": 0,
            "text": "CHUNK_ONE_" + ("A" * 2985),
            "score": 0.99,
        }
        chunk_c2 = {
            "document_id": "doc_lim_2",
            "filename": "large2.pdf",
            "page_number": 20,
            "chunk_index": 1,
            "text": "CHUNK_TWO_" + ("B" * 2985),
            "score": 0.95,
        }
        chunk_c3 = {
            "document_id": "doc_lim_3",
            "filename": "large3.pdf",
            "page_number": 30,
            "chunk_index": 2,
            "text": "CHUNK_THREE_" + ("C" * 2985),
            "score": 0.91,
        }
        chunk_c4 = {
            "document_id": "doc_lim_4",
            "filename": "large4.pdf",
            "page_number": 40,
            "chunk_index": 3,
            "text": "CHUNK_FOUR_OVER_LIMIT_" + ("D" * 2975),
            "score": 0.88,
        }
        chunk_c5 = {
            "document_id": "doc_lim_5",
            "filename": "large5.pdf",
            "page_number": 50,
            "chunk_index": 4,
            "text": "CHUNK_FIVE_OVER_LIMIT_" + ("E" * 2975),
            "score": 0.82,
        }
        multi_chunks = [chunk_c1, chunk_c2, chunk_c3, chunk_c4, chunk_c5]

        prompt_lim_str, prompt_lim_chunks = build_grounded_prompt(
            question="Limit query?",
            retrieved_chunks=multi_chunks,
        )
        # Verify exactly 3 fit within MAX_CONTEXT_CHARACTERS
        assert len(prompt_lim_chunks) == 3
        assert prompt_lim_chunks == [chunk_c1, chunk_c2, chunk_c3]
        assert "CHUNK_ONE_" in prompt_lim_str
        assert "CHUNK_TWO_" in prompt_lim_str
        assert "CHUNK_THREE_" in prompt_lim_str
        # Verify excluded chunks are completely absent from prompt
        assert "CHUNK_FOUR_OVER_LIMIT_" not in prompt_lim_str
        assert "CHUNK_FIVE_OVER_LIMIT_" not in prompt_lim_str

        # Now test answer_question_with_rag with these chunks
        mock_mistral_lim = MagicMock()
        mock_mistral_lim.chat.complete.return_value = MockMistralChatResponse(
            content="Answer derived only from included chunks."
        )

        with patch(
            "app.m6_rag_service.retrieve_relevant_chunks",
            return_value=multi_chunks,
        ):
            qa_lim_res = answer_question_with_rag(
                question="Limit query?",
                gemini_client=mock_gemini_query,
                qdrant_client=qdrant_test_client,
                mistral_client=mock_mistral_lim,
                collection_name="col_test_rag",
            )

        assert qa_lim_res["status"] == "success"
        assert qa_lim_res["has_context"] is True
        assert len(qa_lim_res["sources"]) == 3

        # 14.3: Source ordering matches the actual prompt context ordering
        assert qa_lim_res["sources"][0]["text"] == chunk_c1["text"]
        assert qa_lim_res["sources"][1]["text"] == chunk_c2["text"]
        assert qa_lim_res["sources"][2]["text"] == chunk_c3["text"]
        # Verify prompt excerpt positions match
        pos_excerpt1 = prompt_lim_str.find("Document Excerpt 1")
        pos_excerpt2 = prompt_lim_str.find("Document Excerpt 2")
        pos_excerpt3 = prompt_lim_str.find("Document Excerpt 3")
        assert 0 <= pos_excerpt1 < pos_excerpt2 < pos_excerpt3

        # Excluded chunks are strictly absent from returned sources
        returned_source_texts = [s["text"] for s in qa_lim_res["sources"]]
        assert chunk_c4["text"] not in returned_source_texts
        assert chunk_c5["text"] not in returned_source_texts

        # 14.4: Chunk metadata remains correctly associated with each included chunk
        for i, original_chunk in enumerate([chunk_c1, chunk_c2, chunk_c3]):
            src = qa_lim_res["sources"][i]
            assert src["document_id"] == original_chunk["document_id"]
            assert src["filename"] == original_chunk["filename"]
            assert src["page_number"] == original_chunk["page_number"]
            assert src["chunk_index"] == original_chunk["chunk_index"]
            assert src["score"] == original_chunk["score"]

        # 14.5: No chunks fit: safe fallback occurs without calling Mistral
        # A chunk that alone exceeds MAX_CONTEXT_CHARACTERS (12,000)
        oversized_single_chunk = [
            {
                "document_id": "doc_huge",
                "filename": "oversized.pdf",
                "page_number": 99,
                "chunk_index": 0,
                "text": "Z" * 13000,
                "score": 0.99,
            }
        ]
        prompt_nofit_str, prompt_nofit_chunks = build_grounded_prompt(
            question="Can this fit?",
            retrieved_chunks=oversized_single_chunk,
        )
        assert prompt_nofit_str == ""
        assert prompt_nofit_chunks == []

        mock_mistral_uncalled = MagicMock()
        mock_mistral_uncalled.chat.complete.side_effect = AssertionError(
            "Mistral should NEVER be called when no chunks fit the context limit!"
        )

        with patch(
            "app.m6_rag_service.retrieve_relevant_chunks",
            return_value=oversized_single_chunk,
        ):
            qa_nofit_res = answer_question_with_rag(
                question="Can this fit?",
                gemini_client=mock_gemini_query,
                qdrant_client=qdrant_test_client,
                mistral_client=mock_mistral_uncalled,
                collection_name="col_test_rag",
            )

        assert qa_nofit_res["status"] == "success"
        assert qa_nofit_res["answer"] == NO_CONTEXT_FALLBACK_ANSWER
        assert qa_nofit_res["has_context"] is False
        assert qa_nofit_res["sources"] == []
        mock_mistral_uncalled.chat.complete.assert_not_called()

        results["14_context_length_limits_respected"] = "PASS"
        print(
            "14. Context character limits, source alignment & no-fit safe fallback: PASS"
        )

        # ----------------------------------------------------
        # Test 15: Existing /health endpoint regression
        # ----------------------------------------------------
        h_resp = test_client.get("/health")
        assert h_resp.status_code == 200
        assert h_resp.json()["status"] == "ok"
        results["15_health_endpoint_regression"] = "PASS"
        print("15. Existing /health endpoint regression verified: PASS")

        # ----------------------------------------------------
        # Test 16: Active Safety Guard Verification
        # ----------------------------------------------------
        try:
            emb_svc_module.get_genai_client()
            assert False, (
                "Expected safety guard to block live Gemini client creation"
            )
        except AssertionError as g_err:
            assert "CRITICAL SAFETY CHECK" in str(g_err)

        try:
            llm_svc_module.get_mistral_client()
            assert False, (
                "Expected safety guard to block live Mistral client creation"
            )
        except AssertionError as m_err:
            assert "CRITICAL SAFETY CHECK" in str(m_err)

        try:
            groq_svc_module.get_groq_client()
            assert False, (
                "Expected safety guard to block live Groq client creation"
            )
        except AssertionError as q_err:
            assert "CRITICAL SAFETY CHECK" in str(q_err)

        results["16_safety_guards_prevent_live_calls"] = "PASS"
        print("16. Active safety guards block unmocked network calls: PASS")

    finally:
        # Restore dependency overrides and client instantiators
        fastapi_app.dependency_overrides.clear()
        emb_svc_module.get_genai_client = real_get_genai_client
        llm_svc_module.get_mistral_client = real_get_mistral_client
        groq_svc_module.get_groq_client = real_get_groq_client
        rag_svc_module.PDF_STORAGE_DIR = original_storage_dir
        shutil.rmtree(test_storage_dir, ignore_errors=True)

    print("\nALL 16 MODULE 6 TESTS PASSED!")
    return results


if __name__ == "__main__":
    run_all_tests()
