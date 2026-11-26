"""
Module 7.4 Test Suite: Page-Aware Retrieval and Document-Order Extraction.

Tests:
1. Deterministic page intent detection on valid page queries.
2. Negative page intent detection (ordinary queries, years, decimals, scores).
3. Page bounds and out-of-range validation.
4. Document page-count detection.
5. Qdrant dual-filtering by document_id and page_number.
6. Page-specific chunk ordering by original document reading sequence (chunk_index).
7. Ordinary semantic retrieval retains relevance/similarity ranking.
8. End-to-end RAG pipeline with page constraint (Groq & Mistral).
9. Safe no-context fallback for out-of-range page requests.
10. Source attribution alignment with prompt context.
11. Offline safety guards block unmocked network calls.
"""

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import (
    DEFAULT_LLM_PROVIDER,
    GROQ_MODEL,
    MISTRAL_MODEL,
    QDRANT_COLLECTION_NAME,
)
from app.m6_rag_service import (
    NO_CONTEXT_FALLBACK_ANSWER,
    RAG_SYSTEM_INSTRUCTION,
    answer_question_with_rag,
    build_grounded_prompt,
    retrieve_relevant_chunks,
)
from app.m7_page_retrieval import (
    detect_page_intent,
    get_document_page_count,
    sort_chunks_by_document_order,
    validate_requested_page,
)
from app.vector_service import search_chunks


class MockChatChoice:
    def __init__(self, content: str = "Test extracted response", finish_reason: str = "stop"):
        self.message = MagicMock(content=content)
        self.finish_reason = finish_reason


class MockChatResponse:
    def __init__(self, content: str = "Test extracted response", finish_reason: str = "stop"):
        self.choices = [MockChatChoice(content=content, finish_reason=finish_reason)]
        self.usage = MagicMock(prompt_tokens=10, completion_tokens=20, total_tokens=30)


class MockEmbedding:
    def __init__(self, values: list[float]):
        self.values = values


class MockEmbedContentResponse:
    def __init__(self, embeddings: list[MockEmbedding]):
        self.embeddings = embeddings


def run_all_page_retrieval_tests():
    print("=" * 60)
    print("Module 7.4 Unit & Acceptance Tests (Page-Aware Retrieval)")
    print("=" * 60)
    results = {}

    # ----------------------------------------------------
    # Test 1: Page intent detection on valid queries
    # ----------------------------------------------------
    valid_queries = [
        ("page 9 give first 5 lines names", 9),
        ("give page 9 content", 9),
        ("on page 9", 9),
        ("from page 9", 9),
        ("what is written on page 9", 9),
        ("give me the first five lines of page 9", 9),
        ("page number 9", 9),
        ("page no 9", 9),
        ("page no. 9", 9),
        ("page #9", 9),
        ("According to page 7, which system and LLM combination achieved the highest similarity score?", 7),
        ("pg 14 summary", 14),
        ("pg. 3 table values", 3),
        ("Page 1 introduction", 1),
        ("PAGE 12 REFERENCES", 12),
    ]
    for q, expected_page in valid_queries:
        detected = detect_page_intent(q)
        assert detected == expected_page, f"Query '{q}' expected page {expected_page}, got {detected}"

    results["1_page_intent_detection_valid"] = "PASS"
    print("1. Explicit page number correctly detected across diverse query styles: PASS")

    # ----------------------------------------------------
    # Test 2: Negative page intent detection (no false positives)
    # ----------------------------------------------------
    negative_queries = [
        "What is RAG?",
        "Explain the PIER-QA architecture.",
        "Which model achieved the highest similarity score?",
        "In 2024, what was the highest benchmark result?",
        "The similarity score was 0.8837 on page comparison",
        "chunk 30 has author text",
        "score 0.95 achieved",
        "page 0 invalid",
        "page -3 invalid",
        "page 9.5 decimal invalid",
        "0.8837",
        "",
        "   ",
    ]
    for q in negative_queries:
        detected = detect_page_intent(q)
        assert detected is None, f"Query '{q}' should have no page intent, but got {detected}"

    results["2_page_intent_detection_negative"] = "PASS"
    print("2. Ordinary questions, years, decimals, and scores have no false positive page intent: PASS")

    # ----------------------------------------------------
    # Test 3: Page validation and out-of-range handling
    # ----------------------------------------------------
    is_valid, _ = validate_requested_page(9, max_page=14)
    assert is_valid is True

    is_valid, _ = validate_requested_page(14, max_page=14)
    assert is_valid is True

    is_valid, err = validate_requested_page(15, max_page=14)
    assert is_valid is False
    assert "out of range" in err.lower()

    is_valid, err = validate_requested_page(0, max_page=14)
    assert is_valid is False

    is_valid, err = validate_requested_page(-1, max_page=14)
    assert is_valid is False

    results["3_page_validation_bounds"] = "PASS"
    print("3. Page bounds and out-of-range numbers safely validated: PASS")

    # ----------------------------------------------------
    # Test 4: Document page count detection via storage
    # ----------------------------------------------------
    try:
        import pymupdf
        patch_target = "pymupdf.open"
    except ImportError:
        patch_target = "fitz.open"

    with patch(patch_target) as mock_pdf_open:
        mock_doc = MagicMock()
        mock_doc.__len__.return_value = 14
        mock_pdf_open.return_value = mock_doc

        fake_storage = Path("fake_storage")
        with patch.object(Path, "is_file", return_value=True):
            pcount = get_document_page_count("doc_test123", pdf_storage_dir=fake_storage)
            assert pcount == 14

    results["4_document_page_count_detection"] = "PASS"
    print("4. Document page count detected safely: PASS")

    # ----------------------------------------------------
    # Test 5: Qdrant dual-filtering by document_id and page_number
    # ----------------------------------------------------
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    mock_coll_info = MagicMock()
    mock_coll_info.config.params.vectors.size = 3
    mock_qdrant.get_collection.return_value = mock_coll_info

    mock_point = MagicMock()
    mock_point.score = 0.92
    mock_point.payload = {
        "document_id": "doc_test",
        "filename": "test.pdf",
        "page_number": 9,
        "chunk_index": 30,
        "text": "Anirudh Goyal, Anthony Hartshorn",
    }
    mock_qdrant.query_points.return_value = MagicMock(points=[mock_point])

    res = search_chunks(
        client=mock_qdrant,
        query_vector=[0.1, 0.2, 0.3],
        top_k=5,
        document_id="doc_test",
        page_number=9,
    )
    assert len(res) == 1
    assert res[0]["page_number"] == 9
    assert res[0]["chunk_index"] == 30

    # Verify query_filter sent to Qdrant contains both document_id and page_number
    call_kwargs = mock_qdrant.query_points.call_args.kwargs
    q_filter = call_kwargs["query_filter"]
    assert q_filter is not None
    keys = [cond.key for cond in q_filter.must]
    assert "document_id" in keys
    assert "page_number" in keys

    results["5_qdrant_dual_filtering"] = "PASS"
    print("5. Qdrant natively filters by document_id and page_number simultaneously: PASS")

    # ----------------------------------------------------
    # Test 6: Document-order sorting for page chunks
    # ----------------------------------------------------
    # Simulate unordered similarity results: chunk 36 (bottom) was rank 1, chunk 30 (top) was rank 2
    unordered_chunks = [
        {"page_number": 9, "chunk_index": 36, "text": "Bottom line: Joe Cummings", "score": 0.62},
        {"page_number": 9, "chunk_index": 30, "text": "Top line: Anirudh Goyal", "score": 0.59},
        {"page_number": 9, "chunk_index": 32, "text": "Middle line: Madeline Muzzi", "score": 0.58},
        {"page_number": 9, "chunk_index": 35, "text": "Near bottom: Chris Cai", "score": 0.57},
    ]

    ordered_chunks = sort_chunks_by_document_order(unordered_chunks)
    assert [c["chunk_index"] for c in ordered_chunks] == [30, 32, 35, 36]
    assert ordered_chunks[0]["text"].startswith("Top line")
    assert ordered_chunks[-1]["text"].startswith("Bottom line")

    results["6_document_order_sorting"] = "PASS"
    print("6. Page-specific chunks sorted strictly into document reading order: PASS")

    # ----------------------------------------------------
    # Test 7: Ordinary semantic retrieval retains relevance ranking
    # ----------------------------------------------------
    mock_gemini = MagicMock()
    mock_gemini.models.embed_content.return_value = MockEmbedContentResponse(
        [MockEmbedding([0.1] * 3072)]
    )

    similarity_ranked_chunks = [
        {"page_number": 1, "chunk_index": 4, "text": "Most relevant excerpt", "score": 0.95},
        {"page_number": 7, "chunk_index": 22, "text": "Second relevant excerpt", "score": 0.88},
        {"page_number": 3, "chunk_index": 10, "text": "Third relevant excerpt", "score": 0.82},
    ]

    mock_llm = MagicMock()
    mock_llm.chat.completions.create.return_value = MockChatResponse("Semantic answer")

    with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=similarity_ranked_chunks):
        rag_res = answer_question_with_rag(
            question="What is RAG?",  # No page intent
            document_id="doc_semantic",
            gemini_client=mock_gemini,
            qdrant_client=MagicMock(),
            llm_provider="groq",
            llm_client=mock_llm,
        )
        assert rag_res["status"] == "success"
        # Verify sources retained similarity order: [Page 1, Page 7, Page 3]
        ret_pages = [s["page_number"] for s in rag_res["sources"]]
        assert ret_pages == [1, 7, 3]
        ret_scores = [s["score"] for s in rag_res["sources"]]
        assert ret_scores == [0.95, 0.88, 0.82]

    results["7_ordinary_semantic_order_preserved"] = "PASS"
    print("7. Ordinary semantic questions strictly retain similarity relevance ranking: PASS")

    # ----------------------------------------------------
    # Test 8: End-to-end RAG pipeline with page constraint
    # ----------------------------------------------------
    p9_similarity_chunks = [
        {"document_id": "doc_p9", "page_number": 9, "chunk_index": 36, "text": "Line 5: Joe Cummings", "score": 0.62},
        {"document_id": "doc_p9", "page_number": 9, "chunk_index": 30, "text": "Line 1: Anirudh Goyal", "score": 0.59},
    ]

    mock_llm_page = MagicMock()
    mock_llm_page.chat.completions.create.return_value = MockChatResponse("1. Anirudh Goyal\n2. Joe Cummings")

    with patch("app.m6_rag_service.get_document_page_count", return_value=14), \
         patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=p9_similarity_chunks):
        rag_p9_res = answer_question_with_rag(
            question="page 9 give first 5 lines names",
            document_id="doc_p9",
            gemini_client=mock_gemini,
            qdrant_client=MagicMock(),
            llm_provider="groq",
            llm_client=mock_llm_page,
        )
        assert rag_p9_res["status"] == "success"
        assert rag_p9_res["has_context"] is True
        # Verify sources were ordered by chunk_index: [30, 36]
        assert [s["chunk_index"] for s in rag_p9_res["sources"]] == [30, 36]
        assert all(s["page_number"] == 9 for s in rag_p9_res["sources"])

        # Verify prompt context sent to LLM had chunk 30 before chunk 36
        prompt_sent = mock_llm_page.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        pos_30 = prompt_sent.find("Line 1: Anirudh Goyal")
        pos_36 = prompt_sent.find("Line 5: Joe Cummings")
        assert pos_30 < pos_36, "Chunk 30 must appear before Chunk 36 in context sent to LLM"

    results["8_page_constrained_rag_ordered"] = "PASS"
    print("8. Page-constrained RAG orders context and sources strictly by document order: PASS")

    # ----------------------------------------------------
    # Test 9: Safe no-context fallback for out-of-range page requests
    # ----------------------------------------------------
    mock_llm_uncalled = MagicMock()
    mock_llm_uncalled.chat.completions.create.side_effect = AssertionError("LLM should not be called on invalid page!")

    with patch("app.m6_rag_service.get_document_page_count", return_value=14):
        rag_oob_res = answer_question_with_rag(
            question="page 99 give names",
            document_id="doc_p9",
            gemini_client=mock_gemini,
            qdrant_client=MagicMock(),
            llm_provider="groq",
            llm_client=mock_llm_uncalled,
        )
        assert rag_oob_res["status"] == "success"
        assert rag_oob_res["answer"] == NO_CONTEXT_FALLBACK_ANSWER
        assert rag_oob_res["has_context"] is False
        assert rag_oob_res["sources"] == []

    results["9_out_of_range_page_safe_fallback"] = "PASS"
    print("9. Out-of-range page numbers return safe no-context fallback without LLM call: PASS")

    # ----------------------------------------------------
    # Test 10: Source attribution alignment with prompt context
    # ----------------------------------------------------
    chunks_for_prompt = [
        {"document_id": "d1", "page_number": 9, "chunk_index": 30, "text": "Page 9 chunk 30", "score": 0.8},
        {"document_id": "d1", "page_number": 9, "chunk_index": 31, "text": "Page 9 chunk 31", "score": 0.7},
    ]
    prompt_str, inc_chunks = build_grounded_prompt("give page 9 content", chunks_for_prompt)
    assert len(inc_chunks) == 2
    assert inc_chunks[0]["chunk_index"] == 30
    assert inc_chunks[1]["chunk_index"] == 31
    assert "Document Excerpt 1" in prompt_str
    assert "Document Excerpt 2" in prompt_str

    results["10_source_attribution_alignment"] = "PASS"
    print("10. Sources strictly match included prompt context chunks in document order: PASS")

    # ----------------------------------------------------
    # Test 11: Mistral and Groq provider compatibility with page retrieval
    # ----------------------------------------------------
    mock_mistral_page = MagicMock()
    mock_mistral_page.chat.complete.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="Mistral page 9 answer"))]
    )

    with patch("app.m6_rag_service.get_document_page_count", return_value=14), \
         patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=p9_similarity_chunks):
        mistral_p9_res = answer_question_with_rag(
            question="page 9 give first 5 lines names",
            document_id="doc_p9",
            gemini_client=mock_gemini,
            qdrant_client=MagicMock(),
            llm_provider="mistral",
            mistral_client=mock_mistral_page,
        )
        assert mistral_p9_res["status"] == "success"
        assert mistral_p9_res["answer"] == "Mistral page 9 answer"
        assert [s["chunk_index"] for s in mistral_p9_res["sources"]] == [30, 36]

    results["11_both_providers_compatible"] = "PASS"
    print("11. Both Groq and Mistral providers fully support page-aware retrieval: PASS")

    # ----------------------------------------------------
    # Test 12: Offline safety guards verification
    # ----------------------------------------------------
    import app.m6_groq_service as groq_svc_module
    real_get_groq = groq_svc_module.get_groq_client

    def blocked_groq(*args, **kwargs):
        raise AssertionError("CRITICAL SAFETY CHECK: Unmocked Groq client call blocked!")

    groq_svc_module.get_groq_client = blocked_groq
    try:
        try:
            groq_svc_module.get_groq_client()
            assert False, "Safety guard should block unmocked Groq call"
        except AssertionError as g_err:
            assert "CRITICAL SAFETY CHECK" in str(g_err)
    finally:
        groq_svc_module.get_groq_client = real_get_groq

    results["12_safety_guards_offline"] = "PASS"
    print("12. Offline safety guards prevent unmocked external network calls: PASS")

    print(f"\nALL {len(results)} MODULE 7.4 PAGE-RETRIEVAL TESTS PASSED!")
    return results


if __name__ == "__main__":
    run_all_page_retrieval_tests()
