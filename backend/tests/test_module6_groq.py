"""
Module 6.5 Test Suite: Groq LLM Integration & Provider Selection.

Tests:
1. Provider selection: default is Mistral, configurable to Groq via LLM_PROVIDER.
2. Missing GROQ_API_KEY fails safely with descriptive ValueError and HTTP 503.
3. Successful text generation using mocked Groq client.
4. Optional system instruction and parameters passed correctly to Groq.
5. Empty prompt and invalid parameters rejected with clear errors.
6. Authentication error (401/403) is non-retryable and maps safely.
7. Rate-limit (429) and transient errors follow bounded retries.
8. Sanitized error handling: no keys, traces, or internal paths exposed.
9. RAG question answering pipeline using Groq provider:
   - Grounded prompt sent to Groq.
   - Sources correctly attributed.
   - Correct model identifier returned in response.
10. Empty retrieval and no-fit context safeguard with Groq provider (zero LLM calls).
11. Test safety guards actively block real Groq, Mistral, and Gemini network calls.
"""

import math
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import (
    DEFAULT_LLM_PROVIDER,
    GROQ_MODEL,
    MISTRAL_MODEL,
    get_groq_api_key,
    get_llm_provider,
)
from app.m6_groq_service import (
    generate_groq_text,
    get_groq_client,
    validate_parameters,
    validate_prompt,
)
from app.m6_rag_service import (
    NO_CONTEXT_FALLBACK_ANSWER,
    RAG_SYSTEM_INSTRUCTION,
    answer_question_with_rag,
)
from app.main import app as fastapi_app


class MockGroqMessage:
    def __init__(self, content: Any = "Groq test response"):
        self.content = content


class MockGroqChoice:
    def __init__(self, content: Any = "Groq test response", finish_reason: str = "stop", message: Any = None):
        if message is not None or content is not None:
            self.message = message if message is not None else MockGroqMessage(content)
        else:
            self.message = MockGroqMessage(None)
        self.finish_reason = finish_reason


class MockGroqUsage:
    def __init__(self, prompt_tokens: int = 10, completion_tokens: int = 20):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


class MockGroqChatResponse:
    def __init__(self, content: Any = "Groq test response", choices: Any = None, finish_reason: str = "stop"):
        if choices is not None:
            self.choices = choices
        else:
            self.choices = [MockGroqChoice(content, finish_reason=finish_reason)]
        self.usage = MockGroqUsage()


class MockSDKError(Exception):
    def __init__(self, status_code: int, message: str = "API error"):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class MockEmbedding:
    def __init__(self, values: list[float]):
        self.values = values


class MockEmbedContentResponse:
    def __init__(self, embeddings: list[MockEmbedding]):
        self.embeddings = embeddings


def run_all_groq_tests() -> dict[str, str]:
    print("==================================================")
    print("Module 6.5 Unit & Acceptance Tests (Groq Provider)")
    print("==================================================")
    results = {}

    # ----------------------------------------------------
    # Active Safety Guard: Block live external API clients
    # ----------------------------------------------------
    import app.embedding_service as emb_svc_module
    import app.llm_service as llm_svc_module
    import app.m6_groq_service as groq_svc_module

    real_get_genai = emb_svc_module.get_genai_client
    real_get_mistral = llm_svc_module.get_mistral_client
    real_get_groq = groq_svc_module.get_groq_client

    def safety_block(*args, **kwargs):
        raise AssertionError("CRITICAL SAFETY CHECK: Live API calls forbidden during unit tests!")

    emb_svc_module.get_genai_client = safety_block
    llm_svc_module.get_mistral_client = safety_block
    groq_svc_module.get_groq_client = safety_block

    try:
        # ----------------------------------------------------
        # Test 1: Provider selection
        # ----------------------------------------------------
        with patch("app.config.load_environment"):
            # Default provider is mistral when empty or unset
            with patch.dict(os.environ, {"LLM_PROVIDER": ""}):
                assert get_llm_provider() == "mistral"

            # Set to groq
            with patch.dict(os.environ, {"LLM_PROVIDER": "groq"}):
                assert get_llm_provider() == "groq"

            # Set to mistral explicitly
            with patch.dict(os.environ, {"LLM_PROVIDER": "mistral"}):
                assert get_llm_provider() == "mistral"

            # Unsupported provider raises ValueError
            with patch.dict(os.environ, {"LLM_PROVIDER": "unsupported_provider"}):
                try:
                    get_llm_provider()
                    assert False, "Expected ValueError on unsupported LLM_PROVIDER"
                except ValueError as err:
                    assert "Unsupported LLM_PROVIDER" in str(err)

        results["1_provider_selection"] = "PASS"
        print("1. Provider selection defaults to Mistral and supports Groq: PASS")

        # ----------------------------------------------------
        # Test 2: Missing GROQ_API_KEY fails safely
        # ----------------------------------------------------
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with patch("app.config.load_environment"):
                try:
                    get_groq_api_key()
                    assert False, "Expected ValueError on missing GROQ_API_KEY"
                except ValueError as err:
                    assert "GROQ_API_KEY is not configured" in str(err)
                    # Verify no credential leaked in message
                    assert "None" not in str(err)

        results["2_missing_groq_key_fails_safely"] = "PASS"
        print("2. Missing GROQ_API_KEY fails safely with descriptive message: PASS")

        # ----------------------------------------------------
        # Test 3: Successful text generation using mocked Groq client
        # ----------------------------------------------------
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MockGroqChatResponse(
            content="Groq generated answer successfully."
        )

        gen_text = generate_groq_text(
            prompt="Explain demand paging in OS.",
            client=mock_client,
        )
        assert gen_text == "Groq generated answer successfully."
        mock_client.chat.completions.create.assert_called_once()
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == GROQ_MODEL
        assert call_kwargs["messages"][0]["content"] == "Explain demand paging in OS."
        assert call_kwargs["max_tokens"] == 512
        assert call_kwargs["temperature"] == 0.2

        # Test return_details=True
        details = generate_groq_text(
            prompt="Explain demand paging in OS.",
            client=mock_client,
            return_details=True,
        )
        assert isinstance(details, dict)
        assert details["text"] == "Groq generated answer successfully."
        assert details["model"] == GROQ_MODEL
        assert details["finish_reason"] == "stop"
        assert details["usage"]["total_tokens"] == 30

        results["3_mocked_groq_generation_success"] = "PASS"
        print("3. Mocked Groq text generation succeeds with correct parameters: PASS")

        # ----------------------------------------------------
        # Test 4: System instruction passed correctly
        # ----------------------------------------------------
        mock_sys_client = MagicMock()
        mock_sys_client.chat.completions.create.return_value = MockGroqChatResponse("System OK")

        generate_groq_text(
            prompt="Query text",
            system_instruction="Be concise.",
            client=mock_sys_client,
        )
        sys_msgs = mock_sys_client.chat.completions.create.call_args.kwargs["messages"]
        assert len(sys_msgs) == 2
        assert sys_msgs[0] == {"role": "system", "content": "Be concise."}
        assert sys_msgs[1] == {"role": "user", "content": "Query text"}

        results["4_system_instruction_passed"] = "PASS"
        print("4. System instruction passed correctly to Groq chat completions: PASS")

        # ----------------------------------------------------
        # Test 5: Empty prompt and invalid parameters rejected
        # ----------------------------------------------------
        for bad_p in ["", "   ", None]:
            try:
                generate_groq_text(prompt=bad_p, client=mock_client)
                assert False, f"Expected ValueError for prompt: {bad_p}"
            except ValueError as p_err:
                assert "Prompt must be a non-empty string" in str(p_err)

        # Invalid max_tokens
        for bad_mt in [0, -5, 5000, "100"]:
            try:
                validate_parameters(bad_mt, 0.2)
                assert False, f"Expected ValueError for max_tokens: {bad_mt}"
            except ValueError:
                pass

        # Invalid temperature
        for bad_temp in [-0.1, 2.0, float("nan"), float("inf"), "high"]:
            try:
                validate_parameters(512, bad_temp)
                assert False, f"Expected ValueError for temperature: {bad_temp}"
            except ValueError:
                pass

        results["5_input_validation"] = "PASS"
        print("5. Empty prompt and out-of-range parameters rejected: PASS")

        # ----------------------------------------------------
        # Test 6: Authentication/permanent error (401/403) non-retryable
        # ----------------------------------------------------
        mock_auth_client = MagicMock()
        mock_auth_client.chat.completions.create.side_effect = MockSDKError(401, "Invalid API Key")

        try:
            generate_groq_text(prompt="Hello", client=mock_auth_client, max_retries=2)
            assert False, "Expected RuntimeError on 401"
        except RuntimeError as auth_err:
            assert "non-retryable error (401)" in str(auth_err)
            # Verify it failed fast without retrying
            assert mock_auth_client.chat.completions.create.call_count == 1

        results["6_authentication_error_fail_fast"] = "PASS"
        print("6. Authentication error (401) fails fast without retrying: PASS")

        # ----------------------------------------------------
        # Test 7: Rate-limit (429) follows bounded retries
        # ----------------------------------------------------
        mock_rl_client = MagicMock()
        mock_rl_client.chat.completions.create.side_effect = MockSDKError(429, "Rate limit exceeded")

        try:
            with patch("time.sleep"):  # Do not actually sleep in tests
                generate_groq_text(prompt="Hello", client=mock_rl_client, max_retries=2)
            assert False, "Expected RuntimeError on rate limit exhaustion"
        except RuntimeError as rl_err:
            assert "request failed after 2 attempts" in str(rl_err)
            # Initial call + 2 retries = 3 attempts total
            assert mock_rl_client.chat.completions.create.call_count == 3

        results["7_rate_limit_bounded_retries"] = "PASS"
        print("7. Rate-limit (429) transient error follows strictly bounded retries: PASS")

        # ----------------------------------------------------
        # Test 8: Sanitized error responses in FastAPI endpoint
        # ----------------------------------------------------
        test_client = TestClient(fastapi_app)

        # 8A: Missing GROQ_API_KEY returns 503
        with patch("app.m6_rag_service.get_llm_provider", return_value="groq"):
            with patch("app.m6_rag_service.generate_query_embedding", return_value=[0.1] * 4):
                with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=[{"page_number": 1, "text": "Valid context."}]):
                    with patch("app.m6_rag_service.get_groq_api_key", side_effect=ValueError("GROQ_API_KEY is not configured")):
                        resp_503 = test_client.post(
                            "/rag/ask",
                            json={"question": "Test question?"},
                        )
                        assert resp_503.status_code == 503
                        assert "Groq LLM service is not configured" in resp_503.json()["detail"]

        # 8B: External provider error returns sanitized 502
        with patch("app.m6_rag_service.get_llm_provider", return_value="groq"):
            with patch("app.m6_rag_service.generate_query_embedding", return_value=[0.1] * 4):
                with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=[{"page_number": 1, "text": "Valid context."}]):
                    with patch("app.m6_rag_service.get_groq_api_key", return_value="mock_key"):
                        with patch("app.m6_rag_service.generate_groq_text", side_effect=RuntimeError("Groq API request failed after 2 attempts")):
                            resp_502 = test_client.post(
                                "/rag/ask",
                                json={"question": "Test question?"},
                            )
                            assert resp_502.status_code == 502
                            assert resp_502.json()["detail"] == "Failed to process question answering due to an external service error."
                            assert "Traceback" not in resp_502.text
                            assert "mock_key" not in resp_502.text

        results["8_sanitized_error_responses"] = "PASS"
        print("8. FastAPI endpoint maps Groq errors to sanitized HTTP 503/502 without leaks: PASS")

        # ----------------------------------------------------
        # Test 9: RAG question answering pipeline using Groq provider
        # ----------------------------------------------------
        mock_groq_rag = MagicMock()
        mock_groq_rag.chat.completions.create.return_value = MockGroqChatResponse(
            content="Demand paging brings pages into memory on demand."
        )

        test_chunks = [
            {
                "document_id": "doc_groq_1",
                "filename": "os_notes.pdf",
                "page_number": 3,
                "chunk_index": 0,
                "text": "Virtual memory uses demand paging to load referenced pages.",
                "score": 0.94,
            }
        ]

        mock_gemini_query = MagicMock()
        mock_gemini_query.models.embed_content.return_value = MockEmbedContentResponse(
            [MockEmbedding([1.0, 0.0, 0.0, 0.0])]
        )

        with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=test_chunks):
            rag_groq_res = answer_question_with_rag(
                question="How does demand paging work?",
                gemini_client=mock_gemini_query,
                qdrant_client=MagicMock(),
                llm_provider="groq",
                llm_client=mock_groq_rag,
            )

        assert rag_groq_res["status"] == "success"
        assert rag_groq_res["answer"] == "Demand paging brings pages into memory on demand."
        assert rag_groq_res["has_context"] is True
        assert rag_groq_res["model"] == GROQ_MODEL
        assert len(rag_groq_res["sources"]) == 1
        assert rag_groq_res["sources"][0]["document_id"] == "doc_groq_1"
        assert rag_groq_res["sources"][0]["filename"] == "os_notes.pdf"
        assert rag_groq_res["sources"][0]["page_number"] == 3
        assert "Virtual memory" in rag_groq_res["sources"][0]["text"]

        # Verify Groq chat completions call arguments
        mock_groq_rag.chat.completions.create.assert_called_once()
        rag_call_kwargs = mock_groq_rag.chat.completions.create.call_args.kwargs
        assert rag_call_kwargs["model"] == GROQ_MODEL
        assert rag_call_kwargs["messages"][0]["content"] == RAG_SYSTEM_INSTRUCTION
        assert "Context:" in rag_call_kwargs["messages"][1]["content"]
        assert "Virtual memory" in rag_call_kwargs["messages"][1]["content"]

        results["9_rag_groq_generation_and_sources"] = "PASS"
        print("9. RAG question answering with Groq returns grounded answer and sources: PASS")

        # ----------------------------------------------------
        # Test 10: Empty retrieval and no-fit safeguard with Groq provider
        # ----------------------------------------------------
        mock_groq_forbidden = MagicMock()
        mock_groq_forbidden.chat.completions.create.side_effect = AssertionError(
            "Groq should NEVER be called when no context is available!"
        )

        with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=[]):
            no_ctx_res = answer_question_with_rag(
                question="What is string theory?",
                gemini_client=mock_gemini_query,
                qdrant_client=MagicMock(),
                llm_provider="groq",
                llm_client=mock_groq_forbidden,
            )

        assert no_ctx_res["status"] == "success"
        assert no_ctx_res["has_context"] is False
        assert no_ctx_res["sources"] == []
        assert no_ctx_res["answer"] == NO_CONTEXT_FALLBACK_ANSWER
        assert no_ctx_res["model"] == GROQ_MODEL
        mock_groq_forbidden.chat.completions.create.assert_not_called()

        results["10_groq_no_context_safeguard"] = "PASS"
        print("10. Zero retrieval bypasses Groq and returns safe no-context response: PASS")

        # ----------------------------------------------------
        # Test 12: Empty content, null content, missing choices, and missing message
        # ----------------------------------------------------
        from app.m6_groq_service import _extract_groq_content

        # 12A: Empty content string
        resp_empty_str = MockGroqChatResponse(content="")
        text_empty, finish_empty, _ = _extract_groq_content(resp_empty_str)
        assert text_empty == ""
        assert finish_empty == "stop"

        # 12B: Null content (None)
        resp_null = MockGroqChatResponse(content=None)
        text_null, finish_null, _ = _extract_groq_content(resp_null)
        assert text_null == ""
        assert finish_null == "stop"

        # 12C: Missing / empty choices list
        resp_no_choices = MagicMock()
        resp_no_choices.choices = []
        text_no_c, finish_no_c, usage_no_c = _extract_groq_content(resp_no_choices)
        assert text_no_c == ""
        assert finish_no_c is None
        assert usage_no_c is None

        # 12D: Choice message is None
        mock_choice_no_msg = MagicMock()
        mock_choice_no_msg.message = None
        mock_choice_no_msg.finish_reason = "stop"
        resp_no_msg = MagicMock()
        resp_no_msg.choices = [mock_choice_no_msg]
        text_no_m, finish_no_m, _ = _extract_groq_content(resp_no_msg)
        assert text_no_m == ""
        assert finish_no_m == "stop"

        results["12_empty_null_missing_choices_handling"] = "PASS"
        print("12. Empty content, null content, missing choices, and missing message: PASS")

        # ----------------------------------------------------
        # Test 13: Token limit / incomplete response and empty answer handling in RAG
        # ----------------------------------------------------
        # 13A: When LLM hits finish_reason="length" and empty text, RAG returns descriptive token-limit message
        mock_groq_length = MagicMock()
        mock_groq_length.chat.completions.create.return_value = MockGroqChatResponse(
            content="", finish_reason="length"
        )
        with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=test_chunks):
            res_length = answer_question_with_rag(
                question="Give long list of names",
                gemini_client=mock_gemini_query,
                qdrant_client=MagicMock(),
                llm_provider="groq",
                llm_client=mock_groq_length,
            )
            assert res_length["status"] == "success"
            assert "completion token limit during reasoning" in res_length["answer"]
            assert res_length["has_context"] is True
            assert len(res_length["sources"]) == 1

        # 13B: When LLM returns empty text with finish_reason="stop", RAG returns descriptive empty answer message
        mock_groq_empty_ans = MagicMock()
        mock_groq_empty_ans.chat.completions.create.return_value = MockGroqChatResponse(
            content="", finish_reason="stop"
        )
        with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=test_chunks):
            res_empty_ans = answer_question_with_rag(
                question="What is this?",
                gemini_client=mock_gemini_query,
                qdrant_client=MagicMock(),
                llm_provider="groq",
                llm_client=mock_groq_empty_ans,
            )
            assert res_empty_ans["status"] == "success"
            assert "empty response for this query" in res_empty_ans["answer"]
            assert res_empty_ans["has_context"] is True
            assert len(res_empty_ans["sources"]) == 1

        results["13_token_limit_and_empty_answer_rag_fallback"] = "PASS"
        print("13. Token limit and empty answer fallback handling in RAG pipeline: PASS")

        # ----------------------------------------------------
        # Test 14: Direct extraction question handling & source attribution
        # ----------------------------------------------------
        extraction_chunks = [
            {
                "document_id": "doc_ext_1",
                "filename": "paper.pdf",
                "page_number": 9,
                "chunk_index": 30,
                "text": "Line 1: Alice, Bob\nLine 2: Charlie, Dave\nLine 3: Eve, Frank",
                "score": 0.89,
            },
            {
                "document_id": "doc_ext_1",
                "filename": "paper.pdf",
                "page_number": 9,
                "chunk_index": 31,
                "text": "Line 4: Grace, Heidi\nLine 5: Ivan, Judy",
                "score": 0.85,
            },
        ]
        mock_groq_extract = MagicMock()
        mock_groq_extract.chat.completions.create.return_value = MockGroqChatResponse(
            content="1. Alice, Bob\n2. Charlie, Dave\n3. Eve, Frank\n4. Grace, Heidi\n5. Ivan, Judy",
            finish_reason="stop",
        )
        with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=extraction_chunks):
            res_extract = answer_question_with_rag(
                question="page 9 give first 5 lines names",
                gemini_client=mock_gemini_query,
                qdrant_client=MagicMock(),
                llm_provider="groq",
                llm_client=mock_groq_extract,
            )
            assert res_extract["status"] == "success"
            assert "Alice, Bob" in res_extract["answer"]
            assert "Ivan, Judy" in res_extract["answer"]
            assert res_extract["has_context"] is True
            # Verify source attribution
            assert len(res_extract["sources"]) == 2
            assert res_extract["sources"][0]["page_number"] == 9
            assert res_extract["sources"][0]["chunk_index"] == 30
            assert res_extract["sources"][1]["page_number"] == 9
            assert res_extract["sources"][1]["chunk_index"] == 31
            # Verify prompt contains system instruction with extraction guidelines
            extract_call_kwargs = mock_groq_extract.chat.completions.create.call_args.kwargs
            sent_system_msg = extract_call_kwargs["messages"][0]["content"]
            assert sent_system_msg == RAG_SYSTEM_INSTRUCTION
            assert "extraction, listing, lookup, or summarization requests" in sent_system_msg

        results["14_direct_extraction_and_source_attribution"] = "PASS"
        print("14. Direct extraction question handling & source attribution: PASS")

        # ----------------------------------------------------
        # Test 15: Unsupported questions receive safe grounded refusal
        # ----------------------------------------------------
        mock_groq_refusal = MagicMock()
        mock_groq_refusal.chat.completions.create.return_value = MockGroqChatResponse(
            content="I cannot answer this question based on the provided document context.",
            finish_reason="stop",
        )
        with patch("app.m6_rag_service.retrieve_relevant_chunks", return_value=extraction_chunks):
            res_refusal = answer_question_with_rag(
                question="What is the CEO salary in chapter 99?",
                gemini_client=mock_gemini_query,
                qdrant_client=MagicMock(),
                llm_provider="groq",
                llm_client=mock_groq_refusal,
            )
            assert res_refusal["status"] == "success"
            assert "I cannot answer this question based on the provided document context." in res_refusal["answer"]
            assert res_refusal["has_context"] is True
            assert len(res_refusal["sources"]) == 2

        results["15_unsupported_question_safe_refusal"] = "PASS"
        print("15. Unsupported question receives safe grounded refusal: PASS")

        # ----------------------------------------------------
        # Test 11: Active safety guards verification
        # ----------------------------------------------------
        try:
            groq_svc_module.get_groq_client()
            assert False, "Expected safety guard to block live Groq client creation"
        except AssertionError as g_err:
            assert "CRITICAL SAFETY CHECK" in str(g_err)

        results["11_safety_guards_prevent_live_calls"] = "PASS"
        print("11. Active safety guards block unmocked Groq/Mistral/Gemini network calls: PASS")

    finally:
        # Restore real client getters
        emb_svc_module.get_genai_client = real_get_genai
        llm_svc_module.get_mistral_client = real_get_mistral
        groq_svc_module.get_groq_client = real_get_groq

    print(f"\nALL {len(results)} MODULE 6.5 GROQ TESTS PASSED!")
    return results


if __name__ == "__main__":
    run_all_groq_tests()
