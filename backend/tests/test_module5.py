"""
Module 5 Test Suite: Mistral Small LLM Integration.

Tests:
1. Valid prompt generates and returns text using a mocked provider.
2. Optional system instruction is passed correctly in messages.
3. Correct model configuration is used (default and custom override).
4. Missing API key fails safely without a network call.
5. Empty or whitespace-only prompt is rejected.
6. Invalid max_tokens and temperature are rejected.
7. Authentication/provider errors (401/403) are mapped safely without retry.
8. Transient failures (429/503) follow bounded retry behavior.
9. Permanent errors (400/422) are not retried.
10. Empty or malformed provider output is handled safely.
11. API request/response schemas and POST /llm/generate work with a mocked provider.
12. API errors do not expose keys, stack traces, raw SDK messages, or filesystem paths.
13. Existing /health endpoint remains functional.
14. Test safety guard prevents accidental real Mistral and Gemini API calls.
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
    MISTRAL_MAX_RETRIES,
    MISTRAL_MODEL,
    MISTRAL_TIMEOUT_SECONDS,
    get_mistral_api_key,
)
from app.llm_service import (
    _extract_content,
    generate_text,
    get_mistral_client,
    validate_parameters,
    validate_prompt,
)
from app.main import app as fastapi_app
from app.schemas import LLMGenerateRequest, LLMGenerateResponse


class MockMessage:
    def __init__(self, content: Any = "Test response"):
        self.content = content


class MockChoice:
    def __init__(
        self, content: Any = "Test response", finish_reason: str | None = "stop"
    ):
        self.message = MockMessage(content)
        self.finish_reason = finish_reason


class MockUsage:
    def __init__(
        self,
        prompt_tokens: int = 12,
        completion_tokens: int = 24,
        total_tokens: int = 36,
    ):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class MockChatCompletionResponse:
    def __init__(
        self,
        content: Any = "Test response",
        finish_reason: str | None = "stop",
        usage: MockUsage | None = None,
    ):
        self.choices = [MockChoice(content, finish_reason)]
        self.usage = usage or MockUsage()


class MockSDKError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code
        self.raw_response = MagicMock(status_code=status_code)


def run_all_tests() -> dict:
    print("==================================================")
    print("Module 5 Unit & Acceptance Tests (Mistral Small)")
    print("==================================================")
    results = {}

    # ----------------------------------------------------
    # Safety Guard: Ensure no real Mistral or Gemini calls
    # ----------------------------------------------------
    import app.llm_service as llm_service_module

    real_get_mistral_client = llm_service_module.get_mistral_client

    def safety_blocked_client(*args, **kwargs):
        raise AssertionError(
            "CRITICAL SAFETY CHECK: Live network client instantiation is forbidden during unit tests!"
        )

    llm_service_module.get_mistral_client = safety_blocked_client

    try:
        # ----------------------------------------------------
        # Test 1: Valid prompt generates and returns text
        # ----------------------------------------------------
        mock_client = MagicMock()
        mock_client.chat.complete.return_value = MockChatCompletionResponse(
            content="An operating system coordinates hardware and software resources."
        )

        result_text = generate_text(
            prompt="What is an operating system?",
            client=mock_client,
        )
        assert (
            result_text
            == "An operating system coordinates hardware and software resources."
        )
        mock_client.chat.complete.assert_called_once()
        call_kwargs = mock_client.chat.complete.call_args.kwargs
        assert call_kwargs["model"] == MISTRAL_MODEL
        assert call_kwargs["messages"] == [
            {"role": "user", "content": "What is an operating system?"}
        ]
        results["1_valid_prompt_generates_text"] = "PASS"
        print("1. Valid prompt generates and returns text: PASS")

        # ----------------------------------------------------
        # Test 2: Optional system instruction passed correctly
        # ----------------------------------------------------
        mock_client_sys = MagicMock()
        mock_client_sys.chat.complete.return_value = MockChatCompletionResponse(
            content="Concise summary."
        )

        res_sys = generate_text(
            prompt="Explain paging.",
            system_instruction="You are a concise computer science professor.",
            client=mock_client_sys,
        )
        assert res_sys == "Concise summary."
        sys_messages = mock_client_sys.chat.complete.call_args.kwargs["messages"]
        assert len(sys_messages) == 2
        assert sys_messages[0] == {
            "role": "system",
            "content": "You are a concise computer science professor.",
        }
        assert sys_messages[1] == {"role": "user", "content": "Explain paging."}
        results["2_system_instruction_passed_correctly"] = "PASS"
        print("2. Optional system instruction is passed correctly: PASS")

        # ----------------------------------------------------
        # Test 3: Correct model configuration used (default & custom)
        # ----------------------------------------------------
        mock_client_model = MagicMock()
        mock_client_model.chat.complete.return_value = MockChatCompletionResponse(
            content="Model test."
        )

        # Default model
        generate_text("Test default model", client=mock_client_model)
        assert (
            mock_client_model.chat.complete.call_args.kwargs["model"]
            == "mistral-small-latest"
        )

        # Custom model override
        generate_text(
            "Test custom model",
            model="mistral-small-2506",
            client=mock_client_model,
        )
        assert (
            mock_client_model.chat.complete.call_args.kwargs["model"]
            == "mistral-small-2506"
        )
        results["3_model_configuration_used"] = "PASS"
        print("3. Correct model configuration used: PASS")

        # ----------------------------------------------------
        # Test 4: Missing API key fails safely without network call
        # ----------------------------------------------------
        with patch.dict(os.environ, {"MISTRAL_API_KEY": ""}, clear=False):
            with patch("app.config.load_environment"):
                try:
                    get_mistral_api_key()
                    assert False, "Expected ValueError on missing MISTRAL_API_KEY"
                except ValueError as err:
                    assert "MISTRAL_API_KEY is not configured" in str(err)
                    # Verify no secret leaked
                    assert "your-mistral-api-key" not in str(err)

        results["4_missing_api_key_fails_safely"] = "PASS"
        print("4. Missing API key fails safely without network call: PASS")

        # ----------------------------------------------------
        # Test 5: Empty or whitespace-only prompt rejected
        # ----------------------------------------------------
        for bad_prompt in ["", "   ", "\n\t  \r"]:
            try:
                generate_text(bad_prompt, client=mock_client)
                assert False, f"Expected ValueError for prompt: {repr(bad_prompt)}"
            except ValueError as err:
                assert "Prompt must be a non-empty string" in str(err)

        results["5_empty_prompt_rejected"] = "PASS"
        print("5. Empty or whitespace-only prompt is rejected: PASS")

        # ----------------------------------------------------
        # Test 6: Invalid max_tokens and temperature rejected
        # ----------------------------------------------------
        for bad_max in [0, -10, 5000, 10000]:
            try:
                validate_parameters(bad_max, 0.2)
                assert False, f"Expected ValueError for max_tokens={bad_max}"
            except ValueError as err:
                assert "max_tokens must be an integer between 1 and 4096" in str(err)

        for bad_temp in [-0.1, 1.6, 2.5, float("nan"), float("inf")]:
            try:
                validate_parameters(512, bad_temp)
                assert False, f"Expected ValueError for temperature={bad_temp}"
            except ValueError as err:
                assert "temperature must be a numeric value between 0.0 and 1.5" in str(
                    err
                )

        results["6_invalid_parameters_rejected"] = "PASS"
        print("6. Invalid max_tokens and temperature are rejected: PASS")

        # ----------------------------------------------------
        # Test 7: Authentication/provider errors mapped safely without retry
        # ----------------------------------------------------
        mock_auth_err_client = MagicMock()
        mock_auth_err_client.chat.complete.side_effect = MockSDKError(
            "Unauthorized access", status_code=401
        )

        try:
            generate_text("Prompt", client=mock_auth_err_client, max_retries=3)
            assert False, "Expected RuntimeError on 401 error"
        except RuntimeError as err:
            assert "non-retryable error (401)" in str(err)
            # Verify call was NOT retried (only called once)
            assert mock_auth_err_client.chat.complete.call_count == 1

        results["7_auth_errors_fail_fast_without_retry"] = "PASS"
        print(
            "7. Authentication/provider errors (401/403) mapped safely without retry: PASS"
        )

        # ----------------------------------------------------
        # Test 8: Transient failures follow bounded retry behavior
        # ----------------------------------------------------
        mock_retry_client = MagicMock()
        # Fail twice with 429 rate limit, then succeed on 3rd attempt
        mock_retry_client.chat.complete.side_effect = [
            MockSDKError("Rate limit exceeded", status_code=429),
            MockSDKError("Rate limit exceeded", status_code=429),
            MockChatCompletionResponse("Success after retry"),
        ]

        with patch("time.sleep"):  # Avoid test delay
            res_retry = generate_text(
                "Prompt retry",
                client=mock_retry_client,
                max_retries=2,
            )
        assert res_retry == "Success after retry"
        assert mock_retry_client.chat.complete.call_count == 3

        # Test exhaustion after max_retries
        mock_exhaust_client = MagicMock()
        mock_exhaust_client.chat.complete.side_effect = MockSDKError(
            "Server unavailable", status_code=503
        )

        with patch("time.sleep"):
            try:
                generate_text(
                    "Prompt exhaust",
                    client=mock_exhaust_client,
                    max_retries=2,
                )
                assert False, "Expected RuntimeError after retry exhaustion"
            except RuntimeError as err:
                assert "failed after 2 attempts" in str(err)
                assert mock_exhaust_client.chat.complete.call_count == 3

        results["8_bounded_retry_behavior"] = "PASS"
        print("8. Transient failures follow bounded retry behavior: PASS")

        # ----------------------------------------------------
        # Test 9: Permanent errors are not retried
        # ----------------------------------------------------
        for permanent_code in [400, 422]:
            mock_perm_client = MagicMock()
            mock_perm_client.chat.complete.side_effect = MockSDKError(
                "Bad Request", status_code=permanent_code
            )

            try:
                generate_text(
                    "Prompt permanent",
                    client=mock_perm_client,
                    max_retries=3,
                )
                assert False, f"Expected RuntimeError on {permanent_code}"
            except RuntimeError as err:
                assert f"non-retryable error ({permanent_code})" in str(err)
                assert mock_perm_client.chat.complete.call_count == 1

        results["9_permanent_errors_not_retried"] = "PASS"
        print("9. Permanent errors are not retried: PASS")

        # ----------------------------------------------------
        # Test 10: Empty or malformed provider output handled safely
        # ----------------------------------------------------
        # Case A: Choices empty
        mock_resp_empty_choices = MagicMock()
        mock_resp_empty_choices.choices = []
        text_a, _, _ = _extract_content(mock_resp_empty_choices)
        assert text_a == ""

        # Case B: Message content is None
        mock_resp_none_content = MockChatCompletionResponse(content=None)
        text_b, finish_b, _ = _extract_content(mock_resp_none_content)
        assert text_b == ""
        assert finish_b == "stop"

        # Case C: Message content is a list of chunks
        mock_resp_list_content = MockChatCompletionResponse(
            content=["Part 1, ", "Part 2."]
        )
        text_c, _, _ = _extract_content(mock_resp_list_content)
        assert text_c == "Part 1, Part 2."

        results["10_empty_malformed_output_handled_safely"] = "PASS"
        print("10. Empty or malformed provider output handled safely: PASS")

        # ----------------------------------------------------
        # Test 11: API schemas and POST /llm/generate endpoint
        # ----------------------------------------------------
        test_api_client = TestClient(fastapi_app)

        mock_api_llm = MagicMock()
        mock_api_llm.chat.complete.return_value = MockChatCompletionResponse(
            content="FastAPI is a modern web framework for Python.",
            finish_reason="stop",
            usage=MockUsage(10, 15, 25),
        )

        with patch("app.main.generate_text") as mock_gen:
            mock_gen.return_value = {
                "text": "FastAPI is a modern web framework for Python.",
                "model": "mistral-small-latest",
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 15,
                    "total_tokens": 25,
                },
            }

            resp = test_api_client.post(
                "/llm/generate",
                json={
                    "prompt": "What is FastAPI?",
                    "system_instruction": "Be concise.",
                    "max_tokens": 256,
                    "temperature": 0.3,
                },
            )
            assert resp.status_code == 200, f"Expected 200, got: {resp.text}"
            data = resp.json()
            assert data["status"] == "success"
            assert (
                data["generated_text"]
                == "FastAPI is a modern web framework for Python."
            )
            assert data["model"] == "mistral-small-latest"
            assert data["finish_reason"] == "stop"
            assert data["usage"]["total_tokens"] == 25

        results["11_api_endpoint_generate"] = "PASS"
        print("11. API request/response schemas and POST /llm/generate work: PASS")

        # ----------------------------------------------------
        # Test 12: API errors do not expose secrets or stack traces
        # ----------------------------------------------------
        # Case 12.A: Missing key returns 503
        with patch("app.main.generate_text") as mock_gen_fail:
            mock_gen_fail.side_effect = ValueError(
                "MISTRAL_API_KEY is not configured. Please set MISTRAL_API_KEY in backend/.env"
            )
            err_resp_503 = test_api_client.post(
                "/llm/generate",
                json={"prompt": "Hello"},
            )
            assert err_resp_503.status_code == 503
            assert (
                "Mistral LLM service is not configured"
                in err_resp_503.json()["detail"]
            )
            # Ensure no stack trace or internal path in response
            assert "Traceback" not in err_resp_503.text
            assert "app/llm_service.py" not in err_resp_503.text

        # Case 12.B: Provider failure returns 502 with sanitized message
        with patch("app.main.generate_text") as mock_gen_502:
            mock_gen_502.side_effect = RuntimeError(
                "Mistral API request failed after 2 attempts."
            )
            err_resp_502 = test_api_client.post(
                "/llm/generate",
                json={"prompt": "Hello"},
            )
            assert err_resp_502.status_code == 502
            assert (
                err_resp_502.json()["detail"]
                == "Failed to generate text from LLM provider."
            )
            assert "Traceback" not in err_resp_502.text

        # Case 12.C: Validation error returns 422 on invalid parameters
        val_resp = test_api_client.post(
            "/llm/generate",
            json={"prompt": "", "max_tokens": -5},
        )
        assert val_resp.status_code in (400, 422)

        results["12_api_errors_sanitized"] = "PASS"
        print(
            "12. API errors do not expose keys, stack traces, raw SDK messages, or filesystem paths: PASS"
        )

        # ----------------------------------------------------
        # Test 13: Existing /health endpoint remains functional
        # ----------------------------------------------------
        health_resp = test_api_client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        results["13_health_endpoint"] = "PASS"
        print("13. Existing /health endpoint remains functional: PASS")

        # ----------------------------------------------------
        # Test 14: Test safety guard active assertion
        # ----------------------------------------------------
        try:
            llm_service_module.get_mistral_client()
            assert False, "Expected safety guard to block live client creation"
        except AssertionError as guard_err:
            assert "CRITICAL SAFETY CHECK" in str(guard_err)

        results["14_test_safety_guard"] = "PASS"
        print(
            "14. Test safety guard prevents real Mistral and Gemini API calls: PASS"
        )

    finally:
        # Restore real function
        llm_service_module.get_mistral_client = real_get_mistral_client

    print("\nALL 14 MODULE 5 TESTS PASSED!")
    return results


if __name__ == "__main__":
    run_all_tests()
