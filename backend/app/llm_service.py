"""
Mistral Small LLM service for AI PDF Chat System.

Generates text using Mistral AI models (default: mistral-small-latest)
via the official Mistral Python SDK with secure configuration, input validation,
and bounded retries for transient errors.
"""

import math
import time
from typing import Any

try:
    from mistralai import Mistral
except (ImportError, AttributeError):
    from mistralai.client import Mistral

try:
    from app.config import (
        MISTRAL_MAX_RETRIES,
        MISTRAL_MODEL,
        MISTRAL_TIMEOUT_SECONDS,
        get_mistral_api_key,
    )
except ImportError:
    from config import (
        MISTRAL_MAX_RETRIES,
        MISTRAL_MODEL,
        MISTRAL_TIMEOUT_SECONDS,
        get_mistral_api_key,
    )


def get_mistral_client(
    api_key: str | None = None,
    timeout_seconds: float | None = None,
) -> Mistral:
    """
    Initialize and return a Mistral SDK client.
    Uses the provided api_key or fetches MISTRAL_API_KEY from environment.
    Never prints or logs the API key.
    """
    if api_key is None:
        api_key = get_mistral_api_key()

    timeout_sec = (
        timeout_seconds if timeout_seconds is not None else MISTRAL_TIMEOUT_SECONDS
    )
    timeout_ms = int(timeout_sec * 1000) if timeout_sec and timeout_sec > 0 else None
    return Mistral(api_key=api_key, timeout_ms=timeout_ms)


def validate_prompt(prompt: str) -> str:
    """Validate that prompt is a non-empty, non-whitespace string."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")
    return prompt.strip()


def validate_parameters(max_tokens: int, temperature: float) -> tuple[int, float]:
    """Validate max_tokens and temperature bounds."""
    if not isinstance(max_tokens, int) or max_tokens < 1 or max_tokens > 4096:
        raise ValueError(
            f"max_tokens must be an integer between 1 and 4096, got {max_tokens}."
        )
    if (
        not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0.0
        or temperature > 1.5
    ):
        raise ValueError(
            f"temperature must be a numeric value between 0.0 and 1.5, got {temperature}."
        )
    return int(max_tokens), float(temperature)


def _extract_content(response: Any) -> tuple[str, str | None, dict[str, int] | None]:
    """Safely extract generated text, finish reason, and token usage from Mistral response."""
    if not response or not hasattr(response, "choices") or not response.choices:
        return "", None, None

    choice = response.choices[0]
    message = getattr(choice, "message", None)
    content = getattr(message, "content", "") if message else ""

    if content is None:
        text = ""
    elif isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif hasattr(part, "text") and part.text:
                parts.append(str(part.text))
        text = "".join(parts)
    else:
        text = str(content)

    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason is not None:
        finish_reason = str(finish_reason)

    usage = None
    raw_usage = getattr(response, "usage", None)
    if raw_usage is not None:
        usage = {
            "prompt_tokens": getattr(raw_usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(raw_usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(raw_usage, "total_tokens", 0) or 0,
        }

    return text, finish_reason, usage


def generate_text(
    prompt: str,
    system_instruction: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.2,
    model: str | None = None,
    client: Any = None,
    max_retries: int | None = None,
    timeout_seconds: float | None = None,
    return_details: bool = False,
) -> str | dict[str, Any]:
    """
    Generate text using Mistral Small LLM.

    Args:
        prompt: User prompt string (required, non-empty).
        system_instruction: Optional system instruction.
        max_tokens: Maximum tokens to generate (1 to 4096, default 512).
        temperature: Sampling temperature (0.0 to 1.5, default 0.2).
        model: Optional model identifier override (defaults to MISTRAL_MODEL).
        client: Optional pre-configured Mistral client (for testing/mocking).
        max_retries: Optional maximum retries for transient failures.
        timeout_seconds: Optional timeout in seconds.
        return_details: If True, returns dict with text, model, finish_reason, usage.
                        If False (default), returns generated text string.

    Returns:
        Generated text string (if return_details=False) or dictionary (if return_details=True).

    Raises:
        ValueError: On invalid prompt or parameter bounds.
        RuntimeError: On provider error, authentication error, or transient exhaustion.
    """
    clean_prompt = validate_prompt(prompt)
    valid_max_tokens, valid_temperature = validate_parameters(max_tokens, temperature)

    model_name = model.strip() if model and str(model).strip() else MISTRAL_MODEL
    effective_max_retries = (
        max_retries if max_retries is not None else MISTRAL_MAX_RETRIES
    )
    timeout_sec = (
        timeout_seconds if timeout_seconds is not None else MISTRAL_TIMEOUT_SECONDS
    )
    timeout_ms = int(timeout_sec * 1000) if timeout_sec and timeout_sec > 0 else None

    # Construct chat messages
    messages: list[dict[str, str]] = []
    if system_instruction and str(system_instruction).strip():
        messages.append({"role": "system", "content": str(system_instruction).strip()})
    messages.append({"role": "user", "content": clean_prompt})

    # Initialize client if not provided
    if client is None:
        client = get_mistral_client(timeout_seconds=timeout_sec)

    attempt = 0
    backoff = 0.5

    while attempt <= effective_max_retries:
        try:
            response = client.chat.complete(
                model=model_name,
                messages=messages,
                max_tokens=valid_max_tokens,
                temperature=valid_temperature,
                timeout_ms=timeout_ms,
            )

            text, finish_reason, usage = _extract_content(response)

            if return_details:
                return {
                    "text": text,
                    "model": model_name,
                    "finish_reason": finish_reason,
                    "usage": usage,
                }
            return text

        except Exception as exc:
            # Extract HTTP status code if available
            status_code = getattr(exc, "status_code", None)
            if status_code is None and hasattr(exc, "raw_response"):
                status_code = getattr(exc.raw_response, "status_code", None)
            if status_code is None and hasattr(exc, "code"):
                status_code = getattr(exc, "code", None)

            # Permanent / non-retryable errors (e.g. 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404, 422)
            if status_code in (400, 401, 403, 404, 422):
                raise RuntimeError(
                    f"Mistral API non-retryable error ({status_code})."
                ) from exc

            # Do not retry on validation or programming errors
            if isinstance(exc, (ValueError, TypeError)):
                raise

            attempt += 1
            if attempt > effective_max_retries:
                raise RuntimeError(
                    f"Mistral API request failed after {effective_max_retries} attempts."
                ) from exc

            time.sleep(backoff)
            backoff *= 2.0

    raise RuntimeError("Unexpected failure in Mistral text generation loop.")
