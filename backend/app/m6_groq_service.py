"""
Groq LLM Service for AI PDF Chat System (Module 6.5).

Generates text using Groq-supported models (default: llama-3.3-70b-versatile)
via the official Groq Python SDK with secure configuration, input validation,
bounded retries for transient failures, and strict error sanitization.
"""

import logging
import math
import time
from typing import Any

from groq import Groq

logger = logging.getLogger("app.m6_groq_service")

try:
    from app.config import (
        GROQ_MAX_RETRIES,
        GROQ_MAX_TOKENS,
        GROQ_MODEL,
        GROQ_TIMEOUT_SECONDS,
        get_groq_api_key,
    )
except ImportError:
    from config import (
        GROQ_MAX_RETRIES,
        GROQ_MAX_TOKENS,
        GROQ_MODEL,
        GROQ_TIMEOUT_SECONDS,
        get_groq_api_key,
    )


def get_groq_client(
    api_key: str | None = None,
    timeout_seconds: float | None = None,
) -> Groq:
    """
    Initialize and return an official Groq client.
    Uses the provided api_key or fetches GROQ_API_KEY from environment.
    Never prints, logs, or exposes the API key.

    Args:
        api_key: Optional API key override.
        timeout_seconds: Optional timeout in seconds.

    Returns:
        Groq client instance.
    """
    if api_key is None:
        api_key = get_groq_api_key()

    timeout_sec = (
        timeout_seconds if timeout_seconds is not None else GROQ_TIMEOUT_SECONDS
    )
    return Groq(
        api_key=api_key,
        timeout=timeout_sec if timeout_sec and timeout_sec > 0 else 30.0,
    )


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


def _extract_groq_content(response: Any) -> tuple[str, str | None, dict[str, int] | None]:
    """Safely extract generated text, finish reason, and token usage from Groq response."""
    if not response or not hasattr(response, "choices") or not response.choices:
        return "", None, None

    choice = response.choices[0]
    if choice is None:
        return "", None, None

    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason is not None:
        finish_reason = str(finish_reason)

    message = getattr(choice, "message", None)
    if message is None:
        return "", finish_reason, None

    content = getattr(message, "content", "")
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

    usage = None
    raw_usage = getattr(response, "usage", None)
    if raw_usage is not None:
        usage = {
            "prompt_tokens": getattr(raw_usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(raw_usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(raw_usage, "total_tokens", 0) or 0,
        }
        details = getattr(raw_usage, "completion_tokens_details", None)
        if details is not None:
            reasoning_tokens = getattr(details, "reasoning_tokens", None)
            if reasoning_tokens is not None:
                usage["reasoning_tokens"] = int(reasoning_tokens)

    return text, finish_reason, usage


def generate_groq_text(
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
    Generate text using Groq chat completions API with bounded retry and error sanitization.

    Args:
        prompt: User prompt text (required, non-empty).
        system_instruction: Optional system instruction.
        max_tokens: Maximum tokens to generate (1 to 4096, default 512).
        temperature: Sampling temperature (0.0 to 1.5, default 0.2).
        model: Model identifier override (defaults to GROQ_MODEL).
        client: Optional pre-configured Groq client (for testing/mocking).
        max_retries: Optional maximum retries for transient failures.
        timeout_seconds: Optional timeout in seconds.
        return_details: If True, returns dictionary with text, model, finish_reason, usage.
                        If False (default), returns generated text string.

    Returns:
        Generated text string or dictionary.

    Raises:
        ValueError: On empty prompt or parameter validation failure.
        RuntimeError: On provider non-retryable error or transient failure exhaustion.
    """
    clean_prompt = validate_prompt(prompt)
    valid_max_tokens, valid_temperature = validate_parameters(max_tokens, temperature)

    model_name = model.strip() if model and str(model).strip() else GROQ_MODEL
    effective_max_retries = (
        max_retries if max_retries is not None else GROQ_MAX_RETRIES
    )
    timeout_sec = (
        timeout_seconds if timeout_seconds is not None else GROQ_TIMEOUT_SECONDS
    )

    # Construct chat messages list
    messages: list[dict[str, str]] = []
    if system_instruction and str(system_instruction).strip():
        messages.append({"role": "system", "content": str(system_instruction).strip()})
    messages.append({"role": "user", "content": clean_prompt})

    # Initialize client if not provided
    if client is None:
        client = get_groq_client(timeout_seconds=timeout_sec)

    attempt = 0
    backoff = 0.5

    while attempt <= effective_max_retries:
        try:
            logger.info(
                "Groq completion request: model=%s, prompt_chars=%d, max_tokens=%d, temperature=%.2f, attempt=%d",
                model_name,
                len(clean_prompt),
                valid_max_tokens,
                valid_temperature,
                attempt + 1,
            )
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=valid_max_tokens,
                temperature=valid_temperature,
            )

            text, finish_reason, usage = _extract_groq_content(response)
            logger.info(
                "Groq completion response: model=%s, finish_reason=%s, content_len=%d, is_empty=%s, usage=%s",
                model_name,
                finish_reason,
                len(text),
                not bool(text.strip()),
                usage,
            )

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
            if status_code is None and hasattr(exc, "response"):
                status_code = getattr(exc.response, "status_code", None)
            if status_code is None and hasattr(exc, "code"):
                status_code = getattr(exc.code, "code", None)

            logger.warning(
                "Groq completion error (attempt %d/%d): error_type=%s, status_code=%s, message=%s",
                attempt + 1,
                effective_max_retries + 1,
                type(exc).__name__,
                status_code,
                str(exc)[:120],
            )

            # Permanent / non-retryable errors (e.g. 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404, 422)
            if status_code in (400, 401, 403, 404, 422):
                raise RuntimeError(
                    f"Groq API non-retryable error ({status_code})."
                ) from exc

            # Do not retry on validation or programming errors
            if isinstance(exc, (ValueError, TypeError)):
                raise

            attempt += 1
            if attempt > effective_max_retries:
                raise RuntimeError(
                    f"Groq API request failed after {effective_max_retries} attempts."
                ) from exc

            time.sleep(backoff)
            backoff *= 2.0

    raise RuntimeError("Unexpected failure in Groq text generation loop.")
