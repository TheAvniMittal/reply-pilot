"""LLM provider wrapper (Groq) with strict Pydantic validation, 1 retry, and MOCK mode.

Key guarantees:
- Temperature is always 0 for deterministic classification/extraction.
- Uses Groq's json_schema structured output (strict where supported) and validates
  every response again with Pydantic.
- Automatically retries ONCE if JSON parsing or Pydantic validation fails,
  feeding the exact validation error back to the model.
- Supports a deterministic MOCK mode so unit tests never require network or API keys.
- Never prints or logs API keys.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Callable, TypeVar

from groq import BadRequestError, Groq, RateLimitError
from pydantic import BaseModel, ValidationError

from app.config import Settings, get_settings


T = TypeVar("T", bound=BaseModel)


class LLMValidationError(RuntimeError):
    """Raised when the LLM fails JSON/Pydantic validation even after retry."""


class LLMRateLimitError(RuntimeError):
    """Raised when Groq returns a rate-limit error (HTTP 429)."""


def build_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model's JSON schema to OpenAI/Groq strict-mode compatible format.

    Strict json_schema requires:
    - additionalProperties: false on every object node
    - every property listed in 'required'
    - no unsupported 'default' or custom 'format' keywords in the wire grammar
      (Pydantic still enforces EmailStr, date, min_length, etc. locally!)
    """
    schema = copy.deepcopy(model_cls.model_json_schema())

    def _normalize(node: Any) -> Any:
        if isinstance(node, list):
            return [_normalize(item) for item in node]
        if not isinstance(node, dict):
            return node

        # Remove metadata/format keys that some strict-schema backends reject
        node.pop("default", None)
        if node.get("format") in {"email", "date", "date-time"}:
            node.pop("format", None)

        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            props = node.get("properties", {})
            node["required"] = list(props.keys())

        for key, value in list(node.items()):
            node[key] = _normalize(value)
        return node

    return _normalize(schema)


class LLMClient:
    """Thin wrapper around Groq Chat Completions with structured Pydantic output."""

    def __init__(
        self,
        settings: Settings | None = None,
        model: str | None = None,
        mock: bool = False,
        mock_handler: Callable[[list[dict[str, str]], type[BaseModel], int], str] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model = model or self.settings.groq_model
        self.mock = mock
        self.mock_handler = mock_handler
        self._client: Groq | None = None

        if not self.mock:
            if not self.settings.groq_api_key.strip():
                raise ValueError(
                    "GROQ_API_KEY is not set in .env. Run scripts/setup_env.py or use mock=True for tests."
                )
            self._client = Groq(api_key=self.settings.groq_api_key)

    def _call_groq(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        strict_schema: bool = True,
    ) -> str:
        """Execute a single Groq chat completion request at temperature=0."""
        assert self._client is not None
        schema = build_strict_json_schema(response_model)
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "strict": strict_schema,
                "schema": schema,
            },
        }
        try:
            completion = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0,
                response_format=response_format,  # type: ignore[arg-type]
            )
            return completion.choices[0].message.content or ""
        except RateLimitError as exc:
            raise LLMRateLimitError(
                f"Groq rate limit hit for model '{self.model}'. "
                "Wait briefly or temporarily switch GROQ_MODEL to 'openai/gpt-oss-20b' "
                "(remember to clear eval/cache.json and rerun dev eval if you switch models)."
            ) from exc
        except BadRequestError:
            # If strict json_schema isn't supported for this schema/model, fall back to
            # best-effort json_schema (strict=False); Pydantic still validates strictly below.
            if strict_schema:
                return self._call_groq(messages, response_model, strict_schema=False)
            completion = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0,
                response_format={"type": "json_object"},
            )
            return completion.choices[0].message.content or ""

    def _call_provider(
        self,
        messages: list[dict[str, str]],
        response_model: type[BaseModel],
        attempt: int,
    ) -> str:
        if self.mock:
            if self.mock_handler is not None:
                return self.mock_handler(messages, response_model, attempt)
            raise ValueError("LLMClient in mock=True mode requires a mock_handler.")
        return self._call_groq(messages, response_model)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Request structured JSON from the LLM and validate with Pydantic (1 retry on error)."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_error: Exception | None = None
        for attempt in (1, 2):
            raw_text = self._call_provider(messages, response_model, attempt)
            try:
                parsed = json.loads(raw_text)
                return response_model.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                if attempt == 1:
                    # Feed the exact schema/JSON error back for a single targeted retry
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response failed JSON/schema validation with error:\n"
                                f"{exc}\n\n"
                                "Return ONLY a valid JSON object matching the required schema."
                            ),
                        }
                    )

        raise LLMValidationError(
            f"LLM output failed {response_model.__name__} validation after 2 attempts: {last_error}"
        )
