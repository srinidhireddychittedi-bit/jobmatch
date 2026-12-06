"""Groq implementation of LLMClient.

Docs:
  Quickstart / chat: https://console.groq.com/docs/quickstart
  Structured outputs: https://console.groq.com/docs/structured-outputs
  Models:            https://console.groq.com/docs/models

Tool use:          https://console.groq.com/docs/tool-use
  gpt-oss models support tool calling but not parallel tool calls, so the
  agent handles one call per step anyway.

Retries: the official SDK already retries connection errors, 429s and 5xx
responses with exponential backoff (`max_retries`). We don't add a second
retry layer on top, which would multiply the attempts.
"""

from typing import Any

import groq

from jobmatch.llm.base import ChatTurn, LLMError, LLMResponse, Message, ToolCall, Usage


class GroqClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 5,
        reasoning_effort: str = "",
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._client = groq.Groq(api_key=api_key, timeout=timeout, max_retries=max_retries)

    def complete(
        self,
        messages: list[Message],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if json_schema is not None:
            # strict=True: the model's output is constrained to the schema.
            # Requires every property to be listed in "required" and
            # additionalProperties=false (see structured.strict_json_schema).
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": json_schema, "strict": True},
            }
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=0,  # extraction should be repeatable, not creative
                **kwargs,
            )
        except groq.APIError as exc:
            raise LLMError(f"groq request failed: {exc}") from exc

        usage = Usage()
        if response.usage is not None:
            usage = Usage(response.usage.prompt_tokens, response.usage.completion_tokens)
        return LLMResponse(
            content=response.choices[0].message.content or "",
            usage=usage,
            model=response.model,
        )

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ChatTurn:
        kwargs: dict[str, Any] = {}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        try:
            # Our plain dicts match the SDK's TypedDicts at runtime; mypy can't
            # pick an overload for them, hence the ignore.
            response = self._client.chat.completions.create(  # type: ignore[call-overload]
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0,
                **kwargs,
            )
        except groq.APIError as exc:
            raise LLMError(f"groq request failed: {exc}") from exc

        message = response.choices[0].message
        calls = [
            # arguments is a JSON *string* in the OpenAI-style format.
            ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
            for call in (message.tool_calls or [])
        ]
        usage = Usage()
        if response.usage is not None:
            usage = Usage(response.usage.prompt_tokens, response.usage.completion_tokens)
        return ChatTurn(message.content or "", calls, usage, response.model)
