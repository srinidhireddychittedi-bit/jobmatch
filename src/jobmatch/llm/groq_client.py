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

import json
import re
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
        except groq.BadRequestError as exc:
            salvaged = _salvage_failed_tool_call(exc, tools)
            if salvaged is None:
                raise LLMError(f"groq request failed: {exc}") from exc
            return ChatTurn("", [salvaged], Usage(), self.model)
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


_CHANNEL_SUFFIX = re.compile(r"<\|.*$")


def _salvage_failed_tool_call(
    exc: groq.BadRequestError, tools: list[dict[str, Any]]
) -> ToolCall | None:
    """Recover a tool call that gpt-oss wrote with a stray channel tag in its name.

    Found by the Phase 7 agent eval: the model sometimes calls
    "respond<|channel|>commentary" instead of "respond". Groq rejects that with
    HTTP 400 (code tool_use_failed) but returns the generation in
    `failed_generation`. The arguments are fine, so dropping the tag from the
    name and checking it against the tools we offered gives the call the model
    meant. Anything else (not this error, unparseable, unknown tool) is not
    salvaged and the error is raised as before.
    """
    body = exc.body if isinstance(exc.body, dict) else {}
    error = body.get("error", body)
    if not isinstance(error, dict) or error.get("code") != "tool_use_failed":
        return None
    try:
        generation = json.loads(error.get("failed_generation", ""))
        name = _CHANNEL_SUFFIX.sub("", str(generation["name"]))
        arguments = generation["arguments"]
    except (ValueError, KeyError, TypeError):
        return None
    offered = {tool["function"]["name"] for tool in tools}
    if name not in offered or not isinstance(arguments, dict):
        return None
    return ToolCall(id="salvaged-call", name=name, arguments=json.dumps(arguments))
