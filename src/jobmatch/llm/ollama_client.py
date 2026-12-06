"""Ollama (local models) implementation of LLMClient, via its native HTTP API.

Docs: https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-chat-completion
The `format` field accepts a JSON Schema to constrain the output.

Plain httpx instead of another SDK: it's one POST request.
"""

import json
from typing import Any

import httpx

from jobmatch.llm.base import ChatTurn, LLMError, LLMResponse, Message, ToolCall, Usage


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.model = model
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def complete(
        self,
        messages: list[Message],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }
        if json_schema is not None:
            body["format"] = json_schema
        try:
            response = self._client.post("/api/chat", json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama request failed: {exc}") from exc

        data = response.json()
        return LLMResponse(
            content=data["message"]["content"],
            # Ollama reports token counts as prompt_eval_count / eval_count.
            usage=Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0)),
            model=data.get("model", self.model),
        )

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ChatTurn:
        """Tool calling via /api/chat. Ollama's format differs from OpenAI's in two
        ways handled here: arguments are a JSON object (not a string), and tool
        calls have no ids (we number them)."""
        outgoing = []
        for message in messages:
            if message.get("tool_calls"):
                message = {
                    **message,
                    "tool_calls": [
                        {"function": {"name": c["function"]["name"],
                                      "arguments": json.loads(c["function"]["arguments"])}}
                        for c in message["tool_calls"]
                    ],
                }  # fmt: skip
            outgoing.append(message)
        body = {"model": self.model, "messages": outgoing, "tools": tools, "stream": False,
                "options": {"temperature": 0}}  # fmt: skip
        try:
            response = self._client.post("/api/chat", json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama request failed: {exc}") from exc
        data = response.json()
        calls = [
            ToolCall(
                id=f"call_{i}",
                name=c["function"]["name"],
                arguments=json.dumps(c["function"].get("arguments", {})),
            )
            for i, c in enumerate(data["message"].get("tool_calls") or [])
        ]
        return ChatTurn(
            data["message"].get("content", ""),
            calls,
            Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0)),
            data.get("model", self.model),
        )
