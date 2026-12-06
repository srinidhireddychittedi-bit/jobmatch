"""The small interface every LLM provider implements.

The rest of the app only talks to `LLMClient`, never to Groq or Ollama
directly. That's what lets us:
  - swap providers with one setting (JOBMATCH_LLM_PROVIDER),
  - use a scripted fake in tests, so tests never call a real API.

`typing.Protocol` means "anything with these methods counts" (structural
typing): the fake in tests doesn't need to inherit from anything.
"""

from dataclasses import dataclass
from typing import Any, Protocol

# A chat message in the common {"role": ..., "content": ...} shape.
Message = dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens
        )


@dataclass
class LLMResponse:
    content: str
    usage: Usage
    model: str


@dataclass
class ToolCall:
    """One function call the model asked for. `arguments` is the raw JSON
    string the model wrote: it is validated by the caller, never trusted."""

    id: str
    name: str
    arguments: str


@dataclass
class ChatTurn:
    """One model reply in a tool-using conversation: text, tool calls, or both."""

    content: str
    tool_calls: list[ToolCall]
    usage: Usage
    model: str


class LLMError(Exception):
    """The provider failed (network, rate limit, server error) after its own retries."""


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        """Return the model's reply.

        With `json_schema`, the provider is asked to constrain its output to
        that JSON Schema. Callers must still validate the result (see
        structured.py): constrained decoding is not a guarantee on every
        provider or model.
        """
        ...

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ChatTurn:
        """One step of a tool-calling conversation (OpenAI-style message format).

        `tools` are {"type": "function", "function": {name, description,
        parameters}} entries. Tool results are sent back as messages with
        role "tool" and the matching tool_call_id.
        """
        ...
