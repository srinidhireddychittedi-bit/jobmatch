"""Test doubles for the LLM, the embedder and job sources.

Tests never call a real LLM or embedding model: these fakes return
scripted, deterministic results and record how they were called.
"""

import hashlib
import json
import math
import random
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import httpx

from jobmatch.ingest.connectors.base import Connector, FetchResult, RawJob
from jobmatch.ingest.http import SourceFetchError
from jobmatch.llm.base import ChatTurn, LLMError, LLMResponse, Message, ToolCall, Usage


class FakeLLM:
    """Replies with scripted outputs, in order. An Exception in the script is raised.

    If the script runs out, `default` (a dict or JSON string) is returned.
    """

    model = "fake-model"

    def __init__(
        self, script: Sequence[str | dict[str, Any] | Exception] = (), default: Any = None
    ):
        self.script = list(script)
        self.default = default
        self.calls: list[list[Message]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
    ) -> LLMResponse:
        self.calls.append(messages)
        item = self.script.pop(0) if self.script else self.default
        if item is None:
            raise LLMError("FakeLLM: nothing scripted")
        if isinstance(item, Exception):
            raise item
        content = item if isinstance(item, str) else json.dumps(item)
        return LLMResponse(content=content, usage=Usage(100, 20), model=self.model)


def call(name: str, arguments: Any = None, call_id: str | None = None) -> ToolCall:
    """A scripted tool call. `arguments` may be a dict, or a raw string (to send bad JSON)."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
    return ToolCall(id=call_id or f"call-{name}", name=name, arguments=raw)


class FakeChatLLM(FakeLLM):
    """FakeLLM plus `chat`: replies from `turns`, in order.

    A turn is a list of ToolCalls (the model calls tools), a str (a plain
    text reply), or an Exception (raised). When `turns` runs out, the model
    calls `respond` with `fallback`. `complete` (summaries, cover letters)
    still uses the FakeLLM script. Every `chat` call's messages and tool
    names are recorded, so tests can check what the model was shown.
    """

    def __init__(
        self,
        turns: Sequence[list[ToolCall] | str | Exception] = (),
        script: Sequence[str | dict[str, Any] | Exception] = (),
        fallback: str = "Done.",
    ):
        super().__init__(script, default=None)
        self.turns = list(turns)
        self.fallback = fallback
        self.chat_calls: list[list[Message]] = []
        self.tools_offered: list[list[str]] = []

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ChatTurn:
        self.chat_calls.append([dict(m) for m in messages])
        self.tools_offered.append([t["function"]["name"] for t in tools])
        item = (
            self.turns.pop(0)
            if self.turns
            else [call("respond", {"message": self.fallback, "job_ids": []})]
        )
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return ChatTurn(content=item, tool_calls=[], usage=Usage(50, 10), model=self.model)
        return ChatTurn(content="", tool_calls=item, usage=Usage(50, 10), model=self.model)


def extraction_json(**overrides: Any) -> dict[str, Any]:
    """A valid JobExtraction payload with everything unknown, plus overrides."""
    payload: dict[str, Any] = {
        "required_skills": [],
        "nice_to_have_skills": [],
        "seniority": None,
        "remote_type": None,
        "employment_type": None,
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "salary_period": None,
    }
    payload.update(overrides)
    return payload


class FakeEmbedder:
    """Deterministic unit vectors.

    By default a text's vector is pseudo-random but stable (seeded by its
    hash), so different texts are nearly orthogonal. Texts containing a key
    of `pinned` get that vector instead, to make chosen texts similar.
    """

    model_name = "fake-embedder"

    def __init__(self, dim: int = 384, pinned: dict[str, list[float]] | None = None):
        self.dim = dim
        self.pinned = pinned or {}
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        for key, vector in self.pinned.items():
            if key in text:
                return vector
        rng = random.Random(hashlib.sha256(text.encode()).hexdigest())
        values = [rng.gauss(0, 1) for _ in range(self.dim)]
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]


def unit_vector(dim: int, position: int, wobble: float = 0.0) -> list[float]:
    """Mostly along one axis; `wobble` tilts it slightly (for "nearly equal" vectors)."""
    v = [0.0] * dim
    v[position] = 1.0
    v[(position + 1) % dim] = wobble
    return v


class FakeConnector(Connector):
    """A source whose listing the test controls. Set `.jobs`, `.complete` or `.error`."""

    base_url = "https://fake.example"
    terms_url = "https://fake.example/terms"
    attribution = "Job listing from Fake"
    min_sync_interval = timedelta(hours=6)

    def __init__(self, name: str = "fake", jobs: list[RawJob] | None = None):
        self.name = name
        self.jobs = jobs or []
        self.complete = True
        self.error: str | None = None
        self.fetch_count = 0

    def fetch(self, client: httpx.Client) -> FetchResult:
        self.fetch_count += 1
        if self.error:
            raise SourceFetchError(self.error)
        return FetchResult(list(self.jobs), complete=self.complete)
