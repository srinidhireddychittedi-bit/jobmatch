"""Structured output: ask for JSON matching a Pydantic model, validate, retry once.

Flow:
  1. Build a JSON Schema from the Pydantic model and send it with the request,
     so the provider constrains the output (Groq "strict" mode).
  2. Validate the reply with Pydantic anyway. Constrained decoding enforces
     the *shape*; Pydantic also enforces our own rules (value ranges, etc.)
     and protects us if a provider or model ignores the schema.
  3. If validation fails, retry ONCE, showing the model its own output and
     the exact validation errors. One retry fixes most slips; more retries
     mostly burn tokens on inputs the model can't handle.
"""

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from jobmatch.llm.base import LLMClient, Message, Usage

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(Exception):
    """The model's reply was still invalid after the retry."""

    def __init__(self, message: str, usage: Usage) -> None:
        super().__init__(message)
        self.usage = usage  # tokens were spent even though we failed; we still count them


@dataclass
class StructuredResult(Generic[T]):
    value: T
    usage: Usage
    model: str
    attempts: int


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema for `model`, in the form strict structured outputs require.

    Pydantic already marks every field without a default as required, and
    `extra="forbid"` adds additionalProperties=false. This checks those
    rules hold, so a model that breaks them fails loudly in tests instead
    of being rejected by the provider at runtime.
    """
    schema = model.model_json_schema()
    properties = set(schema.get("properties", {}))
    if set(schema.get("required", [])) != properties:
        raise ValueError(f"{model.__name__}: every field must be required (no defaults)")
    if schema.get("additionalProperties") is not False:
        raise ValueError(f'{model.__name__}: set model_config = ConfigDict(extra="forbid")')
    return schema


def generate_structured(
    llm: LLMClient, messages: list[Message], output_type: type[T]
) -> StructuredResult[T]:
    schema = strict_json_schema(output_type)
    usage = Usage()

    response = llm.complete(messages, json_schema=schema, schema_name=output_type.__name__)
    usage += response.usage
    try:
        value = output_type.model_validate_json(response.content)
        return StructuredResult(value, usage, response.model, attempts=1)
    except ValidationError as exc:
        first_error = exc

    retry_messages = [
        *messages,
        {"role": "assistant", "content": response.content},
        {
            "role": "user",
            "content": (
                "Your reply did not match the required JSON schema. Errors:\n"
                f"{first_error}\n"
                "Reply again with corrected JSON only."
            ),
        },
    ]
    response = llm.complete(retry_messages, json_schema=schema, schema_name=output_type.__name__)
    usage += response.usage
    try:
        value = output_type.model_validate_json(response.content)
        return StructuredResult(value, usage, response.model, attempts=2)
    except ValidationError as exc:
        raise StructuredOutputError(f"invalid after retry: {exc}", usage) from exc
