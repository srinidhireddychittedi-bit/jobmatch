"""Tests for the JSON log formatter."""

import json
import logging

from jobmatch.logging_config import JsonFormatter, request_id_var


def make_record(message: str, **extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=None,
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_formats_record_as_single_json_line() -> None:
    line = JsonFormatter().format(make_record("hello"))

    assert "\n" not in line
    data = json.loads(line)
    assert data["message"] == "hello"
    assert data["level"] == "INFO"
    assert data["request_id"] == "-"  # outside any request


def test_includes_request_id_from_context() -> None:
    token = request_id_var.set("req-42")
    try:
        data = json.loads(JsonFormatter().format(make_record("inside request")))
    finally:
        request_id_var.reset(token)

    assert data["request_id"] == "req-42"


def test_includes_extra_fields() -> None:
    data = json.loads(JsonFormatter().format(make_record("done", status=200, path="/health")))

    assert data["status"] == 200
    assert data["path"] == "/health"
