"""Structured JSON logging with a per-request ID.

Why plain `logging` and not a library like structlog? It is enough for one
JSON line per log record, has no extra dependency, and every line here is
easy to explain.

How the request ID gets into every log line:
  1. The request-ID middleware stores the ID in a ContextVar at the start of a request.
  2. JsonFormatter reads that ContextVar when it formats each record.
A ContextVar is like a thread-local, but it also works with asyncio: each
request handled concurrently sees its own value.
"""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime

# "-" means "not inside a request" (e.g. startup logs, background jobs).
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# Attributes that every LogRecord has. Anything else was passed by the caller
# via `extra={...}` and should be included in the JSON output.
_STANDARD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__.keys()) | {
    "message",
    "asctime",
    "taskName",
    "color_message",  # uvicorn's copy of the message with terminal colour codes
}


class JsonFormatter(logging.Formatter):
    """Format each log record as a single line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        # Fields passed with logger.info("...", extra={"path": "/health"}).
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        # default=str: never crash logging because a value isn't JSON-serialisable.
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Send all logs (ours and uvicorn's) to stdout as JSON.

    Stdout, not a file: in Docker and on Render/Fly the platform collects stdout.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)

    # Uvicorn installs its own handlers; remove them so its logs go through ours.
    # We silence uvicorn.access because our middleware logs each request
    # with the request ID and latency, which is more useful.
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True
    logging.getLogger("uvicorn.access").disabled = True
