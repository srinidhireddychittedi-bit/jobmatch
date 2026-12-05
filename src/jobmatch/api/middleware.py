"""Request-ID and access-log middleware.

For every HTTP request this:
  - reuses the caller's X-Request-ID header if it looks safe, otherwise makes a new one,
  - puts it in a ContextVar so every log line during the request carries it,
  - returns it in the X-Request-ID response header (so a user can quote it in a bug report),
  - logs one "request finished" line with method, path, status and latency.
"""

import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response

from jobmatch.logging_config import request_id_var

logger = logging.getLogger("jobmatch.access")

REQUEST_ID_HEADER = "X-Request-ID"

# Only accept short, plain IDs from clients, so nobody can inject
# newlines or huge strings into our logs through this header.
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    incoming = request.headers.get(REQUEST_ID_HEADER, "")
    request_id = incoming if _SAFE_ID.match(incoming) else uuid.uuid4().hex

    # set() returns a token; reset(token) restores the previous value afterwards.
    token = request_id_var.set(request_id)
    start = time.perf_counter()
    status_code = 500  # assume failure until we get a response
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    finally:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "request finished",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": status_code,
                "latency_ms": latency_ms,
            },
        )
        request_id_var.reset(token)
