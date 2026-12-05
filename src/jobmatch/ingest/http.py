"""HTTP helpers for job sources: one polite client, and GET with retries.

Retry policy (hand-written so every rule is visible):
  - Retry network errors, 429 (rate limited) and 5xx (server trouble).
  - Don't retry other 4xx: a 404 or 403 won't fix itself, and hammering a
    source that said "no" is exactly what its terms ask us not to do.
  - Exponential backoff: 1s, 2s, 4s ... If the server sends Retry-After,
    wait that long instead (capped, so one bad header can't stall the sync).
"""

import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Identify ourselves honestly, without personal contact details.
USER_AGENT = "jobmatch-portfolio/0.1 (non-commercial job search demo)"

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_WAIT_SECONDS = 30.0


def make_http_client(timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        follow_redirects=True,
    )


class SourceFetchError(Exception):
    """A source could not be fetched, even after retries."""


def get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    *,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,  # injectable so tests don't actually wait
) -> Any:
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url, params=params)
        except httpx.TransportError as exc:  # DNS failure, connection reset, timeout ...
            error: str = f"network error: {exc}"
            wait = 2.0 ** (attempt - 1)
        else:
            if response.status_code < 400:
                return response.json()
            if response.status_code not in RETRYABLE_STATUS:
                raise SourceFetchError(f"GET {url} -> HTTP {response.status_code} (not retried)")
            error = f"HTTP {response.status_code}"
            wait = _retry_after_seconds(response) or 2.0 ** (attempt - 1)

        if attempt == attempts:
            raise SourceFetchError(f"GET {url} failed after {attempts} attempts: {error}")
        wait = min(wait, MAX_WAIT_SECONDS)
        logger.warning(
            "retrying source request", extra={"url": url, "error": error, "wait_s": wait}
        )
        sleep(wait)
    raise AssertionError("unreachable")  # the loop always returns or raises


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return float(value)  # we only handle the "seconds" form, not HTTP dates
    except ValueError:
        return None
