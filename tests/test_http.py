"""Retry behaviour of ingest.http.get_json (no network, no real waiting)."""

import httpx
import pytest

from jobmatch.ingest.http import SourceFetchError, get_json


def scripted_client(responses: list[httpx.Response | Exception]) -> httpx.Client:
    """Each request gets the next scripted response (or raises the next exception)."""
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_retries_server_errors_then_succeeds() -> None:
    waits: list[float] = []
    client = scripted_client(
        [httpx.Response(503), httpx.Response(502), httpx.Response(200, json={"ok": True})]
    )

    assert get_json(client, "https://x.test/", sleep=waits.append) == {"ok": True}
    assert waits == [1.0, 2.0]  # exponential backoff


def test_honours_retry_after_header() -> None:
    waits: list[float] = []
    client = scripted_client(
        [httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, json=[])]
    )

    get_json(client, "https://x.test/", sleep=waits.append)

    assert waits == [7.0]


def test_retries_network_errors() -> None:
    waits: list[float] = []
    client = scripted_client([httpx.ConnectError("boom"), httpx.Response(200, json=[])])

    assert get_json(client, "https://x.test/", sleep=waits.append) == []


def test_does_not_retry_client_errors() -> None:
    waits: list[float] = []
    client = scripted_client([httpx.Response(403)])

    with pytest.raises(SourceFetchError, match="403"):
        get_json(client, "https://x.test/", sleep=waits.append)
    assert waits == []  # a 403 won't fix itself; don't hammer the source


def test_gives_up_after_max_attempts() -> None:
    client = scripted_client([httpx.Response(500)] * 3)

    with pytest.raises(SourceFetchError, match="after 3 attempts"):
        get_json(client, "https://x.test/", sleep=lambda _: None)
