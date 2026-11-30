from __future__ import annotations

import asyncio
import concurrent.futures
import io
import sys
import threading
from collections.abc import AsyncGenerator, Callable, Iterator

import a2wsgi
import httpx2
import pytest

from uvicorn._types import (
    ASGIReceiveEvent,
    ASGISendEvent,
    Environ,
    HTTPRequestEvent,
    HTTPScope,
    StartResponse,
)
from uvicorn.middleware import wsgi


def hello_world(environ: Environ, start_response: StartResponse) -> list[bytes]:
    status = "200 OK"
    output = b"Hello World!\n"
    headers = [
        ("Content-Type", "text/plain; charset=utf-8"),
        ("Content-Length", str(len(output))),
    ]
    start_response(status, headers, None)
    return [output]


def echo_body(environ: Environ, start_response: StartResponse) -> list[bytes]:
    status = "200 OK"
    output = environ["wsgi.input"].read()
    headers = [
        ("Content-Type", "text/plain; charset=utf-8"),
        ("Content-Length", str(len(output))),
    ]
    start_response(status, headers, None)
    return [output]


def raise_exception(environ: Environ, start_response: StartResponse) -> list[bytes]:
    raise RuntimeError("Something went wrong")


def return_exc_info(environ: Environ, start_response: StartResponse) -> list[bytes]:
    try:
        raise RuntimeError("Something went wrong")
    except RuntimeError:
        status = "500 Internal Server Error"
        output = b"Internal Server Error"
        headers = [
            ("Content-Type", "text/plain; charset=utf-8"),
            ("Content-Length", str(len(output))),
        ]
        start_response(status, headers, sys.exc_info())  # type: ignore[arg-type]
        return [output]


def make_scope() -> HTTPScope:
    return {
        "asgi": {"version": "3.0", "spec_version": "2.0"},
        "scheme": "http",
        "raw_path": b"/",
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "path": "/",
        "root_path": "",
        "client": None,
        "server": None,
        "query_string": b"",
        "headers": [],
        "extensions": {},
    }


@pytest.fixture(params=[wsgi._WSGIMiddleware, a2wsgi.WSGIMiddleware])
def wsgi_middleware(request: pytest.FixtureRequest) -> Callable:
    return request.param


@pytest.mark.anyio
async def test_wsgi_get(wsgi_middleware: Callable) -> None:
    transport = httpx2.ASGITransport(wsgi_middleware(hello_world))
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/")
    assert response.status_code == 200
    assert response.text == "Hello World!\n"


@pytest.mark.anyio
async def test_wsgi_post(wsgi_middleware: Callable) -> None:
    transport = httpx2.ASGITransport(wsgi_middleware(echo_body))
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/", json={"example": 123})
    assert response.status_code == 200
    assert response.text == '{"example":123}'


@pytest.mark.anyio
async def test_wsgi_put_more_body(wsgi_middleware: Callable) -> None:
    async def generate_body() -> AsyncGenerator[bytes, None]:
        for _ in range(1024):
            yield b"123456789abcdef\n" * 64

    transport = httpx2.ASGITransport(wsgi_middleware(echo_body))
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.put("/", content=generate_body())
    assert response.status_code == 200
    assert response.text == "123456789abcdef\n" * 64 * 1024


@pytest.mark.anyio
async def test_wsgi_exception(wsgi_middleware: Callable) -> None:
    # Note that we're testing the WSGI app directly here.
    # The HTTP protocol implementations would catch this error and return 500.
    transport = httpx2.ASGITransport(wsgi_middleware(raise_exception))
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        with pytest.raises(RuntimeError):
            await client.get("/")


@pytest.mark.anyio
async def test_wsgi_exc_info(wsgi_middleware: Callable) -> None:
    app = wsgi_middleware(return_exc_info)
    transport = httpx2.ASGITransport(
        app=app,
        raise_app_exceptions=False,
    )
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/")
    assert response.status_code == 500
    assert response.text == "Internal Server Error"


@pytest.mark.anyio
async def test_wsgi_slow_consumer_applies_backpressure_without_truncating() -> None:
    chunks = [b"x" * 1024 for _ in range(64)]
    sent: list[ASGISendEvent] = []
    first_body_sent = asyncio.Event()
    release_sender = asyncio.Event()
    produced = 0

    def slow_app(environ: Environ, start_response: StartResponse) -> Iterator[bytes]:
        nonlocal produced
        start_response("200 OK", [("Content-Length", str(sum(map(len, chunks))))], None)
        for chunk in chunks:
            produced += 1
            yield chunk

    async def send(message: ASGISendEvent) -> None:
        sent.append(message)
        if message["type"] == "http.response.body" and not first_body_sent.is_set():
            first_body_sent.set()
            await release_sender.wait()

    message: HTTPRequestEvent = {"type": "http.request", "body": b"", "more_body": False}
    request_received = False

    async def receive() -> ASGIReceiveEvent:
        nonlocal request_received
        if not request_received:
            request_received = True
            return message
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        responder = wsgi.WSGIResponder(slow_app, executor, make_scope(), send_queue_size=2)
        task = asyncio.create_task(responder(receive, send))
        await asyncio.wait_for(first_body_sent.wait(), timeout=1)
        await asyncio.sleep(0.05)
        assert produced < len(chunks)
        assert len(responder.send_queue) <= responder.send_queue_size

        release_sender.set()
        await asyncio.wait_for(task, timeout=1)

    body_messages = [message for message in sent if message["type"] == "http.response.body"]
    assert [message["body"] for message in body_messages[:-1]] == chunks
    assert all(message["more_body"] is True for message in body_messages[:-1])
    assert body_messages[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


@pytest.mark.anyio
async def test_wsgi_disconnect_closes_iterator_and_drops_queued_chunks() -> None:
    disconnect = asyncio.Event()
    closed = threading.Event()
    produced = 0

    def infinite_app(environ: Environ, start_response: StartResponse) -> Iterator[bytes]:
        nonlocal produced
        try:
            start_response("200 OK", [], None)
            while True:
                produced += 1
                yield b"x" * 1024
        finally:
            closed.set()

    sent: list[ASGISendEvent] = []

    async def send(message: ASGISendEvent) -> None:
        sent.append(message)
        if message["type"] == "http.response.body":
            disconnect.set()
            await asyncio.Event().wait()

    message: HTTPRequestEvent = {"type": "http.request", "body": b"", "more_body": False}
    request_received = False

    async def receive() -> ASGIReceiveEvent:
        nonlocal request_received
        if not request_received:
            request_received = True
            return message
        await disconnect.wait()
        return {"type": "http.disconnect"}

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        responder = wsgi.WSGIResponder(infinite_app, executor, make_scope(), send_queue_size=2)
        await asyncio.wait_for(responder(receive, send), timeout=1)

    assert closed.is_set()
    assert produced > 1
    bodies_sent = sum(message["type"] == "http.response.body" for message in sent)
    assert bodies_sent < produced


def test_build_environ_encoding() -> None:
    scope: HTTPScope = {
        "asgi": {"version": "3.0", "spec_version": "2.0"},
        "scheme": "http",
        "raw_path": b"/\xe6\x96\x87%2Fall",
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "path": "/文/all",
        "root_path": "/文",
        "client": None,
        "server": None,
        "query_string": b"a=123&b=456",
        "headers": [(b"key", b"value1"), (b"key", b"value2")],
        "extensions": {},
    }
    message: HTTPRequestEvent = {
        "type": "http.request",
        "body": b"",
        "more_body": False,
    }
    environ = wsgi.build_environ(scope, message, io.BytesIO(b""))
    assert environ["SCRIPT_NAME"] == "/文".encode().decode("latin-1")
    assert environ["PATH_INFO"] == b"/all".decode("latin-1")
    assert environ["HTTP_KEY"] == "value1,value2"
