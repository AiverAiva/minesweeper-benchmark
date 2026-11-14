"""A stream that goes silent must not hang past the deadline or the idle timeout."""

import socket
import threading
import time

import pytest

from msbench import client


def _silent_server():
    """HTTP server that sends headers and one SSE line, then holds the socket open silently."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    stop = threading.Event()

    def serve():
        conn, _ = listener.accept()
        conn.recv(65536)
        conn.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
            b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"hm"}}]}\n\n'
        )
        stop.wait(10)
        conn.close()
        listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return f"http://127.0.0.1:{listener.getsockname()[1]}/v1/chat/completions", stop


def test_deadline_fires_on_silent_socket():
    url, stop = _silent_server()
    started = time.monotonic()
    status, raw, cut = client.stream_post(url, {}, {"x": 1}, timeout=30, deadline=1.0)
    stop.set()
    assert cut is True and status == 200
    assert "reasoning_content" in raw
    assert time.monotonic() - started < 5


def test_idle_timeout_raises_on_silent_socket():
    url, stop = _silent_server()
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        client.stream_post(url, {}, {"x": 1}, timeout=0.5, deadline=60)
    stop.set()
    assert time.monotonic() - started < 5
