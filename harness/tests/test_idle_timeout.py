"""Content-idle timeout: a stream that stays open but stops generating is retried."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from msbench.client import ContentIdleTimeout, complete_chat, stream_post

CALL = {"index": 0, "id": "c1", "function": {"name": "minesweeper_move", "arguments": json.dumps({"kind": "open", "row": 1, "col": 1})}}


def _chunk(delta, finish=None, usage=None):
    payload = {"choices": [{"delta": delta, "finish_reason": finish}]}
    if usage:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode()


def _serve(script):
    """Start a local SSE server; `script(wfile, n)` writes the body for request number n."""
    count = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            count["n"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                script(self.wfile, count["n"])
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, count


def _finish(wfile):
    wfile.write(_chunk({"tool_calls": [CALL]}))
    wfile.write(_chunk({}, "tool_calls", {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}))
    wfile.write(b"data: [DONE]\n\n")
    wfile.flush()


def _keepalive_forever(wfile, seconds=4.0):
    end = time.monotonic() + seconds
    wfile.write(_chunk({"reasoning_content": "start"}))
    wfile.flush()
    while time.monotonic() < end:
        wfile.write(b": keep-alive\n\n")
        wfile.write(_chunk({"content": ""}))
        wfile.flush()
        time.sleep(0.2)


def test_keepalive_bytes_without_tokens_hit_the_content_idle_timeout(tmp_path):
    server, _ = _serve(lambda wfile, n: _keepalive_forever(wfile))
    beat = tmp_path / "hb"
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    started = time.monotonic()
    with pytest.raises(ContentIdleTimeout):
        stream_post(url, {"Content-Type": "application/json"}, {}, timeout=1.0, deadline=60, idle_timeout=1.0, heartbeat=str(beat))
    assert time.monotonic() - started < 3.5
    now, last_token, chunks, size = beat.read_text().split()
    assert int(chunks) == 1 and int(size) > 0
    server.shutdown()


def test_slow_but_steady_tokens_are_never_cut():
    def slow(wfile, n):
        for _ in range(12):  # 3 s of tokens, each gap well under the idle window
            wfile.write(_chunk({"reasoning_content": "x"}))
            wfile.flush()
            time.sleep(0.25)
        _finish(wfile)

    server, _ = _serve(slow)
    status, raw, cut = stream_post(
        f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
        {"Content-Type": "application/json"},
        {},
        timeout=5.0,
        deadline=60,
        idle_timeout=1.0,
    )
    assert status == 200 and not cut and "[DONE]" in raw
    server.shutdown()


def test_idle_stream_is_retried_and_the_retry_is_scored():
    def script(wfile, n):
        if n == 1:
            _keepalive_forever(wfile, seconds=3.0)
        else:
            wfile.write(_chunk({"reasoning_content": "think"}))
            _finish(wfile)

    server, count = _serve(script)
    done = complete_chat(
        prompt="p",
        base=f"http://127.0.0.1:{server.server_address[1]}/v1",
        key="k",
        model="m",
        max_retries=2,
        timeout=5.0,
        deadline=60,
        idle_timeout=1.0,
        sleep=lambda s: None,
    )
    assert count["n"] == 2
    assert done.action == {"kind": "open", "at": {"row": 1, "col": 1}}
    assert "ContentIdleTimeout" in (done.attempts[0]["error"] or "")
    server.shutdown()


def test_a_box_clock_jump_closes_the_stream_at_once(monkeypatch):
    import msbench.client as client

    def silent_after_start(wfile, n):
        wfile.write(_chunk({"reasoning_content": "start"}))
        wfile.flush()
        time.sleep(6)

    server, _ = _serve(silent_after_start)
    monkeypatch.setattr(client._ResumeWatch, "INTERVAL_S", 0.1)
    real = client._ResumeWatch._offset
    started = time.monotonic()
    monkeypatch.setattr(
        client._ResumeWatch,
        "_offset",
        staticmethod(lambda: real() + (120 if time.monotonic() - started > 0.5 else 0)),
    )
    with pytest.raises(ConnectionResetError, match="clock jumped"):
        stream_post(
            f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
            {"Content-Type": "application/json"},
            {},
            timeout=5.0,
            deadline=60,
            idle_timeout=5.0,
        )
    assert time.monotonic() - started < 3
    server.shutdown()
