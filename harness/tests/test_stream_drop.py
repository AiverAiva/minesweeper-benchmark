"""A stream the server closes mid-generation is retried, not scored as a format error."""

import json

from msbench import client


def _sse(chunks):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)


DROPPED = _sse([{"choices": [{"index": 0, "delta": {"reasoning_content": "thinking..."}}]}])
DONE = _sse(
    [
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c", "type": "function",
            "function": {"name": "minesweeper_move", "arguments": "{\"kind\":\"open\",\"row\":1,\"col\":1}"}}]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}},
    ]
) + "data: [DONE]\n\n"


def test_dropped_stream_is_retried(monkeypatch):
    replies = [DROPPED, DONE]
    monkeypatch.setattr(client, "stream_post", lambda *a, **k: (200, replies.pop(0), False))
    out = client.complete_chat(prompt="p", base="http://x/v1", key="k", model="m",
                               max_retries=2, sleep=lambda s: None)
    assert out.transport_error is None
    assert out.action is not None and out.finish_reason == "tool_calls"
    assert "stream ended early" in out.attempts[0]["error"]
    assert len(out.attempts) == 2


def test_dropped_stream_every_time_is_transport(monkeypatch):
    monkeypatch.setattr(client, "stream_post", lambda *a, **k: (200, DROPPED, False))
    out = client.complete_chat(prompt="p", base="http://x/v1", key="k", model="m",
                               max_retries=1, sleep=lambda s: None)
    assert out.transport_error and "stream ended early" in out.transport_error
