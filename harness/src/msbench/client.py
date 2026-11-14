"""OpenAI-compatible chat completions over SSE.

The API key is read by the caller from MS_API_KEY and passed in. It is not
written into attempt logs. Format failures are model output: this client does
not retry them. Timeouts, connection errors, 429, and 5xx are retried.

Requests stream (`stream: true`) so long generations keep bytes flowing and
stay under proxy read timeouts. Chunks are reassembled into one text, one
reasoning string, and the tool calls before scoring. A plain JSON body is
still accepted in case a gateway ignores the stream flag.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

USER_AGENT = "msbench/0.1.0"

MOVE_TOOL_NAME = "minesweeper_move"

MOVE_TOOL = {
    "type": "function",
    "function": {
        "name": MOVE_TOOL_NAME,
        "description": "Play one minesweeper move. Call exactly once per turn.",
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["open", "flag", "chord"]},
                "row": {"type": "integer", "minimum": 1},
                "col": {"type": "integer", "minimum": 1},
            },
            "required": ["kind", "row", "col"],
            "additionalProperties": False,
        },
    },
}

TOOL_CHOICE = {"type": "function", "function": {"name": MOVE_TOOL_NAME}}


class FatalApiError(RuntimeError):
    def __init__(self, status: int, detail: str, attempts: list[dict]):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail
        self.attempts = attempts


@dataclass
class Completion:
    text: str
    attempts: list[dict] = field(default_factory=list)
    transport_error: str | None = None
    action: dict | None = None
    reasoning: str = ""
    finish_reason: str | None = None
    deadline: bool = False


def chat_url(base: str) -> str:
    root = base.strip().rstrip("/")
    suffix = "/chat/completions"
    if root.endswith(suffix):
        return root
    return root + suffix


def backoff_seconds(retry_number: int) -> float:
    return float(min(2 ** (retry_number - 1), 8))


def _announce(report, index: int, max_retries: int, message: str) -> None:
    """Narrate a failed attempt that will be retried after backoff."""
    if report is None or index >= max_retries:
        return
    wait = backoff_seconds(index + 1)
    report(f"api attempt {index + 1} failed: {clip(message, 160)}; retrying in {wait:.0f}s")


def complete_chat(
    *,
    prompt: str,
    base: str,
    key: str,
    model: str,
    temperature: float = 0,
    max_retries: int = 2,
    timeout: float = 120,
    max_tokens: int | None = None,
    deadline: float | None = None,
    idle_timeout: float | None = None,
    extra_body: dict | None = None,
    include_usage: bool = True,
    post=None,
    sleep=None,
    report=None,
) -> Completion:
    """Send one completion. `report` narrates every retry to the caller.

    `max_tokens` caps output (reasoning included on most servers). `deadline` is a
    wall-clock limit in seconds for one attempt: the stream is cut there, the
    partial reply is kept, and the completion is marked `deadline` (not retried).
    `idle_timeout` aborts (and retries) an attempt whose stream delivers no new tokens
    for that many seconds, even if the socket still carries keep-alive bytes.
    `extra_body` is merged into the request last, for provider switches.
    """
    sender = urllib_post if post is None else post
    pause = time.sleep if sleep is None else sleep
    url = chat_url(base)
    body = build_body(
        prompt=prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
        include_usage=include_usage,
    )
    attempts: list[dict] = []
    last_error = "transport"
    for index in range(max_retries + 1):
        if index:
            pause(backoff_seconds(index))
        started = time.perf_counter()
        cut = False
        # Built per attempt so a session token refreshed on disk (MS_GROK_AUTH_JSON) is picked up.
        headers = request_headers(key)
        try:
            if post is None:
                status, raw, cut = stream_post(
                    url,
                    headers,
                    body,
                    timeout,
                    deadline,
                    idle_timeout=idle_timeout,
                    heartbeat=os.environ.get("MS_HEARTBEAT") or None,
                )
            else:
                status, raw = sender(url, headers, body, timeout)
        except Exception as error:
            message = clip(f"{type(error).__name__}: {error}")
            attempts.append(_attempt(index, latency_ms=_elapsed(started), error=message))
            last_error = message
            _announce(report, index, max_retries, message)
            continue
        latency_ms = _elapsed(started)
        if status != 200:
            message = clip(f"http {status}: {raw}")
            attempts.append(
                _attempt(index, http_status=status, latency_ms=latency_ms, error=message)
            )
            if status == 429 or status >= 500:
                last_error = message
                _announce(report, index, max_retries, message)
                continue
            raise FatalApiError(status, message, attempts)
        parsed = _parse_success(raw)
        if cut:
            if parsed is None:
                parsed = ("", "", None, None, None, None, None, None)
            text, reasoning, action, _finish, input_tokens, output_tokens, reasoning_tokens, total_tokens = parsed
            attempts.append(
                _attempt(
                    index,
                    http_status=status,
                    latency_ms=latency_ms,
                    finish_reason="deadline",
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    reasoning_tokens=reasoning_tokens,
                    total_tokens=total_tokens,
                    error=f"wall-clock deadline {deadline}s",
                )
            )
            return Completion(
                text=text,
                attempts=attempts,
                transport_error=None,
                action=None,
                reasoning=reasoning,
                finish_reason="deadline",
                deadline=True,
            )
        if parsed is None:
            message = clip(f"unreadable response: {raw}")
            attempts.append(
                _attempt(index, http_status=status, latency_ms=latency_ms, error=message)
            )
            last_error = message
            _announce(report, index, max_retries, message)
            continue
        text, reasoning, action, finish_reason, input_tokens, output_tokens, reasoning_tokens, total_tokens = parsed
        if post is None and finish_reason is None and output_tokens is None:
            # The stream closed with no finish_reason and no usage chunk: the server
            # dropped the connection mid-generation. Retry instead of scoring a cut reply.
            message = f"stream ended early (no finish_reason, {len(reasoning)} reasoning chars)"
            attempts.append(
                _attempt(index, http_status=status, latency_ms=latency_ms, error=message)
            )
            last_error = message
            _announce(report, index, max_retries, message)
            continue
        attempts.append(
            _attempt(
                index,
                http_status=status,
                latency_ms=latency_ms,
                finish_reason=finish_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                total_tokens=total_tokens,
            )
        )
        return Completion(
            text=text,
            attempts=attempts,
            transport_error=None,
            action=action,
            reasoning=reasoning,
            finish_reason=finish_reason,
        )
    return Completion(text="", attempts=attempts, transport_error=last_error)


def request_headers(key: str) -> dict:
    """Auth + content headers for one request.

    Opt-in extras (unset = unchanged behaviour for every other run):
    MS_GROK_AUTH_JSON  path to a Grok CLI auth.json; its session token replaces `key`
                       and is re-read on every attempt (the CLI refreshes it on disk).
    MS_EXTRA_HEADERS   JSON object of extra request headers (e.g. Grok cli-chat-proxy
                       routing/version headers). Never put secrets here.
    """
    auth_json = os.environ.get("MS_GROK_AUTH_JSON")
    if auth_json:
        key = _grok_session_token(auth_json) or ""  # never fall back to another provider key
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    extra = os.environ.get("MS_EXTRA_HEADERS")
    if extra:
        headers.update({str(k): str(v) for k, v in json.loads(extra).items()})
    return headers


def _grok_session_token(path: str) -> str | None:
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    for entry in data.values() if isinstance(data, dict) else []:
        if isinstance(entry, dict) and entry.get("key"):
            return str(entry["key"])
    return None


def build_body(
    *,
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int | None = None,
    extra_body: dict | None = None,
    include_usage: bool = True,
) -> dict:
    # Streaming keeps bytes flowing on long generations; proxies time out idle waits.
    # Without stream_options.include_usage some servers (vLLM behind LiteLLM) send no usage.
    body = {
        "model": model,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [MOVE_TOOL],
        "tool_choice": TOOL_CHOICE,
        "stream": True,
    }
    if include_usage:
        body["stream_options"] = {"include_usage": True}
    if max_tokens:
        body["max_tokens"] = int(max_tokens)
    if extra_body:
        body.update(extra_body)
    return body


class ContentIdleTimeout(TimeoutError):
    """The stream stayed open but carried no new reasoning, content, or tool tokens."""


def stream_post(
    url: str,
    headers: dict,
    body: dict,
    timeout: float,
    deadline: float | None,
    idle_timeout: float | None = None,
    heartbeat: str | None = None,
) -> tuple[int, str, bool]:
    """POST and read the SSE body line by line. Returns (status, text, deadline_hit).

    `timeout` is the idle-read timeout: a read that gets no bytes for that long raises
    (and the caller retries). `idle_timeout` is the content-idle timeout: bytes that
    carry no new tokens (keep-alive comments, empty deltas, trickles) do not count, so
    a stream that stays open but stops generating raises `ContentIdleTimeout` (retried).
    `deadline` bounds the whole attempt, even on a silent socket. `heartbeat` is a file
    rewritten every few seconds with progress so an outside watchdog can tell slow from
    stuck. Only whole lines are kept, so a cut stream still parses.
    """
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    started = time.monotonic()
    beat = _Heartbeat(heartbeat)
    beat.write(force=True)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace"), False
    lines: list[bytes] = []
    cut = False
    sock = _response_socket(response)
    last_progress = time.monotonic()
    resume = _ResumeWatch(sock)
    try:
        with response:
            while True:
                now = time.monotonic()
                limit = timeout
                if deadline is not None:
                    remaining = deadline - (now - started)
                    if remaining <= 0:
                        cut = True
                        break
                    limit = min(limit, remaining)
                if idle_timeout is not None:
                    idle_left = idle_timeout - (now - last_progress)
                    if idle_left <= 0:
                        raise ContentIdleTimeout(f"no new tokens for {idle_timeout:.0f}s")
                    limit = min(limit, idle_left)
                # Clamp each read to the nearest limit so a silent socket cannot outlive the
                # deadline or the content-idle window; `timeout` stays the plain idle-read limit.
                if sock is not None:
                    sock.settimeout(max(0.05, limit))
                try:
                    line = response.readline()
                except TimeoutError:
                    now = time.monotonic()
                    if deadline is not None and now - started >= deadline - 0.1:
                        cut = True
                        break
                    if idle_timeout is not None and now - last_progress >= idle_timeout - 0.1:
                        raise ContentIdleTimeout(f"no new tokens for {idle_timeout:.0f}s") from None
                    raise
                if not line:
                    break
                beat.bytes += len(line)
                if _carries_tokens(line):
                    last_progress = time.monotonic()
                    beat.chunks += 1
                    beat.last_progress = time.time()
                beat.write()
                if not line.endswith(b"\n"):
                    lines.append(line + b"\n")
                    break
                lines.append(line)
    except Exception:
        if resume.jump is not None:
            raise ConnectionResetError(
                f"box clock jumped {resume.jump:.0f}s (VM paused/restored); stream presumed dead"
            ) from None
        raise
    finally:
        resume.stop()
        beat.write(force=True)
    if resume.jump is not None:
        raise ConnectionResetError(
            f"box clock jumped {resume.jump:.0f}s (VM paused/restored); stream presumed dead"
        )
    return response.status, b"".join(lines).decode("utf-8", "replace"), cut


class _ResumeWatch:
    """Close the stream when the box was paused (wall clock jumps against the monotonic one).

    A paused or restored VM keeps the socket object but the server side is gone, so the
    read would otherwise sit out the full read timeout in silence. Shutting the socket
    down makes the read return at once and the caller retries.
    """

    THRESHOLD_S = float(os.environ.get("MS_RESUME_JUMP_S", "20"))
    INTERVAL_S = 2.0

    def __init__(self, sock):
        self.sock = sock
        self.jump: float | None = None
        self._done = threading.Event()
        self._thread = None
        if sock is not None and self.THRESHOLD_S > 0:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    @staticmethod
    def _offset() -> float:
        return time.time() - time.monotonic()

    def _run(self) -> None:
        base = self._offset()
        while not self._done.wait(self.INTERVAL_S):
            drift = self._offset() - base
            if abs(drift) >= self.THRESHOLD_S:
                self.jump = drift
                try:
                    # The plain socket call: SSLSocket.shutdown would also drop the TLS
                    # object under the reading thread.
                    socket.socket.shutdown(self.sock, socket.SHUT_RDWR)
                except OSError:
                    pass
                return
            base = self._offset() if abs(drift) < 1 else base

    def stop(self) -> None:
        self._done.set()


class _Heartbeat:
    """Progress side file: `<now> <last_token_epoch> <token_chunks> <bytes>` (epoch seconds)."""

    def __init__(self, path: str | None):
        self.path = path
        self.bytes = 0
        self.chunks = 0
        self.last_progress = time.time()
        self._written = 0.0

    def write(self, force: bool = False) -> None:
        if not self.path:
            return
        now = time.time()
        if not force and now - self._written < 5:
            return
        self._written = now
        try:
            with open(self.path, "w", encoding="utf-8") as handle:
                handle.write(f"{now:.0f} {self.last_progress:.0f} {self.chunks} {self.bytes}\n")
        except OSError:
            pass


def _carries_tokens(line: bytes) -> bool:
    """True when an SSE line delivers new generated text, tool arguments, or the end."""
    stripped = line.strip()
    if not stripped.startswith(b"data:"):
        return False
    data = stripped[5:].strip()
    if data == b"[DONE]":
        return True
    try:
        payload = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return True  # unparseable payloads are scored later; do not mask them as idle
    if not isinstance(payload, dict):
        return True
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return isinstance(payload.get("usage"), dict)
    choice = choices[0]
    if choice.get("finish_reason"):
        return True
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return False
    for name in ("content", "reasoning_content", "reasoning"):
        value = delta.get(name)
        if isinstance(value, str) and value:
            return True
        if isinstance(value, list) and value:
            return True
    return bool(delta.get("tool_calls"))


def _response_socket(response):
    """The socket under an http.client response, or None if the layout is unknown."""
    raw = getattr(getattr(response, "fp", None), "raw", None)
    sock = getattr(raw, "_sock", None)
    return sock if hasattr(sock, "settimeout") else None


def urllib_post(url: str, headers: dict, body: dict, timeout: float) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def _parse_success(
    raw: str,
) -> tuple[str, str, dict | None, str | None, int | None, int | None, int | None, int | None] | None:
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("choices"), list):
        return _parse_message_payload(payload)
    return _parse_sse(raw)


def _parse_message_payload(
    payload: dict,
) -> tuple[str, str, dict | None, str | None, int | None, int | None, int | None, int | None] | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return None
    text = message_text(message)
    reasoning = reasoning_text(message)
    if text is None or reasoning is None:
        return None
    finish_reason = choices[0].get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        finish_reason = str(finish_reason)
    input_tokens, output_tokens, reasoning_tokens, total_tokens = usage_tokens(payload)
    return (
        text,
        reasoning,
        parse_tool_call(message),
        finish_reason,
        input_tokens,
        output_tokens,
        reasoning_tokens,
        total_tokens,
    )


def _parse_sse(
    raw: str,
) -> tuple[str, str, dict | None, str | None, int | None, int | None, int | None, int | None] | None:
    """Reassemble an SSE stream into one completion. Keep-alive comments are ignored."""
    texts: list[str] = []
    thoughts: list[str] = []
    calls: dict[int, dict] = {}
    finish_reason: str | None = None
    usage: dict | None = None
    saw_chunk = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if not stripped.startswith("data:"):
            continue
        data = stripped[5:].strip()
        if data == "[DONE]":
            break
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        if isinstance(payload.get("usage"), dict):
            usage = payload["usage"]
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            return None
        finished = choice.get("finish_reason")
        if isinstance(finished, str):
            finish_reason = finished
        delta = choice.get("delta")
        if delta is None:
            continue
        if not isinstance(delta, dict):
            return None
        saw_chunk = True
        content = as_text(delta.get("content"))
        thought = as_text(delta.get("reasoning_content"))
        if thought == "" and isinstance(delta.get("reasoning"), (str, list)):
            thought = as_text(delta.get("reasoning"))
        if content is None or thought is None:
            return None
        texts.append(content)
        thoughts.append(thought)
        pending = delta.get("tool_calls")
        if pending is None:
            continue
        if not isinstance(pending, list):
            return None
        for item in pending:
            if not isinstance(item, dict):
                return None
            try:
                index = int(item.get("index", 0))
            except (TypeError, ValueError):
                return None
            slot = calls.setdefault(index, {"id": None, "name": None, "args": []})
            if isinstance(item.get("id"), str):
                slot["id"] = slot["id"] or item["id"]
            func = item.get("function")
            if func is None:
                continue
            if not isinstance(func, dict):
                return None
            name = func.get("name")
            if isinstance(name, str) and name:
                slot["name"] = slot["name"] or name
            args = func.get("arguments")
            if isinstance(args, str):
                slot["args"].append(args)
            elif isinstance(args, dict):
                slot["args"].append(json.dumps(args))
            elif args is not None:
                return None
    if not saw_chunk and finish_reason is None and usage is None:
        return None
    message = {
        "tool_calls": [
            {
                "id": slot["id"],
                "type": "function",
                "function": {
                    "name": slot["name"],
                    "arguments": "".join(slot["args"]),
                },
            }
            for _, slot in sorted(calls.items())
        ]
    }
    if isinstance(usage, dict):
        input_tokens, output_tokens, reasoning_tokens, total_tokens = usage_tokens(
            {"usage": usage}
        )
    else:
        input_tokens, output_tokens, reasoning_tokens, total_tokens = None, None, None, None
    return (
        "".join(texts),
        "".join(thoughts),
        parse_tool_call(message),
        finish_reason,
        input_tokens,
        output_tokens,
        reasoning_tokens,
        total_tokens,
    )


def parse_tool_call(message: dict) -> dict | None:
    """Return the single minesweeper_move call, or None when it is not exactly one."""
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        return None
    call = calls[0]
    if not isinstance(call, dict):
        return None
    func = call.get("function")
    if not isinstance(func, dict) or func.get("name") != MOVE_TOOL_NAME:
        return None
    args = func.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    kind = args.get("kind")
    row = args.get("row")
    col = args.get("col")
    if kind not in ("open", "flag", "chord"):
        return None
    if isinstance(row, bool) or isinstance(col, bool):
        return None
    if not isinstance(row, int) or not isinstance(col, int):
        return None
    if row < 1 or col < 1:
        return None
    return {"kind": kind, "at": {"row": row, "col": col}}


def message_text(message: dict) -> str | None:
    return as_text(message.get("content"))


def reasoning_text(message: dict) -> str | None:
    """reasoning_content (vLLM, DeepSeek) or reasoning (OpenRouter, newer vLLM)."""
    found = as_text(message.get("reasoning_content"))
    if found == "":
        other = message.get("reasoning")
        if isinstance(other, (str, list)):
            return as_text(other)
    return found


def as_text(value) -> str | None:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                return None
        return "".join(parts)
    return None


def usage_tokens(payload: dict) -> tuple[int | None, int | None, int | None, int | None]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None, None, None, None
    details = usage.get("completion_tokens_details")
    reasoning = None
    if isinstance(details, dict) and "reasoning_tokens" in details:
        reasoning = _optional_int(details.get("reasoning_tokens"))
    prompt = _optional_int(usage.get("prompt_tokens"))
    completion = _optional_int(usage.get("completion_tokens"))
    total = _optional_int(usage.get("total_tokens"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return prompt, completion, reasoning, total


def _optional_int(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _attempt(
    index: int,
    *,
    http_status: int | None = None,
    latency_ms: float | None = None,
    finish_reason: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    total_tokens: int | None = None,
    error: str | None = None,
) -> dict:
    return {
        "attempt": index,
        "http_status": http_status,
        "latency_ms": latency_ms,
        "finish_reason": finish_reason,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "error": error,
    }


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def clip(text: str, limit: int = 500) -> str:
    if len(text) <= limit:
        return text
    return text[:limit]
