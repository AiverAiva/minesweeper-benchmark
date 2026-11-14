"""Prompt v1, board formats, request options, new labels, stall rule, and parallel runs."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from msbench.analysis import loop_stats, rescue_action
from msbench.client import Completion, build_body, complete_chat
from msbench.config import ConfigError, Settings, load_settings
from msbench.prompt import PREFIX, PROMPT_SHA256, prompt_config, render_prompt
from msbench.run import RunMeta, run_multi_step, run_one_step, run_paths
from msbench.score import LEGAL, classify_reply
from textbook import OPENING, TEXTBOOK

META = RunMeta(run_id="test", model="scripted", protocol="thinking", track="adhoc")


def reply(action=None, *, text="noted", finish="stop", deadline=False, reasoning=""):
    return Completion(
        text=text,
        action=action,
        reasoning=reasoning,
        finish_reason=finish,
        deadline=deadline,
        attempts=[{"attempt": 0, "http_status": 200, "latency_ms": 1.0, "finish_reason": finish,
                   "input_tokens": 8, "output_tokens": 3, "reasoning_tokens": 0, "total_tokens": 11}],
    )


# prompt -----------------------------------------------------------------


def test_v0_table_is_byte_for_byte_the_old_prompt():
    assert render_prompt(OPENING) == PREFIX + OPENING
    assert render_prompt(OPENING, "v0", "table") == PREFIX + OPENING
    assert prompt_config("v0", "table")["prompt_sha256"] == PROMPT_SHA256


def test_v1_table_has_rules_policy_and_column_numbers():
    text = render_prompt(OPENING, "v1", "table")
    assert "suspected" not in text
    assert "solved without guessing" in text
    assert "Act only on what you can prove" in text
    assert "flag a cell only when you have proved it is a mine" in text
    assert "You may reason step by step" in text
    assert "8 cells" in text and "chord" in text and "every cell without a mine" in text
    assert text.endswith("board:\n     123\nR01  #1.\nR02  #21\nR03  ###\n")


def test_coords_lists_every_cell_and_keeps_the_header():
    text = render_prompt(OPENING, "v1", "coords")
    assert "mines_total: 2\nflags_left: 2\n" in text
    body = text.split("board:\n", 1)[1].splitlines()
    assert body[0] == "(1,1): #"
    assert body[1] == "(1,2): 1"
    assert body[-1] == "(3,3): #"
    assert len(body) == 9


def test_wide_board_gets_tens_and_units_rows():
    wide = "status: playing\nmines_total: 1\nflags_left: 1\nrows: 1\ncols: 12\nboard:\nR01  ############\n"
    lines = render_prompt(wide, "v1", "table").split("board:\n", 1)[1].splitlines()
    assert lines[0] == "              " [:5] + "         111"
    assert lines[1] == "     123456789012"


def test_every_prompt_combination_has_its_own_hash():
    hashes = {prompt_config(v, f)["config_sha256"] for v in ("v0", "v1") for f in ("table", "coords")}
    assert len(hashes) == 4


def test_unknown_prompt_options_are_rejected(monkeypatch):
    monkeypatch.setenv("MS_ENV_FILE", "")
    with pytest.raises(ConfigError):
        load_settings(SimpleNamespace(prompt_version="v9"))
    with pytest.raises(ConfigError):
        load_settings(SimpleNamespace(board_format="ascii"))
    with pytest.raises(ConfigError):
        load_settings(SimpleNamespace(extra_body="[1]"))


def test_settings_defaults_cap_output_and_set_a_deadline(monkeypatch):
    for name in ("MS_MAX_TOKENS", "MS_DEADLINE", "MS_WORKERS", "MS_EXTRA_BODY", "MS_PROMPT_VERSION"):
        monkeypatch.delenv(name, raising=False)
    settings = load_settings(SimpleNamespace())
    assert settings.max_tokens == 131072
    assert settings.deadline == 2700
    assert settings.workers == 1
    assert settings.prompt_version == "v0"
    off = load_settings(SimpleNamespace(max_tokens=0, deadline=0))
    assert off.max_tokens is None and off.deadline is None


# client -----------------------------------------------------------------


def test_body_carries_cap_usage_and_extra_fields():
    body = build_body(prompt="p", model="m", temperature=0, max_tokens=131072,
                      extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    assert body["max_tokens"] == 131072
    assert body["stream_options"] == {"include_usage": True}
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "max_tokens" not in build_body(prompt="p", model="m", temperature=0)


def test_reasoning_field_and_finish_reason_are_kept():
    chunks = [
        {"choices": [{"delta": {"reasoning": "think "}}]},
        {"choices": [{"delta": {"reasoning": "more"}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}},
    ]
    raw = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    seen = {}

    def post(url, headers, body, timeout):
        seen.update(body)
        return 200, raw

    result = complete_chat(prompt="p", base="https://x/v1", key="k", model="m", max_tokens=99, post=post)
    assert seen["max_tokens"] == 99
    assert result.reasoning == "think more"
    assert result.finish_reason == "length"
    assert result.action is None
    assert result.attempts[-1]["output_tokens"] == 7


class _Slow(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for _ in range(40):
            chunk = {"choices": [{"delta": {"reasoning_content": "x "}}]}
            try:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            except OSError:
                return
            time.sleep(0.05)


def test_wall_clock_deadline_cuts_the_stream_and_keeps_the_partial_reply():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        started = time.monotonic()
        result = complete_chat(
            prompt="p", base=f"http://127.0.0.1:{server.server_address[1]}/v1", key="k", model="m",
            deadline=0.5, timeout=5, max_retries=0,
        )
        spent = time.monotonic() - started
    finally:
        server.shutdown()
    assert result.deadline is True
    assert result.transport_error is None
    assert result.finish_reason == "deadline"
    assert result.attempts[-1]["finish_reason"] == "deadline"
    assert 0 < len(result.reasoning) < 80
    assert spent < 1.8


# labels -----------------------------------------------------------------


def test_length_without_a_call_is_truncated_not_format(session):
    session.new_fixture(TEXTBOOK)
    assert classify_reply(session, None, finish_reason="length")["label"] == "truncated"
    session.new_fixture(TEXTBOOK)
    assert classify_reply(session, None, finish_reason="stop")["label"] == "format"
    session.new_fixture(TEXTBOOK)
    assert classify_reply(session, None, deadline=True)["label"] == "deadline"


def test_a_move_in_the_text_is_rescued_and_kept_out_of_the_score(session):
    session.new_fixture(TEXTBOOK)
    outcome = classify_reply(session, None, finish_reason="stop",
                             text='move: {"kind": "open", "row": 3, "col": 1}')
    assert outcome["label"] == "rescued"
    assert outcome["rescued_label"] == "supported"
    assert outcome["status_after"] == "won"
    assert "rescued" not in LEGAL


def test_two_different_moves_in_text_are_not_rescued():
    assert rescue_action('{"kind":"open","row":1,"col":1} or {"kind":"open","row":2,"col":1}') is None
    assert rescue_action('{"kind":"open","row":1,"col":1} again {"kind":"open","row":1,"col":1}') == {
        "kind": "open", "at": {"row": 1, "col": 1}}


def test_flag_on_a_proven_safe_cell_is_misflag(session):
    session.new_fixture(TEXTBOOK)
    outcome = classify_reply(session, {"kind": "flag", "at": {"row": 3, "col": 1}})
    assert outcome["label"] == "misflag"
    assert "misflag" in LEGAL


def test_loop_detector_flags_repetition_only():
    assert loop_stats("short")["loop"] is False
    varied = " ".join(f"cell R{i % 9}C{i % 7} has value {i * 37 % 11} so sum {i}" for i in range(400))
    assert loop_stats(varied)["loop"] is False
    assert loop_stats(varied[:3000] + " T?" * 2000)["loop"] is True


# multi-step stall ---------------------------------------------------------


def test_flag_unflag_oscillation_stops_as_a_stall(session):
    flag = {"kind": "flag", "at": {"row": 3, "col": 1}}
    records = run_multi_step(session, TEXTBOOK, "textbook", META, lambda _p: reply(flag))
    # Unflagging a proven-safe cell is itself a forced move.
    assert [r["label"] for r in records] == ["misflag", "supported", "misflag", "supported"]
    assert [r["stop_reason"] for r in records] == [None, None, None, "stall"]


# parallel ---------------------------------------------------------------


def _settings(binary, workers):
    return Settings(base="", model="scripted", protocol="thinking", temperature=0, max_retries=0,
                    samples=1, timeout=5, track="t", binary=str(binary), workers=workers,
                    prompt_version="v1", board_format="table")


def test_parallel_one_step_writes_the_serial_order(tmp_path, engine_binary, five_by_five):
    paths = []
    for name, fixture in (("five", five_by_five), ("textbook", TEXTBOOK)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(fixture), encoding="utf-8")
        paths.append(path)

    def complete(prompt):
        time.sleep(0.01 * (hash(prompt) % 5))
        return reply({"kind": "open", "at": {"row": 1, "col": 1}})

    serial, _ = run_paths(paths, mode="one_step", settings=_settings(engine_binary, 1),
                          out=tmp_path / "serial.jsonl", complete=complete)
    parallel, out = run_paths(paths, mode="one_step", settings=_settings(engine_binary, 4),
                              out=tmp_path / "parallel.jsonl", complete=complete)
    key = lambda rs: [(r["item_id"], r["label"]) for r in rs]
    assert key(parallel) == key(serial)
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert key(written) == key(serial)
    assert not (tmp_path / "parallel.partial.jsonl").exists()
    meta = json.loads((tmp_path / "parallel.meta.json").read_text())
    assert meta["max_tokens"] == 131072
    assert meta["prompt"]["prompt_version"] == "v1"
    assert written[0]["prompt_version"] == "v1" and written[0]["board_format"] == "table"
    assert written[0]["prompt_config_sha256"] == meta["prompt"]["config_sha256"]


def test_parallel_multi_step_keeps_episode_order(tmp_path, engine_binary, five_by_five):
    paths = []
    for name, fixture in (("a", TEXTBOOK), ("b", five_by_five), ("c", TEXTBOOK)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(fixture), encoding="utf-8")
        paths.append(path)
    records, _ = run_paths(paths, mode="multi_step", settings=_settings(engine_binary, 3),
                           out=tmp_path / "m.jsonl",
                           complete=lambda _p: reply({"kind": "open", "at": {"row": 3, "col": 1}}))
    fixtures = [r["fixture"] for r in records]
    assert fixtures == sorted(fixtures)
