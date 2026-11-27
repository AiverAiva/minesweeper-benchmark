"""One-step snapshots along the gold path, and multi-step play until the game ends."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from msbench import __version__
from msbench.analysis import loop_stats
from msbench.client import USER_AGENT, Completion, clip, complete_chat, request_headers
from msbench.config import ConfigError, Settings, api_key, require_api
from msbench.engine import EngineError, EngineSession, repo_root
from msbench.progress import describe_action, duration, log
from msbench.prompt import prompt_config, render_prompt
from msbench.score import LABELS, LEGAL, GoldError, classify_reply, hidden_count, prefetch, replay_gold


@dataclass
class RunMeta:
    run_id: str
    model: str
    protocol: str
    track: str
    samples: int = 1
    temperature: float = 0
    prompt_version: str = "v0"
    board_format: str = "table"
    max_tokens: int | None = None
    deadline: float | None = None
    extra_body: dict = field(default_factory=dict)
    git_sha: str | None = None
    workers: int = 1


def new_run_id() -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def meta_from_settings(settings: Settings, run_id: str | None = None) -> RunMeta:
    return RunMeta(
        run_id=run_id or new_run_id(),
        model=settings.model,
        protocol=settings.protocol,
        track=settings.track,
        samples=settings.samples,
        temperature=settings.temperature,
        prompt_version=settings.prompt_version,
        board_format=settings.board_format,
        max_tokens=settings.max_tokens,
        deadline=settings.deadline,
        extra_body=dict(settings.extra_body),
        git_sha=git_sha(),
        workers=settings.workers,
    )


def git_sha() -> str | None:
    """HEAD of the repo, with -dirty when tracked files differ."""
    try:
        root = repo_root()
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        if not head:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError, EngineError):
        return None


def served_models(settings: Settings, key: str) -> object:
    """GET {base}/models once for the run metadata. Failures are recorded, not raised."""
    if not settings.base:
        return None
    request = urllib.request.Request(
        settings.base.rstrip("/") + "/models",
        headers={k: v for k, v in request_headers(key).items() if k != "Content-Type"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except Exception as error:  # noqa: BLE001 - metadata only
        return {"error": clip(f"{type(error).__name__}: {error}", 200)}


def run_metadata(meta: RunMeta, settings: Settings, mode: str, paths: list[Path], models: object) -> dict:
    config = prompt_config(meta.prompt_version, meta.board_format)
    fixtures = []
    for path in paths:
        try:
            fixture = load_fixture(path)
        except (OSError, json.JSONDecodeError):
            fixture = {}
        fixtures.append(
            {
                "path": str(path),
                "seed": fixture.get("seed"),
                "rows": fixture.get("rows"),
                "cols": fixture.get("cols"),
                "mines_total": fixture.get("mines_total"),
                "oracle_version": fixture.get("oracle_version"),
                "gold_steps": len(fixture.get("gold") or []),
            }
        )
    return {
        "schema": "msbench-run-meta/1",
        "harness_version": __version__,
        "mode": mode,
        "run": asdict(meta),
        "base": settings.base,
        "served_models": models,
        "sampling": {"temperature": meta.temperature, "samples": meta.samples},
        "max_tokens": meta.max_tokens,
        "deadline_s": meta.deadline,
        "timeout_s": settings.timeout,
        "idle_timeout_s": settings.idle_timeout,
        "max_retries": settings.max_retries,
        "extra_body": meta.extra_body,
        "stream_options": {"include_usage": True},
        "prompt": config,
        "git_sha": meta.git_sha,
        "fixtures": fixtures,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def load_fixture(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def default_log_path(mode: str, run_id: str) -> Path:
    return repo_root() / "runs" / f"{run_id}-{mode}.jsonl"


# Consecutive steps without board progress before a multi-step episode stops.
# Guesses and rejected moves are recorded and play continues; only a stuck
# board (temp 0 repeats the same reply forever) needs this backstop.
STALL_LIMIT = 3

# Games that already ended. Stall (format/illegal/lucky with no board
# progress) is a harness backstop, not a terminal position.
_TERMINAL_STOPS = frozenset(("mine", "cleared", "step_cap"))


def check_gold(paths: list[Path], binary: str | None = None) -> None:
    with EngineSession(binary) as session:
        for path in paths:
            fixture = load_fixture(path)
            replay_gold(session, fixture)
            print(f"ok {path}  gold_steps={len(fixture['gold'])}  max_tier={fixture['max_tier']}")


def run_paths(
    paths: list[Path],
    *,
    mode: str,
    settings: Settings,
    out: Path | None = None,
    complete=None,
    step_cap: int | None = None,
) -> tuple[list[dict], Path]:
    if mode == "multi_step" and settings.samples != 1:
        raise ConfigError("multi_step plays each position once; keep MS_SAMPLES at 1")
    if mode not in ("one_step", "multi_step"):
        raise ConfigError(f"unknown mode {mode}")
    key = api_key()
    live = complete is None
    if live:
        require_api(settings, key)
        complete = _http_complete(settings, key)
    meta = meta_from_settings(settings)
    destination = out or default_log_path(mode, meta.run_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = run_metadata(meta, settings, mode, paths, served_models(settings, key) if live else None)
    meta_path = destination.with_name(destination.stem + ".meta.json")
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    records: list[dict] = []
    handle = None
    failed = False
    started = time.monotonic()
    log(
        f"run {meta.run_id} start: mode={mode} model={meta.model} protocol={meta.protocol} "
        f"prompt={meta.prompt_version}/{meta.board_format} max_tokens={meta.max_tokens} "
        f"deadline={meta.deadline} track={meta.track} temperature={meta.temperature} "
        f"samples={meta.samples} workers={meta.workers} fixtures={len(paths)}"
    )
    log(f"streaming records to {destination} (metadata {meta_path.name})")

    def emit(record: dict) -> None:
        nonlocal handle
        if handle is None:
            handle = destination.open("w", encoding="utf-8", newline="\n")
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()

    try:
        if settings.workers <= 1:
            with EngineSession(settings.binary) as session:
                log(f"engine session started: {session.binary}")
                for index, path in enumerate(paths, start=1):
                    fixture = load_fixture(path)
                    _log_fixture(index, len(paths), path, fixture, mode)
                    records.extend(
                        run_fixture(
                            session,
                            fixture,
                            path.stem,
                            mode,
                            meta,
                            complete,
                            step_cap=step_cap,
                            on_record=emit,
                        )
                    )
        else:
            records.extend(
                _run_parallel(
                    paths,
                    mode=mode,
                    meta=meta,
                    complete=complete,
                    settings=settings,
                    step_cap=step_cap,
                    emit=emit,
                    partial=destination.with_name(destination.stem + ".partial.jsonl"),
                )
            )
    except Exception:
        failed = True
        raise
    finally:
        if handle is not None:
            handle.close()
        spent = duration(time.monotonic() - started)
        if failed:
            log(f"run aborted after {spent}: {len(records)} records in {destination}")
        else:
            log(f"run done in {spent}: {len(records)} records -> {destination}")
    return records, destination


def _log_fixture(index: int, total: int, path: Path, fixture: dict, mode: str) -> None:
    header = (
        f"fixture {index}/{total} {path.stem}: seed={fixture.get('seed')} "
        f"{fixture.get('rows')}x{fixture.get('cols')} {fixture.get('mines_total')} mines "
        f"bbbv={fixture.get('bbbv')}"
    )
    if mode == "one_step":
        header += f" gold_steps={len(fixture.get('gold') or [])}"
    log(header)


def _run_parallel(
    paths: list[Path],
    *,
    mode: str,
    meta: RunMeta,
    complete,
    settings: Settings,
    step_cap: int | None,
    emit: Callable[[dict], None],
    partial: Path,
) -> list[dict]:
    """Run units on `settings.workers` threads, one engine session per thread.

    One-step units are single (position, sample) items; multi-step units are whole
    episodes. Records reach `emit` in the same order a serial run writes them; a
    unit that finishes early waits in memory. Every record is also appended to
    `partial` the moment it is scored, so a crash loses nothing; the file is
    removed when the run finishes.
    """
    fixtures = [(path, load_fixture(path)) for path in paths]
    units: list[tuple] = []
    for index, (path, fixture) in enumerate(fixtures, start=1):
        _log_fixture(index, len(fixtures), path, fixture, mode)
        if mode == "one_step":
            gold = fixture.get("gold") or []
            if not gold:
                raise GoldError("fixture has no gold steps; one_step needs them for snapshots")
            for step in range(len(gold)):
                for sample in range(meta.samples):
                    units.append(("one", path, fixture, step, sample))
        else:
            units.append(("multi", path, fixture, None, None))
    local = threading.local()
    sessions: list[EngineSession] = []
    lock = threading.Lock()
    done: dict[int, list[dict]] = {}
    next_flush = 0
    partial_handle = partial.open("w", encoding="utf-8", newline="\n")

    def session() -> EngineSession:
        engine = getattr(local, "engine", None)
        if engine is None:
            engine = EngineSession(settings.binary).__enter__()
            local.engine = engine
            with lock:
                sessions.append(engine)
        return engine

    def scratch(record: dict) -> None:
        with lock:
            partial_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            partial_handle.flush()

    def work(position: int) -> None:
        nonlocal next_flush
        kind, path, fixture, step, sample = units[position]
        engine = session()
        if kind == "one":
            produced = [
                one_step_item(engine, fixture, path.stem, meta, complete, step, sample)
            ]
            scratch(produced[0])
        else:
            produced = run_multi_step(
                engine, fixture, path.stem, meta, complete, step_cap=step_cap, on_record=scratch
            )
        with lock:
            done[position] = produced
            while next_flush in done:
                for record in done[next_flush]:
                    emit(record)
                next_flush += 1

    collected: list[dict] = []
    try:
        with ThreadPoolExecutor(max_workers=settings.workers) as pool:
            futures = [pool.submit(work, position) for position in range(len(units))]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    finally:
        partial_handle.close()
        for engine in sessions:
            engine.close()
    for position in range(len(units)):
        collected.extend(done.get(position, []))
    if len(done) == len(units):
        partial.unlink(missing_ok=True)
    return collected


def run_fixture(
    session: EngineSession,
    fixture: dict,
    fixture_name: str,
    mode: str,
    meta: RunMeta,
    complete,
    *,
    step_cap: int | None = None,
    on_record: Callable[[dict], None] | None = None,
) -> list[dict]:
    if mode == "one_step":
        return run_one_step(session, fixture, fixture_name, meta, complete, on_record=on_record)
    if mode == "multi_step":
        if meta.samples != 1:
            raise ConfigError("multi_step plays each position once; keep MS_SAMPLES at 1")
        return run_multi_step(
            session, fixture, fixture_name, meta, complete, step_cap=step_cap, on_record=on_record
        )
    raise ConfigError(f"unknown mode {mode}")


def run_one_step(
    session, fixture, fixture_name, meta: RunMeta, complete, *, on_record: Callable[[dict], None] | None = None
) -> list[dict]:
    gold = fixture.get("gold") or []
    if not gold:
        raise GoldError("fixture has no gold steps; one_step needs them for snapshots")
    records = []
    for index in range(len(gold)):
        for sample_index in range(meta.samples):
            records.append(one_step_item(session, fixture, fixture_name, meta, complete, index, sample_index))
            if on_record is not None:
                on_record(records[-1])
    return records


def one_step_item(
    session, fixture, fixture_name, meta: RunMeta, complete, index: int, sample_index: int
) -> dict:
    """Ask once at gold position `index` (the board before gold step index+1)."""
    gold = fixture.get("gold") or []
    episode_id = episode_identity(fixture_name, fixture)
    total = len(gold)
    tier = gold[index].get("tier")
    board_text, status = load_position(session, fixture, gold[:index])
    if status != "playing":
        raise EngineError(
            "terminal",
            f"snapshot {index + 1}/{total} of {fixture_name} is {status}, expected playing",
        )
    head = f"{fixture_name} step {index + 1}/{total}"
    if meta.samples > 1:
        head += f" sample {sample_index + 1}/{meta.samples}"
    log(f"{head}: asking model (hidden={hidden_count(board_text)}, pos_tier={tier})")
    record = ask(
        session,
        complete,
        meta,
        fixture,
        board_text,
        mode="one_step",
        fixture_name=fixture_name,
        episode_id=episode_id,
        item_id=f"{episode_id}:step{index}",
        step_index=index,
        sample_index=sample_index,
        position_tier=tier,
    )
    log(f"{head}: {step_summary(record, board_text)}")
    return record


def run_multi_step(
    session,
    fixture,
    fixture_name,
    meta: RunMeta,
    complete,
    *,
    step_cap: int | None = None,
    on_record: Callable[[dict], None] | None = None,
    prior_records: list[dict] | None = None,
) -> list[dict]:
    cap = fixture["rows"] * fixture["cols"] if step_cap is None else step_cap
    episode_id = episode_identity(fixture_name, fixture)
    prior = list(prior_records) if prior_records else []
    if prior:
        playable = playable_prefix(prior)
        applied = [record for record in playable if record.get("label") in LEGAL and record.get("action")]
        board_text, status = load_position(session, fixture, applied)
        expected = _board_after_records(playable, fixture)
        if board_text != expected:
            raise EngineError(
                "replay",
                f"replayed board of {fixture_name} does not match the log",
            )
        if status != "playing":
            raise EngineError("terminal", f"resumed episode of {fixture_name} is {status}, expected playing")
        stalls, seen = _replay_progress(playable, fixture.get("initial_text") or "")
        seen.add(board_text)
        if prior[-1].get("stop_reason") == "stall" or prior[-1].get("stop_reason") in LABELS:
            # A stall stop is resumed with a fresh limit (documented); other resumes keep the count.
            stalls = 0
        step_index = _next_step_index(prior)
        log(
            f"{fixture_name} episode continue: {fixture.get('rows')}x{fixture.get('cols')} "
            f"{fixture.get('mines_total')} mines, resume step {step_index + 1}, "
            f"replayed {len(applied)} moves, stalls {stalls}/{STALL_LIMIT}, cap {cap}"
        )
    else:
        board_text, status = load_position(session, fixture, [])
        if status != "playing":
            raise EngineError("terminal", f"episode start of {fixture_name} is {status}, expected playing")
        stalls = 0
        step_index = 0
        seen = {board_text}
        log(
            f"{fixture_name} episode start: {fixture.get('rows')}x{fixture.get('cols')} "
            f"{fixture.get('mines_total')} mines bbbv={fixture.get('bbbv')}, step cap {cap}"
        )
    records: list[dict] = []
    while status == "playing" and step_index < cap:
        head = f"{fixture_name} step {step_index + 1}"
        log(f"{head}: asking model (hidden={hidden_count(board_text)})")
        record = ask(
            session,
            complete,
            meta,
            fixture,
            board_text,
            mode="multi_step",
            fixture_name=fixture_name,
            episode_id=episode_id,
            item_id=f"{episode_id}:step{step_index}",
            step_index=step_index,
            sample_index=0,
            position_tier=None,
        )
        records.append(record)
        log(f"{head}: {step_summary(record, board_text)}")
        if record.get("transport_error"):
            record["stop_reason"] = "transport"
        elif record.get("status_after") == "lost":
            record["stop_reason"] = "mine"
        elif record.get("status_after") == "won":
            record["stop_reason"] = "cleared"
        elif record.get("text_after") and record.get("text_after") not in seen:
            # Progress means a board never seen in this episode, so flag/unflag
            # oscillation (which revisits a board) counts as a stall.
            status = record.get("status_after") or status
            board_text = record.get("text_after") or board_text
            seen.add(board_text)
            stalls = 0
            if step_index + 1 >= cap:
                record["stop_reason"] = "step_cap"
            else:
                if on_record is not None:
                    on_record(record)
                step_index += 1
                continue
        else:
            stalls += 1
            if record.get("text_after"):
                status = record.get("status_after") or status
                board_text = record.get("text_after") or board_text
            if step_index + 1 >= cap:
                record["stop_reason"] = "step_cap"
            elif stalls >= STALL_LIMIT:
                record["stop_reason"] = "stall"
            else:
                log(f"{head}: no board change (stall {stalls}/{STALL_LIMIT})")
                if on_record is not None:
                    on_record(record)
                step_index += 1
                continue
        if on_record is not None:
            on_record(record)
        _episode_end(fixture_name, records, total=step_index + 1)
        return records
    _episode_end(fixture_name, records, total=step_index if records else 0)
    return records


def step_summary(record: dict, board_before: str) -> str:
    """One line on what the model played and what the move changed."""
    if record.get("transport_error"):
        return f"transport error: {record['transport_error']}"
    played = f"{describe_action(record.get('action'))} -> {record.get('label')}"
    detail = record.get("detail")
    if detail:
        played += f" ({clip(str(detail), 120)})"
    parts = [played]
    if record.get("status_after"):
        parts.append(f"status={record['status_after']}")
    hidden = str(record.get("hidden_count"))
    after = record.get("text_after")
    if after:
        hidden += f"->{hidden_count(after)}"
    parts.append(f"hidden {hidden}")
    latency, tokens = _step_timing(record)
    if latency is not None:
        parts.append(f"{latency / 1000:.1f}s")
    if tokens is not None:
        parts.append(f"{tokens} tok")
    return ", ".join(parts)


def _step_timing(record: dict) -> tuple[float | None, int | None]:
    attempts = record.get("attempts") or []
    latency = next(
        (item.get("latency_ms") for item in reversed(attempts) if item.get("latency_ms") is not None),
        None,
    )
    tokens = next(
        (item.get("total_tokens") for item in reversed(attempts) if item.get("total_tokens") is not None),
        None,
    )
    return latency, tokens


def _episode_end(fixture_name: str, records: list[dict], *, total: int | None = None) -> None:
    reason = records[-1].get("stop_reason") if records else "nothing played"
    count = len(records) if total is None else total
    log(f"{fixture_name} episode end: stop={reason}, steps={count}")


def ask(
    session,
    complete,
    meta: RunMeta,
    fixture: dict,
    board_text: str,
    *,
    mode: str,
    fixture_name: str,
    episode_id: str,
    item_id: str,
    step_index: int,
    sample_index: int,
    position_tier: str | None,
) -> dict:
    prompt = render_prompt(board_text, meta.prompt_version, meta.board_format)
    config = prompt_config(meta.prompt_version, meta.board_format)
    # Judge the board with SAT before the model call so a slow or failing judge
    # never wastes a paid completion. The generation oracle is only recorded as
    # a description of the position.
    judged, proven, judge = prefetch(session, board_text)
    try:
        completion: Completion = complete(prompt)
        sat_actions = proven.get("sat_actions") or []
        record = {
            "schema": 1,
            "run_id": meta.run_id,
            "model": meta.model,
            "protocol": meta.protocol,
            "track": meta.track,
            "temperature": meta.temperature,
            "item_id": item_id,
            "episode_id": episode_id,
            "fixture": fixture_name,
            "seed": fixture.get("seed"),
            "rows": fixture.get("rows"),
            "cols": fixture.get("cols"),
            "mines_total": fixture.get("mines_total"),
            "bbbv": fixture.get("bbbv"),
            "position_tier": position_tier,
            "step_index": step_index,
            "sample_index": sample_index,
            "mode": mode,
            "prompt_version": meta.prompt_version,
            "board_format": meta.board_format,
            "prompt_sha256": config["prompt_sha256"],
            "prompt_config_sha256": config["config_sha256"],
            "prompt_text_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "max_tokens": meta.max_tokens,
            "deadline_s": meta.deadline,
            "extra_body": meta.extra_body or None,
            "git_sha": meta.git_sha,
            "board_text": board_text,
            "response_text": completion.text,
            "reasoning_text": completion.reasoning,
            "label": None,
            "rescued_label": None,
            "finish_reason": getattr(completion, "finish_reason", None),
            "deadline": bool(getattr(completion, "deadline", False)),
            "reasoning_loop": loop_stats(completion.reasoning or ""),
            "action": None,
            "forced_tier": judged.get("tier"),
            "forced_actions": judged.get("actions"),
            "forced_count": len(judged.get("actions") or []),
            "forced_open_count": sum(
                1 for action in judged.get("actions") or [] if action.get("kind") == "open"
            ),
            "sat_status": proven.get("sat_status") or "ok",
            "sat_actions": sat_actions,
            "sat_open_count": proven.get("sat_open_count", sum(1 for action in sat_actions if action.get("kind") == "open")),
            "hidden_count": hidden_count(board_text),
            "status_after": None,
            "text_after": None,
            "stop_reason": None,
            "detail": None,
            "transport_error": completion.transport_error,
            "attempts": completion.attempts,
        }
        if position_tier is None:
            record["position_tier"] = record["forced_tier"]
        if completion.transport_error:
            return record
        record.update(
            classify_reply(
                session,
                completion.action,
                judged,
                proven,
                judge=judge,
                board_text=board_text,
                finish_reason=getattr(completion, "finish_reason", None),
                deadline=bool(getattr(completion, "deadline", False)),
                text=completion.text or "",
            )
        )
        return record
    finally:
        judge.close()


def load_position(session: EngineSession, fixture: dict, prefix: list[dict]) -> tuple[str, str]:
    opened = session.new_fixture(fixture)
    text = opened.get("text") or ""
    status = opened.get("status")
    for step in prefix:
        applied = session.apply(step["action"])
        if not applied.get("ok"):
            raise EngineError(
                str(applied.get("error") or "apply"),
                f"gold replay failed: {applied.get('detail')}",
            )
        text = applied.get("text") or ""
        status = applied.get("status")
    return text, status


def episode_identity(fixture_name: str, fixture: dict) -> str:
    return (
        f"{fixture_name}:{fixture.get('seed')}:"
        f"{fixture.get('rows')}x{fixture.get('cols')}m{fixture.get('mines_total')}"
    )


def playable_prefix(records: list[dict]) -> list[dict]:
    """Drop a trailing unlabeled transport tail, then keep the last record at each step_index."""
    trimmed = list(records)
    while trimmed and trimmed[-1].get("label") not in LABELS:
        trimmed.pop()
    return _latest_by_step(trimmed)


def episode_is_resumable(records: list[dict]) -> bool:
    """True when a multi-step episode is still playing after transport, a stall, or a crash."""
    if not records:
        return False
    if any(record.get("mode") not in (None, "multi_step") for record in records):
        return False
    last = records[-1]
    if last.get("stop_reason") in _TERMINAL_STOPS:
        return False
    if last.get("status_after") in ("won", "lost"):
        return False
    playable = playable_prefix(records)
    if playable and playable[-1].get("status_after") in ("won", "lost"):
        return False
    return True


def continue_log(
    log_path: Path,
    *,
    settings: Settings,
    fixture_paths: list[Path] | None = None,
    out: Path | None = None,
    complete=None,
    step_cap: int | None = None,
    model: str | None = None,
    protocol: str | None = None,
    temperature: float | None = None,
    track: str | None = None,
) -> tuple[list[dict], Path]:
    """Replay applied moves from a partial multi-step log and keep asking from the break."""
    records = _read_jsonl(log_path)
    if not records:
        raise ConfigError(f"{log_path} is empty")
    jobs = [
        (episode_id, steps)
        for episode_id, steps in _multi_step_episodes(records)
        if episode_is_resumable(steps)
    ]
    if not jobs:
        raise ConfigError(f"no resumable multi-step episode in {log_path}")
    destination = out or log_path
    inplace = out is None
    resumable_ids = {episode_id for episode_id, _steps in jobs}
    seed_records = records if inplace else _continue_seed_records(records, resumable_ids)
    hints = list(fixture_paths or [])
    key = api_key()
    started = time.monotonic()
    new_records: list[dict] = []
    handle = None
    failed = False
    log(
        f"continue {log_path.name}: {len(jobs)} resumable episode(s) model from log, "
        f"{'append ' if inplace else 'write '}{destination}"
    )

    def emit(record: dict) -> None:
        if handle is None:
            return
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle = destination.open("a" if inplace else "w", encoding="utf-8", newline="\n")
        if not inplace:
            for seed in seed_records:
                emit(seed)
        with EngineSession(settings.binary) as session:
            log(f"engine session started: {session.binary}")
            for episode_id, steps in jobs:
                path, fixture = resolve_fixture(steps[0], hints)
                fixture_name = str(steps[0].get("fixture") or path.stem)
                effective = _continue_settings(
                    settings,
                    steps[0],
                    model=model,
                    protocol=protocol,
                    temperature=temperature,
                )
                step_complete = complete
                if step_complete is None:
                    require_api(effective, key)
                    step_complete = _http_complete(effective, key)
                meta = RunMeta(
                    run_id=str(steps[0].get("run_id") or new_run_id()),
                    model=effective.model,
                    protocol=effective.protocol,
                    track=str(track or steps[0].get("track") or settings.track),
                    samples=1,
                    temperature=effective.temperature,
                    prompt_version=str(steps[0].get("prompt_version") or "v0"),
                    board_format=str(steps[0].get("board_format") or "table"),
                    max_tokens=effective.max_tokens,
                    deadline=effective.deadline,
                    extra_body=dict(effective.extra_body),
                    git_sha=git_sha(),
                )
                log(
                    f"resume {fixture_name} episode {episode_id} at step {_next_step_index(steps) + 1} "
                    f"model={meta.model} timeout={effective.timeout}s"
                )
                new_records.extend(
                    run_multi_step(
                        session,
                        fixture,
                        fixture_name,
                        meta,
                        step_complete,
                        step_cap=step_cap,
                        on_record=emit,
                        prior_records=steps,
                    )
                )
    except Exception:
        failed = True
        raise
    finally:
        if handle is not None:
            handle.close()
        spent = duration(time.monotonic() - started)
        if failed:
            log(f"continue aborted after {spent}: {len(new_records)} new records in {destination}")
        else:
            log(f"continue done in {spent}: {len(new_records)} new records -> {destination}")
    return seed_records + new_records, destination


def resolve_fixture(record: dict, hints: list[Path]) -> tuple[Path, dict]:
    name = str(record.get("fixture") or "")
    candidates: list[Path] = list(hints)
    if name:
        candidates.extend(
            [
                Path(f"{name}.json"),
                Path("runs") / f"{name}.json",
                repo_root() / "runs" / f"{name}.json",
            ]
        )
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        if not path.is_file():
            continue
        fixture = load_fixture(path)
        if _fixture_matches(record, fixture):
            return path, fixture
    identity = episode_identity(
        name or "board",
        {
            "seed": record.get("seed"),
            "rows": record.get("rows"),
            "cols": record.get("cols"),
            "mines_total": record.get("mines_total"),
        },
    )
    raise ConfigError(f"cannot find a board JSON for {identity}. Pass --fixture path/to/board.json")


def _continue_settings(
    settings: Settings,
    record: dict,
    *,
    model: str | None,
    protocol: str | None,
    temperature: float | None,
) -> Settings:
    logged_temperature = record.get("temperature")
    return replace(
        settings,
        model=str(model or record.get("model") or settings.model),
        protocol=str(protocol or record.get("protocol") or settings.protocol),
        temperature=(
            temperature
            if temperature is not None
            else logged_temperature if isinstance(logged_temperature, (int, float)) else settings.temperature
        ),
        samples=1,
    )


def _continue_seed_records(records: list[dict], resumable_ids: set[str]) -> list[dict]:
    grouped = dict(_multi_step_episodes(records))
    keep = {id(step) for episode_id in resumable_ids for step in playable_prefix(grouped.get(episode_id, []))}
    seeded = []
    for record in records:
        if record.get("mode") != "multi_step":
            seeded.append(record)
            continue
        episode_id = str(record.get("episode_id"))
        if episode_id not in resumable_ids or id(record) in keep:
            seeded.append(record)
    return seeded


def _multi_step_episodes(records: list[dict]) -> list[tuple[str, list[dict]]]:
    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    for record in records:
        if record.get("mode") != "multi_step":
            continue
        key = str(record.get("episode_id"))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(record)
    return [(key, grouped[key]) for key in order]


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _fixture_matches(record: dict, fixture: dict) -> bool:
    for key in ("seed", "rows", "cols", "mines_total"):
        expected = record.get(key)
        if expected is None:
            continue
        if fixture.get(key) != expected:
            return False
    return True


def _latest_by_step(records: list[dict]) -> list[dict]:
    latest: dict[int, dict] = {}
    order: list[int] = []
    for record in records:
        index = record.get("step_index")
        if not isinstance(index, int):
            index = 0
        if index not in latest:
            order.append(index)
        latest[index] = record
    return [latest[index] for index in order]


def _board_after_records(records: list[dict], fixture: dict) -> str:
    for record in reversed(records):
        after = record.get("text_after")
        if after:
            return after
        before = record.get("board_text")
        if before:
            return before
    return fixture.get("initial_text") or ""


def _replay_progress(records: list[dict], initial: str) -> tuple[int, set[str]]:
    """Stall count at the end of `records` and the boards seen, with the live rule."""
    seen = {initial} if initial else set()
    stalls = 0
    for record in records:
        before = record.get("board_text")
        if before:
            seen.add(before)
        after = record.get("text_after")
        if after and after not in seen:
            seen.add(after)
            stalls = 0
        else:
            stalls += 1
    return stalls, seen


def _trailing_stalls(records: list[dict]) -> int:
    return _replay_progress(records, "")[0]


def _next_step_index(records: list[dict]) -> int:
    last = records[-1]
    index = last.get("step_index")
    if not isinstance(index, int):
        index = 0
    if last.get("label") not in LABELS or last.get("stop_reason") == "transport" or last.get("transport_error"):
        return index
    return index + 1


def _http_complete(settings: Settings, key: str):
    def complete(prompt: str) -> Completion:
        return complete_chat(
            prompt=prompt,
            base=settings.base,
            key=key,
            model=settings.model,
            temperature=settings.temperature,
            max_retries=settings.max_retries,
            timeout=settings.timeout,
            max_tokens=settings.max_tokens,
            deadline=settings.deadline,
            idle_timeout=settings.idle_timeout,
            extra_body=settings.extra_body,
            report=log,
        )

    return complete
