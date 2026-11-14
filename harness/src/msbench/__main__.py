"""CLI for the text harness.

Settings come from harness/.env. A shell variable with the same name wins.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from msbench.client import FatalApiError
from msbench.config import ConfigError, load_settings
from msbench.engine import EngineError
from msbench.rescore import rescore_logs
from msbench.run import check_gold, continue_log, run_paths
from msbench.score import GoldError
from msbench.summary import load_jsonl, render_paired, paired_bootstrap, summarize


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        prog="msbench",
        description="Text harness for the minesweeper reasoning benchmark. Rules live in msengine; this CLI handles prompts, the API, and scoring.",
        epilog=(
            "Settings live in harness/.env; see harness/.env.example.\n"
            "MS_API_BASE is an API root ending in /v1. MS_MODEL is the model id. MS_API_KEY is the key.\n"
            "A variable already set in the environment wins over the file.\n"
            "MS_PROTOCOL is only recorded (instruct or thinking), default instruct. Provider switches go in MS_EXTRA_BODY.\n"
            "Requests stream with stream_options.include_usage. MS_MAX_TOKENS caps output (default 131072, 0 = unset);\n"
            "MS_DEADLINE is a wall-clock limit per attempt in seconds (default 2700, 0 = none).\n"
            "MS_PROMPT_VERSION v0|v1 and MS_BOARD_FORMAT table|coords pick the prompt; MS_WORKERS runs items in parallel.\n"
            "Board paths resolve against the current directory. Run from the repo root with uv run --project harness msbench <command>."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gold = sub.add_parser("gold", help="replay a frozen board along its gold path to confirm the engine and file agree")
    gold.add_argument("fixtures", nargs="+", metavar="board.json", help="board JSON written by msengine generate")
    gold.add_argument("--binary", default=None)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "fixtures",
        nargs="+",
        metavar="board.json",
        help="board JSON written by msengine generate",
    )
    shared.add_argument("--out", default=None)
    shared.add_argument("--base", default=None)
    shared.add_argument("--model", default=None)
    shared.add_argument("--protocol", default=None)
    shared.add_argument("--temperature", type=float, default=None)
    shared.add_argument("--samples", type=int, default=None)
    shared.add_argument("--max-retries", dest="max_retries", type=int, default=None)
    shared.add_argument("--timeout", type=float, default=None)
    shared.add_argument("--idle-timeout", dest="idle_timeout", type=float, default=None, help="abort and retry an attempt when no new reasoning/content/tool tokens arrive for this many seconds; 0 disables")
    shared.add_argument("--track", default=None)
    shared.add_argument("--binary", default=None)
    shared.add_argument("--max-tokens", dest="max_tokens", type=int, default=None, help="output cap per request; 0 leaves it unset")
    shared.add_argument("--deadline", type=float, default=None, help="wall-clock seconds per attempt; 0 disables")
    shared.add_argument("--extra-body", dest="extra_body", default=None, help="JSON object merged into each request")
    shared.add_argument("--prompt-version", dest="prompt_version", choices=["v0", "v1"], default=None)
    shared.add_argument("--board-format", dest="board_format", choices=["table", "coords"], default=None)
    shared.add_argument("--workers", type=int, default=None, help="parallel requests, one engine session each")

    sub.add_parser("one-step", parents=[shared], help="ask once at every position along the gold path")
    sub.add_parser("multi-step", parents=[shared], help="play from the opening until the first non-forced move")

    cont = sub.add_parser(
        "continue",
        help="resume a multi-step log that stopped on transport, a stall, or a crash",
    )
    cont.add_argument("logs", nargs="+", metavar="run.jsonl", help="multi-step JSONL to resume")
    cont.add_argument(
        "--fixture",
        action="append",
        default=[],
        dest="fixture_hints",
        metavar="board.json",
        help="board JSON for a log whose fixture is not at runs/{name}.json",
    )
    cont.add_argument("--out", default=None, help="write a new JSONL instead of appending to the log")
    cont.add_argument("--base", default=None)
    cont.add_argument("--model", default=None, help="override the model stored in the log")
    cont.add_argument("--protocol", default=None)
    cont.add_argument("--temperature", type=float, default=None)
    cont.add_argument("--max-retries", dest="max_retries", type=int, default=None)
    cont.add_argument("--timeout", type=float, default=None)
    cont.add_argument("--idle-timeout", dest="idle_timeout", type=float, default=None, help="abort and retry an attempt when no new reasoning/content/tool tokens arrive for this many seconds; 0 disables")
    cont.add_argument("--track", default=None)
    cont.add_argument("--binary", default=None)
    cont.add_argument("--max-tokens", dest="max_tokens", type=int, default=None)
    cont.add_argument("--deadline", type=float, default=None)
    cont.add_argument("--extra-body", dest="extra_body", default=None)

    summary = sub.add_parser("summary", help="summarize JSONL records")
    summary.add_argument("logs", nargs="+")

    rescore = sub.add_parser(
        "rescore",
        help="relabel a JSONL log with the exact mine-count rules, without calling a model",
    )
    rescore.add_argument("logs", nargs="+", metavar="run.jsonl")
    rescore.add_argument(
        "--fixture",
        action="append",
        default=[],
        dest="fixture_hints",
        metavar="board.json",
        help="board JSON for a log whose fixture is not at runs/{name}.json",
    )
    rescore.add_argument("--binary", default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "gold":
            check_gold([Path(path) for path in args.fixtures], args.binary)
            return 0
        if args.command == "summary":
            return _summary([Path(path) for path in args.logs])
        if args.command == "rescore":
            return _rescore(args)
        settings = load_settings(args)
        if args.command == "continue":
            return _continue(args, settings)
        records, destination = run_paths(
            [Path(path) for path in args.fixtures],
            mode=args.command.replace("-", "_"),
            settings=settings,
            out=Path(args.out) if args.out else None,
        )
    except (ConfigError, EngineError, GoldError, FatalApiError, OSError, json.JSONDecodeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"wrote {destination}  records={len(records)}")
    print(summarize(records), end="")
    return 0


def _continue(args, settings) -> int:
    logs = [Path(path) for path in args.logs]
    if args.out and len(logs) > 1:
        raise ConfigError("pass one log when using --out")
    hints = [Path(path) for path in args.fixture_hints]
    collected: list[dict] = []
    destination = logs[0]
    for path in logs:
        records, destination = continue_log(
            path,
            settings=settings,
            fixture_paths=hints,
            out=Path(args.out) if args.out else None,
            model=args.model,
            protocol=args.protocol,
            temperature=args.temperature,
            track=args.track,
        )
        collected.extend(records)
        print(f"wrote {destination}  records={len(records)}")
    print(summarize(collected), end="")
    return 0


def _rescore(args) -> int:
    hints = [Path(path) for path in args.fixture_hints]
    print(
        rescore_logs([Path(path) for path in args.logs], hints, args.binary),
        end="",
    )
    return 0


def _summary(paths: list[Path]) -> int:
    bundles = [(path, load_jsonl(path)) for path in paths]
    for path, records in bundles:
        print(f"# {path}")
        print(summarize(records), end="")
        print()
    if len(bundles) == 2:
        print(render_paired(paired_bootstrap(bundles[0][1], bundles[1][1])), end="")
    return 0


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


if __name__ == "__main__":
    raise SystemExit(main())
