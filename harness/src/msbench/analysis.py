"""Post-hoc helpers that never change the score of a move.

rescue_action: a move written as JSON in the reply text when the tool call is
missing (a provider tool parser failure). It is logged as `rescued` and kept out
of the main score.

loop_stats: whether the tail of the reasoning has collapsed into a repeated
pattern (temperature 0 repetition loops). Analysis only; nothing is aborted.
"""

from __future__ import annotations

import json
import zlib

from msbench.client import MOVE_TOOL_NAME

LOOP_TAIL_CHARS = 4000
LOOP_MIN_CHARS = 2000
LOOP_ZLIB_RATIO = 0.12
LOOP_DISTINCT_4GRAM = 0.2


def rescue_action(text: str) -> dict | None:
    """Return the one move written as JSON in `text`, or None.

    Accepts {"kind","row","col"} objects, optionally wrapped as
    {"name": "minesweeper_move", "arguments": {...}}. Several different moves
    in the text count as no move.
    """
    if not text:
        return None
    found: list[dict] = []
    for blob in _json_objects(text):
        move = _move_from(blob)
        if move is not None and move not in found:
            found.append(move)
    if len(found) != 1:
        return None
    return found[0]


def _move_from(blob) -> dict | None:
    if not isinstance(blob, dict):
        return None
    if "arguments" in blob:
        name = blob.get("name")
        if name not in (None, MOVE_TOOL_NAME):
            return None
        args = blob.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        return _move_from(args)
    kind = blob.get("kind")
    row = blob.get("row")
    col = blob.get("col")
    if kind not in ("open", "flag", "chord"):
        return None
    if isinstance(row, bool) or isinstance(col, bool):
        return None
    if isinstance(row, str) and row.isdigit():
        row = int(row)
    if isinstance(col, str) and col.isdigit():
        col = int(col)
    if not isinstance(row, int) or not isinstance(col, int) or row < 1 or col < 1:
        return None
    return {"kind": kind, "at": {"row": row, "col": col}}


def _json_objects(text: str):
    """Yield every top-level balanced {...} span that parses as JSON."""
    depth = 0
    start = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"' and depth > 0:
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    yield json.loads(text[start : index + 1])
                except json.JSONDecodeError:
                    pass
                start = None


def loop_stats(reasoning: str) -> dict:
    """Compression ratio and distinct 4-gram share of the reasoning tail."""
    tail = (reasoning or "")[-LOOP_TAIL_CHARS:]
    if len(reasoning or "") < LOOP_MIN_CHARS:
        return {"loop": False, "zlib_ratio": None, "distinct_4gram": None}
    raw = tail.encode("utf-8")
    ratio = len(zlib.compress(raw, 9)) / max(1, len(raw))
    words = tail.split()
    grams = [tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3))]
    distinct = len(set(grams)) / len(grams) if grams else 1.0
    return {
        "loop": ratio < LOOP_ZLIB_RATIO or distinct < LOOP_DISTINCT_4GRAM,
        "zlib_ratio": round(ratio, 4),
        "distinct_4gram": round(distinct, 4),
    }
