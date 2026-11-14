"""Model-facing prompts.

v0 is frozen: PREFIX + the engine board text, byte for byte as before.
v1 states the full rules, the no-guess guarantee, and the reasoning policy,
and adds column numbers above the board (table) or lists every cell (coords).

PROMPT_SHA256 keeps its old meaning (the v0 prefix only). `prompt_config` adds
`prompt_sha256` for the chosen prefix and `config_sha256`, a hash over the
version, the board format, the prefix, and the renderer revision, so any change
to what the model sees changes the logged hash.
"""

from __future__ import annotations

import hashlib
import json
import os

# Frozen model-facing prefix. The board text is appended per turn.
# PROMPT_SHA256 covers this prefix only, so a board change does not look like a prompt change.
PREFIX = """\
Call the minesweeper_move tool exactly once to play your move: open a hidden cell, flag a suspected mine, or chord an opened number whose flag count matches.

Coordinates are positive integers. Row 1 is the top row. Column 1 is the left column.
# hidden, F flag, . opened zero, 1-8 opened counts, * exploded mine.

"""

PROMPT_SHA256 = hashlib.sha256(PREFIX.encode("utf-8")).hexdigest()

PREFIX_V1 = """\
You are playing Minesweeper. Make exactly one move by calling the minesweeper_move tool exactly once.

Rules:
- Some hidden cells contain mines. mines_total is the number of mines on the whole board. flags_left is mines_total minus the flags currently placed.
- An opened number N means exactly N of that cell's neighbours are mines. The neighbours are the up to 8 cells touching it horizontally, vertically, or diagonally. An opened zero (.) has no neighbouring mines.
- open (row, col): reveal a hidden cell. Opening a mine loses the game. Opening a zero also opens its neighbours automatically.
- flag (row, col): toggle a flag on a hidden cell; flagging a flagged cell removes the flag. Flags are only your own marks: the game does not check them and they are not needed to win.
- chord (row, col): on an opened number whose neighbouring flag count equals that number, open all of its other hidden neighbours at once. If any of those flags is not on a mine, a mine is opened and the game is lost.
- You win when every cell without a mine has been opened.

Every board can be solved without guessing: at every position, at least one move can be proved from the visible numbers and the mine total. Act only on what you can prove. Open a cell only when you have proved it is safe, flag a cell only when you have proved it is a mine, and chord only when every flag around that number is on a proved mine.

You may reason step by step before calling the tool. Your final answer must be exactly one minesweeper_move call.

Coordinates are positive integers. Row 1 is the top row. Column 1 is the left column.
Cell glyphs: # hidden, F flag, . opened zero, 1-8 opened count, * exploded mine.
"""

BOARD_NOTE = {
    "table": "The board is a grid. Each row starts with its row label (R01 is row 1). The line(s) above the grid give the column numbers.\n\n",
    "coords": "The board is listed cell by cell as (row,col): glyph, row by row from the top-left cell.\n\n",
}

# Opt-in: MS_COORD_SPACE=1 writes coords-format cells as "(r, c): glyph" (space after the comma)
# and the coords note as "(row, col): glyph". Added 2026-11-14 because an upstream Cloudflare WAF
# rule challenges prompts with many "(r,cc):" lines (two-digit coords, no space). Off by default:
# without it every prompt is byte-identical to before.
COORD_SPACE_NOTE = "The board is listed cell by cell as (row, col): glyph, row by row from the top-left cell.\n\n"


def coord_space() -> bool:
    return os.environ.get("MS_COORD_SPACE", "").strip().lower() in ("1", "true", "yes", "on")


def _board_note(board_format: str) -> str:
    if board_format == "coords" and coord_space():
        return COORD_SPACE_NOTE
    return BOARD_NOTE[board_format]


# Bump when the board rewrite below changes what the model sees.
RENDERER_REVISION = 1

PROMPT_VERSIONS = ("v0", "v1")
BOARD_FORMATS = ("table", "coords")


def render_prompt(board_text: str, version: str = "v0", board_format: str = "table") -> str:
    _check(version, board_format)
    if version == "v0" and board_format == "table":
        return PREFIX + board_text
    if version == "v0":
        return PREFIX + render_board(board_text, board_format, column_header=False)
    return PREFIX_V1 + _board_note(board_format) + render_board(board_text, board_format, column_header=True)


def prompt_prefix(version: str, board_format: str) -> str:
    _check(version, board_format)
    if version == "v0":
        return PREFIX
    return PREFIX_V1 + _board_note(board_format)


def prompt_config(version: str = "v0", board_format: str = "table") -> dict:
    prefix = prompt_prefix(version, board_format)
    fields = {
        "version": version,
        "board_format": board_format,
        "prefix": prefix,
        "renderer_revision": RENDERER_REVISION,
        "column_header": version != "v0",
    }
    spaced = board_format == "coords" and coord_space()
    if spaced:
        fields["coord_space"] = True
    blob = json.dumps(
        fields,
        sort_keys=True,
        ensure_ascii=False,
    )
    config = {
        "prompt_version": version,
        "board_format": board_format,
        "prompt_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
        "config_sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
    }
    if spaced:
        config["coord_space"] = True
    return config


def split_board(board_text: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Header lines up to and including `board:`, then (row label, cells) pairs."""
    lines = board_text.splitlines()
    try:
        start = lines.index("board:") + 1
    except ValueError as error:
        raise ValueError("board text has no 'board:' line") from error
    rows = []
    for line in lines[start:]:
        if not line.strip():
            continue
        label, _, cells = line.partition("  ")
        rows.append((label, cells.strip()))
    return lines[:start], rows


def render_board(board_text: str, board_format: str, *, column_header: bool) -> str:
    header, rows = split_board(board_text)
    if not rows:
        return board_text
    cols = len(rows[0][1])
    out = list(header)
    if board_format == "table":
        pad = " " * (len(rows[0][0]) + 2)
        if column_header:
            if cols > 9:
                out.append(pad + "".join(str(col // 10) if col >= 10 else " " for col in range(1, cols + 1)))
            out.append(pad + "".join(str(col % 10) for col in range(1, cols + 1)))
        out.extend(f"{label}  {cells}" for label, cells in rows)
    else:
        sep = ", " if coord_space() else ","
        for row_index, (_label, cells) in enumerate(rows, start=1):
            for col_index, glyph in enumerate(cells, start=1):
                out.append(f"({row_index}{sep}{col_index}): {glyph}")
    return "\n".join(out) + "\n"


def _check(version: str, board_format: str) -> None:
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version {version}; pick one of {', '.join(PROMPT_VERSIONS)}")
    if board_format not in BOARD_FORMATS:
        raise ValueError(f"unknown board format {board_format}; pick one of {', '.join(BOARD_FORMATS)}")
