#!/usr/bin/env python3
"""Compare the SAT judge with brute-force enumeration on recorded boards that are small enough.

usage: uv run --project harness python harness/tools/crosscheck_records.py RECORD_DIR [RECORD_DIR ...]
A state is checked when C(|H|, M_total) is at most LIMIT (default 3000).
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

from msbench.sat_judge import Judge, brute_status, parse_board_text

LIMIT = int(os.environ.get("LIMIT", "3000"))


def combinations(n, k):
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def main(directories):
    files = sorted(f for d in directories for f in glob.glob(os.path.join(d, "raw", "*.jsonl")))
    checked = 0
    skipped = 0
    for path in files:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if not record.get("board_text"):
                    continue
                mines, grid = parse_board_text(record["board_text"])
                hidden = sum(cell in "#F" for row in grid for cell in row)
                if combinations(hidden, mines) > LIMIT:
                    skipped += 1
                    continue
                ref = brute_status(grid, mines)
                with Judge(grid, mines) as judge:
                    got = {cell: judge.status(cell) for cell in ref}
                if got != ref:
                    raise SystemExit(f"mismatch in {path} step {record.get('step_index')}: {got} != {ref}")
                checked += 1
    print(f"agree {checked}/{checked}  skipped {skipped}")


if __name__ == "__main__":
    main(sys.argv[1:])
