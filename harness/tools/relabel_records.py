#!/usr/bin/env python3
"""Offline relabel of recorded steps with the SAT judge.

usage: uv run --project harness python harness/tools/relabel_records.py OUT.jsonl RECORD_DIR [RECORD_DIR ...]
Each RECORD_DIR contains raw/*.jsonl step records with fields board_text, action, label,
status_after, step_index.  Output: one line per step with the recorded and the new label.
"""
from __future__ import annotations

import ast
import glob
import json
import os
import sys
from multiprocessing import Pool

from msbench.sat_judge import StepOutcome, label_step, parse_board_text

KEEP = ("format", "truncated", "deadline")


def lit(x):
    if x in (None, "None", ""):
        return None
    return ast.literal_eval(x) if isinstance(x, str) else x


def do_file(path):
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("label") in (None, "None"):
                continue
            old = record["label"]
            action = lit(record.get("action"))
            if old in KEEP or action is None:
                new = old
            else:
                mines, grid = parse_board_text(record["board_text"])
                act = (action["kind"], int(action["at"]["row"]), int(action["at"]["col"]))
                new = label_step(
                    grid,
                    mines,
                    act,
                    StepOutcome(
                        rejected=(old == "illegal"),
                        hit_mine=(record.get("status_after") == "lost"),
                    ),
                )
            out.append(
                dict(
                    file=os.path.basename(path)[:-6],
                    step=int(record["step_index"]),
                    old=old,
                    new=new,
                    status_after=record.get("status_after"),
                    action=action
                    and [action["kind"], int(action["at"]["row"]), int(action["at"]["col"])],
                )
            )
    return out


if __name__ == "__main__":
    destination, directories = sys.argv[1], sys.argv[2:]
    files = sorted(f for d in directories for f in glob.glob(os.path.join(d, "raw", "*.jsonl")))
    with Pool(int(os.environ.get("JOBS", "4"))) as pool, open(destination, "w", encoding="utf-8") as out:
        for rows in pool.imap(do_file, files):
            for row in rows:
                out.write(json.dumps(row) + "\n")
    print("files", len(files))
