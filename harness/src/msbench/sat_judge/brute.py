"""Brute-force reference: enumerate every assignment of M_total mines to the hidden cells."""
from __future__ import annotations

import itertools
from typing import Sequence

from .judge import MINE, SAFE, UNKNOWN, InconsistentBoard, constraints


def brute_status(grid: Sequence[str], mines_total: int) -> dict[tuple[int, int], str]:
    hidden, cons = constraints(grid)
    idx = {c: i for i, c in enumerate(hidden)}
    always_mine = always_safe = None
    for combo in itertools.combinations(range(len(hidden)), mines_total):
        s = set(combo)
        if all(sum(idx[x] in s for x in vs) == k for vs, k in cons):
            always_mine = s if always_mine is None else always_mine & s
            rest = set(range(len(hidden))) - s
            always_safe = rest if always_safe is None else always_safe & rest
    if always_mine is None:
        raise InconsistentBoard('no consistent assignment')
    return {c: (MINE if i in always_mine else SAFE if i in always_safe else UNKNOWN) for c, i in idx.items()}
