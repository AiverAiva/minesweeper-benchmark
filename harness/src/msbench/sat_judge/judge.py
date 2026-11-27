"""Complete step judge for no-guess Minesweeper, based on a CSP model solved with SAT.

Model (the visible state S):
  H        = all hidden cells, including cells the player has flagged (flags are only
             the player's own marks and are NOT treated as known mines)
  x_j      = 1 if hidden cell j is a mine, 0 otherwise
  for every revealed number cell i:   sum_{j in N(i) ∩ H} x_j = n_i
  global mine count:                  sum_{j in H} x_j = M_total
  Omega(S) = the set of all assignments x satisfying the constraints.

A hidden cell j is
  must-safe  iff  (constraints ∧ x_j = 1) is UNSAT,
  must-mine  iff  (constraints ∧ x_j = 0) is UNSAT,
  unprovable otherwise (both values occur in Omega(S)).

Grid encoding (list of equal-length strings, row-major, 0-based in the API):
  '#' hidden, 'F' flagged (hidden), '.' revealed zero, '1'..'8' revealed number.
Actions use 1-based (row, col) like the harness: ('open'|'flag'|'chord', row, col).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

from pysat.card import CardEnc, EncType
from pysat.formula import IDPool
from pysat.solvers import Cadical153

SAFE, MINE, UNKNOWN = 'safe', 'mine', 'unknown'
HIDDEN = '#F'


class InconsistentBoard(ValueError):
    """Raised when the visible state admits no mine assignment at all."""


def neighbours(rows: int, cols: int, r: int, c: int) -> Iterator[tuple[int, int]]:
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols:
                yield r + dr, c + dc


def _number(ch: str) -> int | None:
    if ch == '.':
        return 0
    if ch.isdigit():
        return int(ch)
    return None


def constraints(grid: Sequence[str]) -> tuple[list[tuple[int, int]], list[tuple[list[tuple[int, int]], int]]]:
    """Hidden cells H and the neighbourhood constraints (cells, required mine count)."""
    rows, cols = len(grid), len(grid[0])
    hidden = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] in HIDDEN]
    cons = []
    for r in range(rows):
        for c in range(cols):
            n = _number(grid[r][c])
            if n is None:
                continue
            vs = [(a, b) for a, b in neighbours(rows, cols, r, c) if grid[a][b] in HIDDEN]
            if vs or n:
                cons.append((vs, n))
    return hidden, cons


class Judge:
    """Builds the CNF for one visible state once; answers per-cell queries incrementally."""

    def __init__(self, grid: Sequence[str], mines_total: int):
        self.grid = list(grid)
        self.rows, self.cols = len(grid), len(grid[0])
        self.mines_total = mines_total
        self.hidden, cons = constraints(grid)
        self._pool = IDPool()
        self._var = {cell: self._pool.id(cell) for cell in self.hidden}
        clauses: list[list[int]] = []
        for vs, n in cons:
            if n > len(vs):
                raise InconsistentBoard(f'number {n} has only {len(vs)} hidden neighbours')
            if vs:
                clauses += CardEnc.equals([self._var[x] for x in vs], bound=n, vpool=self._pool,
                                          encoding=EncType.seqcounter).clauses
        if mines_total > len(self.hidden):
            raise InconsistentBoard('more mines than hidden cells')
        if self.hidden:
            clauses += CardEnc.equals([self._var[x] for x in self.hidden], bound=mines_total, vpool=self._pool,
                                      encoding=EncType.kmtotalizer).clauses
        elif mines_total:
            raise InconsistentBoard('mines remain but no hidden cell')
        self._solver = Cadical153(bootstrap_with=clauses)
        if not self._solver.solve():
            self._solver.delete()
            raise InconsistentBoard('no assignment satisfies the visible numbers and the mine count')
        self._cache: dict[tuple[int, int], str] = {}

    def close(self) -> None:
        self._solver.delete()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def status(self, cell: tuple[int, int]) -> str:
        """SAFE / MINE / UNKNOWN for a hidden 0-based cell (revealed cells are SAFE)."""
        r, c = cell
        if self.grid[r][c] not in HIDDEN:
            return SAFE
        if cell not in self._cache:
            v = self._var[cell]
            can_be_mine = self._solver.solve(assumptions=[v])
            can_be_safe = self._solver.solve(assumptions=[-v])
            self._cache[cell] = SAFE if not can_be_mine else MINE if not can_be_safe else UNKNOWN
        return self._cache[cell]

    def forced_cells(self) -> tuple[set, set]:
        """All must-safe and must-mine hidden cells (full backbone)."""
        safe, mine = set(), set()
        for cell in self.hidden:
            s = self.status(cell)
            (safe if s == SAFE else mine if s == MINE else set()).add(cell)
        return safe, mine

    def is_provable(self, action: tuple[str, int, int]) -> bool:
        """Whether a 1-based action is in the forced (provable) action set of this state.

        open r c   : (r,c) hidden and not flagged, must-safe
        flag r c   : on a hidden cell -> must-mine ; on a flagged cell (= unflag) -> must-safe
        chord r c  : number cell whose flagged neighbours are all must-mine, whose flag count equals
                     the number, and which has >= 1 unflagged hidden neighbour, all must-safe
        """
        kind, r1, c1 = action
        r, c = r1 - 1, c1 - 1
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        ch = self.grid[r][c]
        if kind == 'open':
            return ch == '#' and self.status((r, c)) == SAFE
        if kind == 'flag':
            if ch == '#':
                return self.status((r, c)) == MINE
            if ch == 'F':
                return self.status((r, c)) == SAFE
            return False
        if kind == 'chord':
            n = _number(ch)
            if n is None:
                return False
            nb = list(neighbours(self.rows, self.cols, r, c))
            flags = [x for x in nb if self.grid[x[0]][x[1]] == 'F']
            hid = [x for x in nb if self.grid[x[0]][x[1]] == '#']
            return (len(flags) == n and bool(hid) and all(self.status(x) == MINE for x in flags)
                    and all(self.status(x) == SAFE for x in hid))
        raise ValueError(f'unknown action kind {kind!r}')


def judge_cell(grid: Sequence[str], mines_total: int, cell: tuple[int, int]) -> str:
    with Judge(grid, mines_total) as j:
        return j.status(cell)


# ---- step labelling (same precedence as the harness) -------------------------------------
SUPPORTED, LUCKY, MINE_HIT, MISFLAG, ILLEGAL, FORMAT = 'supported', 'lucky', 'mine', 'misflag', 'illegal', 'format'


@dataclass(frozen=True)
class StepOutcome:
    """What the engine did with the action (taken from the game record)."""
    rejected: bool = False      # engine refused the action; board unchanged
    hit_mine: bool = False      # action took effect and detonated a mine
    no_action: bool = False     # turn did not contain exactly one executable action call


def label_step(grid: Sequence[str], mines_total: int, action: tuple[str, int, int] | None,
               outcome: StepOutcome) -> str:
    """Six-way label of one step, judged on the state *before* the action.

    Precedence: format -> supported -> illegal -> mine -> misflag -> lucky.
    misflag = flag placed on a hidden cell that is must-safe in Omega(S).
    """
    if outcome.no_action or action is None:
        return FORMAT
    with Judge(grid, mines_total) as j:
        if j.is_provable(action):
            return SUPPORTED
        if outcome.rejected:
            return ILLEGAL
        if outcome.hit_mine:
            return MINE_HIT
        kind, r1, c1 = action
        if kind == 'flag' and 0 <= r1 - 1 < j.rows and 0 <= c1 - 1 < j.cols \
                and grid[r1 - 1][c1 - 1] == '#' and j.status((r1 - 1, c1 - 1)) == SAFE:
            return MISFLAG
        return LUCKY


def parse_board_text(board_text: str) -> tuple[int, list[str]]:
    """Parse the harness board_text block ('mines_total: N' header, 'board:' then 'Rxx  <cells>')."""
    head, body = board_text.split('board:\n')
    meta = dict(line.split(': ', 1) for line in head.splitlines() if ': ' in line)
    grid = [line[5:] for line in body.splitlines() if line.strip()]
    return int(meta['mines_total']), grid
