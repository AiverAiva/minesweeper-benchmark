import random

import pytest

from msbench.sat_judge import (FORMAT, ILLEGAL, LUCKY, MINE, MINE_HIT, MISFLAG, SAFE, SUPPORTED, UNKNOWN, InconsistentBoard,
                       Judge, StepOutcome, brute_status, judge_cell, label_step, neighbours, parse_board_text)


def reveal(rows, cols, mines, start, vis=None):
    vis = vis or [['#'] * cols for _ in range(rows)]
    stack = [start]
    while stack:
        r, c = stack.pop()
        if vis[r][c] != '#':
            continue
        n = sum((a, b) in mines for a, b in neighbours(rows, cols, r, c))
        vis[r][c] = '.' if n == 0 else str(n)
        if n == 0:
            stack += [x for x in neighbours(rows, cols, r, c) if vis[x[0]][x[1]] == '#']
    return vis


def random_state(rng):
    rows, cols = rng.randint(3, 5), rng.randint(3, 6)
    m = rng.randint(1, max(1, rows * cols // 4))
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    mines = set(rng.sample(cells, m))
    safe = [x for x in cells if x not in mines]
    vis = reveal(rows, cols, mines, rng.choice(safe))
    for _ in range(rng.randint(0, 3)):
        h = [x for x in safe if vis[x[0]][x[1]] == '#']
        if h:
            vis = reveal(rows, cols, mines, rng.choice(h), vis)
    for x in rng.sample(cells, 2):          # flags are player marks, possibly wrong
        if vis[x[0]][x[1]] == '#' and rng.random() < 0.5:
            vis[x[0]][x[1]] = 'F'
    return [''.join(row) for row in vis], m


@pytest.mark.parametrize('seed', range(300))
def test_matches_brute_force(seed):
    grid, m = random_state(random.Random(seed))
    ref = brute_status(grid, m)
    with Judge(grid, m) as j:
        assert {c: j.status(c) for c in ref} == ref


def test_one_two_pattern():
    # bottom row hidden; numbers above: 1 2 1 pattern -> outer cells mines, middle safe
    grid = ['121',
            '###']
    with Judge(grid, 2) as j:
        assert [j.status((1, c)) for c in range(3)] == [MINE, SAFE, MINE]


def test_global_count_needed():
    # the '1' constrains only its three neighbours; the five far cells are decided by the total alone
    grid = ['1##', '###', '###']
    assert judge_cell(grid, 1, (2, 2)) == SAFE
    assert judge_cell(grid, 6, (2, 2)) == MINE
    assert judge_cell(grid, 3, (2, 2)) == UNKNOWN
    for m in (1, 3, 6):
        ref = brute_status(grid, m)
        with Judge(grid, m) as j:
            assert {c: j.status(c) for c in ref} == ref
    assert judge_cell(['##', '##'], 4, (0, 0)) == MINE
    assert judge_cell(['##', '##'], 0, (0, 0)) == SAFE


def test_flags_are_not_trusted():
    grid = ['1F', '##']          # flag on a cell that cannot be told apart from its neighbours
    with Judge(grid, 1) as j:
        assert j.status((0, 1)) == UNKNOWN


def test_unknown_cell():
    grid = ['1#', '##']
    assert judge_cell(grid, 1, (1, 1)) == UNKNOWN


def test_inconsistent():
    with pytest.raises(InconsistentBoard):
        Judge(['3#', '##'], 1)


def test_labels():
    grid = ['121', '###']
    ok = StepOutcome()
    assert label_step(grid, 2, ('open', 2, 2), ok) == SUPPORTED
    assert label_step(grid, 2, ('flag', 2, 1), ok) == SUPPORTED
    assert label_step(grid, 2, ('flag', 2, 2), ok) == MISFLAG
    assert label_step(grid, 2, ('open', 2, 1), StepOutcome(hit_mine=True)) == MINE_HIT
    assert label_step(grid, 2, ('open', 1, 1), StepOutcome(rejected=True)) == ILLEGAL
    assert label_step(grid, 2, None, StepOutcome(no_action=True)) == FORMAT
    g2 = ['1#', '##']
    assert label_step(g2, 1, ('open', 2, 2), ok) == LUCKY
    # unflag a flag that is provably safe -> supported
    g3 = ['121', '#F#']
    assert label_step(g3, 2, ('flag', 2, 2), ok) == SUPPORTED
    # chord on the '1' at (1,1) with a correct flag on (2,1): hidden neighbour (2,2) is safe
    g4 = ['121', 'F##']
    assert label_step(g4, 2, ('chord', 1, 1), ok) == SUPPORTED


def test_parse_board_text():
    text = 'status: playing\nmines_total: 2\nrows: 2\ncols: 3\nboard:\nR01  121\nR02  ###\n'
    m, grid = parse_board_text(text)
    assert m == 2 and grid == ['121', '###']
