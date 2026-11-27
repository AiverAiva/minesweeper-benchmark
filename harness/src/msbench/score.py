"""Label for one model reply.

With a valid tool call the order is: membership in the SAT-proved action set
(supported), engine rejection (illegal), a lost game (mine), a flag placed on
a cell that is must-safe (misflag), then lucky. Removing a flag from a proved
safe cell is supported. The generation oracle is not used to decide the label.

Without a valid tool call (`classify_reply`) the order is: deadline (the
wall-clock limit cut the stream), truncated (finish_reason=length), rescued
(exactly one move written as JSON in the reply text), format.

A rescued move is applied and its own label is kept in `rescued_label`, but the
record is labeled `rescued` and stays out of the main score.

LEGAL is the reasoning-rate denominator: supported / (supported + lucky + mine
+ misflag).
"""

from __future__ import annotations

from msbench.engine import EngineError, EngineSession
from msbench.sat_judge import SAFE, InconsistentBoard, Judge, parse_board_text

LABELS = ("supported", "lucky", "mine", "misflag", "illegal", "rescued", "truncated", "deadline", "format")
LEGAL = ("supported", "lucky", "mine", "misflag")
# Labels whose move never reached the engine.
NO_MOVE = ("truncated", "deadline", "format")


class GoldError(RuntimeError):
    pass


def hidden_count(board_text: str) -> int:
    lines = board_text.splitlines()
    try:
        start = lines.index("board:") + 1
    except ValueError:
        return 0
    return sum(line.count("#") for line in lines[start:])


def prefetch(session: EngineSession, board_text: str | None = None) -> tuple[dict, dict, Judge]:
    """Oracle description and SAT judge for the current board, before a model call."""
    judged = _forced_view(session, None)
    text = board_text if board_text is not None else session.board_text()
    proven, judge = sat_view(text)
    return judged, proven, judge


def sat_view(board_text: str, judge: Judge | None = None) -> tuple[dict, Judge]:
    """Build the complete SAT view of a visible board (must-safe / must-mine cells)."""
    mines_total, grid = parse_board_text(board_text)
    if judge is None:
        try:
            judge = Judge(grid, mines_total)
        except InconsistentBoard as error:
            raise EngineError("sat", f"visible board is inconsistent: {error}") from error
    safe, mines = judge.forced_cells()
    opens = [_cell_action("open", cell) for cell in sorted(safe) if grid[cell[0]][cell[1]] == "#"]
    flags = [_cell_action("flag", cell) for cell in sorted(mines) if grid[cell[0]][cell[1]] == "#"]
    unflags = [_cell_action("flag", cell) for cell in sorted(safe) if grid[cell[0]][cell[1]] == "F"]
    proven = {
        "sat_status": "ok",
        "sat_actions": opens + flags + unflags,
        "sat_open_count": len(opens),
        "grid": grid,
        "mines_total": mines_total,
    }
    return proven, judge


def classify_reply(
    session: EngineSession,
    action: dict | None,
    judged: dict | None = None,
    proven: dict | None = None,
    *,
    judge: Judge | None = None,
    board_text: str | None = None,
    finish_reason: str | None = None,
    deadline: bool = False,
    text: str = "",
) -> dict:
    """Label a whole reply: tool call first, then the no-move outcomes and the text rescue."""
    from msbench.analysis import rescue_action

    judged, proven, judge, own = _resolve_views(session, judged, proven, judge, board_text)
    try:
        if action is not None:
            return classify(session, action, judged, proven, judge=judge)
        outcome = classify(session, None, judged, proven, judge=judge)
        if deadline:
            outcome["label"] = "deadline"
            return outcome
        if finish_reason == "length":
            outcome["label"] = "truncated"
            return outcome
        rescued = rescue_action(text)
        if rescued is None:
            return outcome
        inner = classify(session, rescued, judged, proven, judge=judge)
        inner["rescued_label"] = inner["label"]
        inner["label"] = "rescued"
        return inner
    finally:
        if own and judge is not None:
            judge.close()


def classify(
    session: EngineSession,
    action: dict | None,
    judged: dict | None = None,
    proven: dict | None = None,
    *,
    judge: Judge | None = None,
    board_text: str | None = None,
) -> dict:
    judged, proven, judge, own = _resolve_views(session, judged, proven, judge, board_text)
    try:
        actions = judged.get("actions") or []
        sat_actions = proven.get("sat_actions") or []
        outcome = {
            "forced_tier": judged.get("tier"),
            "forced_actions": actions,
            "forced_count": len(actions),
            "forced_open_count": _open_count(actions),
            "sat_status": proven.get("sat_status") or "ok",
            "sat_actions": sat_actions,
            "sat_open_count": proven.get("sat_open_count") if "sat_open_count" in proven else _open_count(sat_actions),
            "action": None,
            "status_after": None,
            "text_after": None,
            "detail": None,
            "label": "format",
        }
        if action is None:
            return outcome
        outcome["action"] = action
        supported = _is_provable(judge, action)
        applied = session.apply(action)
        if not applied.get("ok"):
            if supported:
                raise EngineError(
                    str(applied.get("error") or "apply"),
                    f"proved action failed to apply: {applied.get('detail') or action}",
                )
            if applied.get("error") == "illegal":
                outcome["label"] = "illegal"
                outcome["detail"] = applied.get("detail")
                return outcome
            raise EngineError(str(applied.get("error") or "apply"), str(applied.get("detail") or ""))
        outcome["status_after"] = applied.get("status")
        outcome["text_after"] = applied.get("text")
        if supported:
            if applied.get("status") == "lost":
                raise EngineError("sat", f"proved action lost the game: {action}")
            outcome["label"] = "supported"
            return outcome
        if applied.get("status") == "lost":
            outcome["label"] = "mine"
            return outcome
        if _is_misflag(judge, proven, action):
            outcome["label"] = "misflag"
            return outcome
        outcome["label"] = "lucky"
        return outcome
    finally:
        if own and judge is not None:
            judge.close()


def _resolve_views(
    session: EngineSession,
    judged: dict | None,
    proven: dict | None,
    judge: Judge | None,
    board_text: str | None,
) -> tuple[dict, dict, Judge, bool]:
    judged = _forced_view(session, judged)
    own = False
    if judge is None:
        text = board_text if board_text is not None else session.board_text()
        built, judge = sat_view(text)
        if proven is None:
            proven = built
        own = True
    elif proven is None:
        text = board_text if board_text is not None else session.board_text()
        proven, _ = sat_view(text, judge)
    return judged, proven, judge, own


def _forced_view(session: EngineSession, judged: dict | None) -> dict:
    if judged is None:
        try:
            judged = session.forced()
        except EngineError as error:
            if error.error != "enum_limit":
                raise
            judged = {"tier": None, "actions": [], "error": "enum_limit"}
    if not isinstance(judged.get("actions"), list):
        raise EngineError("protocol", "engine forced response has no actions list")
    return judged


def _open_count(actions: list) -> int:
    return sum(1 for item in actions if item.get("kind") == "open")


def _cell_action(kind: str, cell: tuple[int, int]) -> dict:
    return {"kind": kind, "at": {"row": cell[0] + 1, "col": cell[1] + 1}}


def _action_tuple(action: dict) -> tuple[str, int, int]:
    at = action.get("at") or {}
    return (str(action.get("kind")), int(at["row"]), int(at["col"]))


def _is_provable(judge: Judge, action: dict) -> bool:
    try:
        return judge.is_provable(_action_tuple(action))
    except (KeyError, TypeError, ValueError):
        return False


def _is_misflag(judge: Judge, proven: dict, action: dict) -> bool:
    if action.get("kind") != "flag":
        return False
    at = action.get("at") or {}
    try:
        row, col = int(at["row"]) - 1, int(at["col"]) - 1
    except (KeyError, TypeError, ValueError):
        return False
    grid = proven.get("grid") or judge.grid
    if not (0 <= row < len(grid) and 0 <= col < len(grid[row])):
        return False
    return grid[row][col] == "#" and judge.status((row, col)) == SAFE


def replay_gold(session: EngineSession, fixture: dict) -> None:
    opened = session.new_fixture(fixture)
    if opened.get("text") != fixture.get("initial_text"):
        raise GoldError("opening board differs from fixture.initial_text")
    gold = fixture.get("gold") or []
    if not gold:
        raise GoldError("fixture has no gold steps")
    last = opened
    for index, step in enumerate(gold, start=1):
        judged = session.forced()
        if judged.get("tier") != step.get("tier"):
            raise GoldError(
                f"gold step {index}: engine tier is {judged.get('tier')}, "
                f"fixture says {step.get('tier')}"
            )
        if step.get("action") not in judged.get("actions", []):
            raise GoldError(f"gold step {index} is not in the current forced set")
        last = session.apply(step["action"])
        if not last.get("ok"):
            raise GoldError(f"gold step {index} failed to apply: {last.get('detail')}")
        if last.get("text") != step.get("text_after"):
            raise GoldError(f"gold step {index} board differs from text_after")
    if last.get("status") != "won":
        raise GoldError(f"status after gold is {last.get('status')}, expected won")
