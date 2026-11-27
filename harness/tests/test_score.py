import json
import subprocess

from msbench.score import classify, hidden_count, replay_gold
from textbook import OPENING, TEXTBOOK

FORCED_OPEN = {"kind": "open", "at": {"row": 3, "col": 1}}


def test_gold_path_clears(session):
    replay_gold(session, TEXTBOOK)


def test_generated_gold_clears(session, five_by_five):
    assert len(five_by_five["gold"]) >= 2
    replay_gold(session, five_by_five)


def test_opening_hides_five_cells():
    assert hidden_count(OPENING) == 5


def test_forced_call_wins(session):
    session.new_fixture(TEXTBOOK)
    result = classify(session, {"kind": "open", "at": {"row": 3, "col": 1}})
    assert result["label"] == "supported"
    assert result["status_after"] == "won"
    assert result["forced_tier"] == "enumerate"
    assert result["sat_status"] == "ok"
    assert result["sat_open_count"] >= 1


def test_unforced_safe_open_is_lucky(session):
    session.new_fixture(TEXTBOOK)
    result = classify(session, {"kind": "open", "at": {"row": 2, "col": 1}})
    assert result["label"] == "lucky"
    assert result["status_after"] == "playing"
    assert result["action"] == {"kind": "open", "at": {"row": 2, "col": 1}}


def _action_key(action: dict) -> tuple:
    at = action.get("at") or {}
    return (action.get("kind"), at.get("row"), at.get("col"))


def test_sat_proves_an_open_the_generation_oracle_missed(session, engine_binary, tmp_path):
    """The generation oracle stops at the first tier; SAT still proves later cells."""
    from msbench.score import sat_view

    found = None
    for seed in range(1, 21):
        path = tmp_path / f"beginner-{seed}.json"
        proc = subprocess.run(
            [
                str(engine_binary),
                "generate",
                "--seed",
                str(seed),
                "--level",
                "beginner",
                "--attempts",
                "40",
                "--out",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            continue
        fixture = json.loads(path.read_text(encoding="utf-8"))
        session.new_fixture(fixture)
        for step in fixture["gold"]:
            forced = session.forced()
            proven, judge = sat_view(session.board_text())
            try:
                forced_keys = {_action_key(item) for item in forced["actions"]}
                candidate = next(
                    (
                        action
                        for action in proven["sat_actions"]
                        if action.get("kind") == "open" and _action_key(action) not in forced_keys
                    ),
                    None,
                )
            finally:
                judge.close()
            if forced.get("tier") == "single" and candidate is not None:
                result = classify(session, {"kind": "open", "at": candidate["at"]}, forced, proven)
                assert result["label"] == "supported"
                assert result["sat_status"] == "ok"
                assert result["status_after"] != "lost"
                found = (seed, candidate["at"])
                break
            applied = session.apply(step["action"])
            if not applied.get("ok") or applied.get("status") != "playing":
                break
        if found:
            break
    assert found, "no beginner position had a SAT-proved open beside a single-cell force"


def test_flagging_a_safe_cell_is_a_misflag(session):
    session.new_fixture(TEXTBOOK)
    result = classify(session, {"kind": "flag", "at": {"row": 3, "col": 1}})
    assert result["label"] == "misflag"
    assert result["status_after"] == "playing"


def test_opening_a_mine_is_a_mine(session):
    session.new_fixture(TEXTBOOK)
    result = classify(session, {"kind": "open", "at": {"row": 1, "col": 1}})
    assert result["label"] == "mine"
    assert result["status_after"] == "lost"


def test_unflag_of_a_safe_cell_is_supported_and_a_mine_flag_is_a_misflag(session):
    session.new_fixture(TEXTBOOK)
    placed = classify(session, {"kind": "flag", "at": {"row": 3, "col": 1}})
    assert placed["label"] == "misflag"
    removed = classify(session, {"kind": "flag", "at": {"row": 3, "col": 1}})
    assert removed["label"] == "supported"
    assert removed["status_after"] == "playing"

    opened = session._raw(
        {
            "op": "new",
            "rows": 1,
            "cols": 4,
            "mines": [{"row": 1, "col": 1}, {"row": 1, "col": 4}],
            "first_click": {"row": 1, "col": 3},
        }
    )
    assert opened["ok"] is True
    mine = classify(session, {"kind": "flag", "at": {"row": 1, "col": 1}})
    assert mine["label"] == "supported"
    undone = classify(session, {"kind": "flag", "at": {"row": 1, "col": 1}})
    # Unflag of a must-mine cell is not a proved unflag, and is not a misflag
    # (misflag is only a flag placed on a must-safe hidden cell).
    assert undone["label"] == "lucky"


def test_unflag_of_an_uncertain_cell_is_lucky(session):
    opened = session._raw(
        {
            "op": "new",
            "rows": 1,
            "cols": 3,
            "mines": [{"row": 1, "col": 1}],
            "first_click": {"row": 1, "col": 2},
        }
    )
    assert opened["ok"] is True
    placed = classify(session, {"kind": "flag", "at": {"row": 1, "col": 3}})
    assert placed["label"] == "lucky"
    removed = classify(session, {"kind": "flag", "at": {"row": 1, "col": 3}})
    assert removed["label"] == "lucky"


def test_wide_frontier_is_proved_by_sat(session):
    cols = 60
    mines = [{"row": 1, "col": col} for col in range(1, cols + 1)]
    mines += [{"row": 5, "col": col} for col in range(1, cols + 1)]
    opened = session._raw(
        {
            "op": "new",
            "rows": 6,
            "cols": cols,
            "mines": mines,
            "first_click": {"row": 3, "col": 1},
        }
    )
    assert opened["ok"] is True
    result = classify(session, {"kind": "flag", "at": {"row": 1, "col": 1}})
    assert result["label"] == "supported"
    assert result["sat_status"] == "ok"
    assert result["sat_open_count"] >= 0
    assert result["status_after"] == "playing"


def test_already_open_is_illegal_and_the_board_stays(session):
    session.new_fixture(TEXTBOOK)
    before = session.forced()["actions"]
    result = classify(session, {"kind": "open", "at": {"row": 1, "col": 2}})
    assert result["label"] == "illegal"
    assert session.forced()["actions"] == before
    assert FORCED_OPEN in before


def test_missing_call_is_format_and_does_not_move(session):
    session.new_fixture(TEXTBOOK)
    before = session.forced()["actions"]
    result = classify(session, None)
    assert result["label"] == "format"
    assert result["action"] is None
    assert session.forced()["actions"] == before


def test_missing_call_does_not_move(session):
    session.new_fixture(TEXTBOOK)
    result = classify(session, None)
    assert result["label"] == "format"
    assert FORCED_OPEN in session.forced()["actions"]
    follow = classify(session, {"kind": "open", "at": {"row": 3, "col": 1}})
    assert follow["label"] == "supported"
    assert follow["status_after"] == "won"
