import json
from pathlib import Path

from tools.compare import compare

KEY = json.loads((Path(__file__).parent / "fixtures/hazen_key_3720.json").read_text())


def _app() -> list[dict]:
    blank = {"to": None, "result": None, "value": None}
    return [{**blank, **e} for e in KEY["events"]]


def test_the_key_against_itself_is_perfect() -> None:
    score = compare(KEY, _app())
    assert score["F1"] == score["F1 with right players"] == 1.0
    assert not score["missed"] and not score["invented"]


def test_a_wrong_name_a_late_play_and_an_invented_one_each_cost() -> None:
    app = _app()
    app[1]["by"] = "24"  # found, wrong player
    app[4]["t"] += 1.5  # too late: missed, and invented
    app.append({**app[-2], "type": "steal"})
    score = compare(KEY, app)
    n = score["in the key"]
    assert (score["found"], score["right players"]) == (n - 1, n - 2)
    assert (len(score["missed"]), len(score["invented"])) == (1, 2)


def test_leaving_out_the_unclear_plays_costs_nothing() -> None:
    app = [e for e in _app() if not e.get("maybe")]
    assert compare(KEY, app)["F1"] == 1.0
