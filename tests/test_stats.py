"""The box score, counted from plays."""

from typing import Any

from film.domain.stats import stats
from film.domain.types import Event


def event(t: float, kind: Any, side: Any, number: str | None = None, **more: Any) -> Event:
    base: dict[str, Any] = dict.fromkeys(("track", "result", "value", "x", "y", "to_track"))
    base |= {"confidence": 0.9, "status": "auto", "id": int(t * 10), "number": number}
    return Event(t=t, type=kind, side=side, **(base | more))


def shot(t: float, side: Any, number: str | None, value: int, made: bool, **more: Any) -> Event:
    return event(t, "shot", side, number, value=value, result="make" if made else "miss", **more)


def test_a_box_score() -> None:
    found = stats(
        [
            event(1, "pass", "home", "3", to_number="11"),
            shot(3, "home", "11", 3, True, x=5.0, y=2.0),
            event(5, "turnover", "away", "20"),
            event(5.5, "steal", "home", "3"),  # the same loss
            shot(8, "home", "3", 2, False, x=6.0, y=25.0),
            event(9, "rebound", "home", "11"),
            shot(10, "home", None, 2, True, track=7),  # Astra read no number, the circle has one
            event(12, "steal", "home", "11"),  # nobody wrote down who lost it
            shot(15, "home", "11", 1, True),
            shot(16, "home", "11", 1, False),
            event(17, "rebound", "away", "20"),
            shot(20, "away", "20", 2, True, status="needs_review"),
            event(21, "shot", "away", "20", result="make"),
        ],
        {7: "14"},
        ["home", "away", "home", None],
    )
    home, away = found.teams
    assert (home.points, home.fg, home.fg_tried, home.threes, home.threes_tried) == (6, 2, 3, 1, 1)
    assert (home.ft, home.ft_tried, home.off_rebounds, home.steals) == (1, 2, 1, 2)
    assert (home.possessions, away.possessions) == (2, 1)
    assert (away.points, away.turnovers, away.def_rebounds) == (0, 2, 1)
    assert {p.number: p.points for p in home.players} == {"11": 4, "14": 2, "3": 0}
    assert {p.number: p.turnovers for p in away.players} == {"20": 1, None: 1}
    assert next(p for p in home.players if p.number == "3").assists == 1
    # Unsure plays and shots without a result or a value count for nothing.
    assert found.to_check == 2
    assert [p.zone for p in found.plays if p.event.type == "shot"][:2] == ["corner3", "rim"]


def test_a_steal_before_its_turnover_is_one_loss_with_a_name() -> None:
    found = stats([event(5, "steal", "home", "3"), event(5.5, "turnover", "away", "20")], {}, [])
    assert [(p.number, p.turnovers) for p in found.teams[1].players] == [("20", 1)]


def test_findings_name_their_plays() -> None:
    made = [shot(t, "away", "4", 2, True, x=80.0, y=25.0) for t in range(1, 11)]
    found = stats([shot(0.5, "home", "1", 2, True), *made], {}, [])
    titles = {f.title: f.events for f in found.findings}
    assert titles["Dark shirts went on a 20-0 run"] == [e.id for e in made]
    assert "Dark shirts: the scoring runs through #4" in titles
    assert "Dark shirts shoot mostly at the rim" in titles
    assert not any(title.startswith("Light") for title in titles)  # one shot says nothing
