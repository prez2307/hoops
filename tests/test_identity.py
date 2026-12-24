import math
from collections.abc import Callable
from itertools import pairwise

import pytest

from film.domain.types import Anchor, AnchorPoint, Position
from film.vision.camera import View, to_pixel
from film.vision.identity import anchor_times, chain, join, numbers, pull, sides
from film.vision.track import follow_people
from tests.test_track import STEP, camera, film

Path = Callable[[float], tuple[float, float]]


def track(
    number: int, views: list[View], path: Path, start: float = 0, end: float = 99
) -> list[Position]:
    return [
        Position(v.t, number, *path(v.t), 1.0, True, True, to_pixel(v, (*path(v.t), 0)))
        for v in views[::4]
        if start <= v.t < end
    ]


def anchor(
    t: float,
    views: list[View],
    sure: bool = True,
    holder: str | None = None,
    **where: tuple[float, float],
) -> Anchor:
    view = min(views, key=lambda v: abs(v.t - t))
    return Anchor(
        t,
        [
            AnchorPoint(name, "light", None, to_pixel(view, (*at, 0)), sure)
            for name, at in where.items()
        ],
        None,
        holder,
    )


def mark(name: str, side: str = "light", number: str | None = None, sure: bool = True, x: float = 0,
         y: float = 500) -> AnchorPoint:  # fmt: skip
    return AnchorPoint(name, side, number, (x, y), sure)


def reads(name: str, side: str, *values: str | None, sure: bool = True) -> list[Anchor]:
    return [Anchor(i * 1.5, [mark(name, side, v, sure)], None) for i, v in enumerate(values)]


# --- When to look


def test_looks_come_in_fours_that_share_a_frame() -> None:
    groups = anchor_times(0, 12, [])
    assert groups == [[0, 1.5, 3, 4.5], [4.5, 6, 7.5, 9], [9, 10.5]]
    assert anchor_times(3, 4, []) == [[3]] and anchor_times(3, 3, []) == []


def test_looks_are_closer_together_in_a_crowd() -> None:
    times = sorted({t for group in anchor_times(0, 6, [(2, 3)]) for t in group})
    assert times == [0, 1.5, 2, 2.3, 2.6, 2.9, 3.2, 4.7]


# --- One set of ids


def test_ids_carry_across_requests() -> None:
    first = [Anchor(0, [mark("W2", x=300)], None), Anchor(1.5, [mark("W2", x=400)], None)]
    second = [
        Anchor(1.5, [mark("W2", x=900), mark("W4", x=410)], None, "W4"),
        Anchor(3, [mark("W4", x=500), mark("W2", x=950)], None, "W4"),
    ]
    out = chain([first, second])
    assert [a.t for a in out] == [0, 1.5, 3]
    assert out[2].players[0].id == "W2" == out[2].holder == out[1].holder
    other = out[2].players[1].id
    assert other != "W2" and other in {p.id for p in out[1].players}


def test_side_and_number_settle_a_crowded_shared_frame() -> None:
    a = Anchor(0, [mark("A", "light", "3", x=500), mark("B", "dark", "5", x=510)], None)
    b = Anchor(0, [mark("P", "dark", "5", x=503), mark("Q", "light", "3", x=507)], None)
    later = Anchor(1.5, [mark("P", "dark"), mark("Q", "light", x=99)], None)
    assert [p.id for p in chain([[a], [b, later]])[1].players] == ["B", "A"]


def test_a_failed_request_starts_new_ids() -> None:
    out = chain([[Anchor(0, [mark("W1")], None)], [], [Anchor(9, [mark("W1")], None)]])
    assert out[0].players[0].id != out[1].players[0].id


def test_two_answers_on_who_holds_the_ball_are_no_answer() -> None:
    both = [mark("A", x=100), mark("B", x=900)]
    assert chain([[Anchor(0, both, None, "A")], [Anchor(0, both, None, "B")]])[0].holder is None


# --- Tracks onto players


def left(t: float) -> tuple[float, float]:
    return 14 + 4 * t, 24


def right(t: float) -> tuple[float, float]:
    return 38 - 4 * t, 26


def swapped(views: list[View]) -> dict[int, list[Position]]:
    """Two tracks that change person at 3.0 s, where the players pass each other."""
    return {
        1: track(1, views, lambda t: left(t) if t < 3 else right(t)),
        2: track(2, views, lambda t: right(t) if t < 3 else left(t)),
    }


def by_name(
    result: tuple[dict[int, list[Position]], dict[int, str]],
) -> dict[str, list[Position]]:
    tracks, names = result
    assert len(set(names.values())) == len(names) and set(names) <= set(tracks)
    assert all(p.track == i for i, points in tracks.items() for p in points)
    return {name: tracks[i] for i, name in names.items()}


def far_off(points: list[Position], path: Path) -> list[float]:
    return [p.t for p in points if math.dist((p.x, p.y), path(p.t)) > 1]


def test_anchor_undoes_a_swap() -> None:
    views = camera(6)
    looks = [anchor(t, views, A=left(t), B=right(t)) for t in (1.5, 4.5)]
    out = by_name(pull(swapped(views), looks, views))
    assert set(out) == {"A", "B"} and all(len(points) == 91 for points in out.values())
    for name, path in (("A", left), ("B", right)):
        assert all(abs(t - 3) <= 0.3 for t in far_off(out[name], path))


def test_unsure_anchor_never_overrides_a_clean_track() -> None:
    views = camera(5)
    tracks = {1: track(1, views, lambda t: (15, 25)), 2: track(2, views, lambda t: (30, 25))}
    looks = [
        anchor(1.5, views, A=(15, 25), B=(30, 25)),
        anchor(3, views, sure=False, A=(30, 25), B=(15, 25)),
    ]
    out = by_name(pull(tracks, looks, views))
    assert not far_off(out["A"], lambda t: (15, 25)) and not far_off(out["B"], lambda t: (30, 25))


def test_unsure_anchor_does_not_cut_tracks_that_met() -> None:
    views = camera(6)
    tracks = {1: track(1, views, left), 2: track(2, views, right)}
    looks = [
        anchor(1.5, views, A=left(1.5), B=right(1.5)),
        anchor(4.5, views, sure=False, B=left(4.5), A=right(4.5)),
    ]
    out = by_name(pull(tracks, looks, views))
    assert not far_off(out["A"], left) and not far_off(out["B"], right)


def test_ids_astra_swapped_are_put_right_where_no_swap_was_possible() -> None:
    views = camera(9)
    # B's track broke and starts again late, so by itself it would follow the wrong id.
    tracks = {
        1: track(1, views, lambda t: (15, 25)),
        2: track(2, views, lambda t: (35, 25), end=4),
        3: track(3, views, lambda t: (35, 25), start=6.6),
    }
    looks = [anchor(t, views, A=(15, 25), B=(35, 25)) for t in (0, 1.5, 3, 4.5, 6)]
    looks += [anchor(7.5, views, B=(15, 25), A=(35, 25))]
    out = by_name(pull(tracks, looks, views))
    assert not far_off(out["A"], lambda t: (15, 25)) and not far_off(out["B"], lambda t: (35, 25))


def test_anchor_adds_a_player_the_detector_missed() -> None:
    views = camera(4)
    tracks = {1: track(1, views, lambda t: (15, 25))}
    looks = [anchor(t, views, A=(15, 25), B=(25 + t, 30)) for t in (0, 1.5, 3)]
    out = by_name(pull(tracks, looks, views))
    marks = [p for p in out["B"] if p.seen]
    guesses = [p for p in out["B"] if not p.seen]
    assert [p.t for p in marks] == [0, 1.5, 3] and len(guesses) == 44
    assert not far_off(out["B"], lambda t: (25 + t, 30))
    assert min(p.err_ft for p in guesses) > max(p.err_ft for p in marks) > 0.3
    # The same with nobody tracked at all.
    alone = by_name(pull({}, looks, views))["B"]
    assert 40 <= len(alone) <= 50 and all(b.t - a.t < 0.1 for a, b in pairwise(alone))


def test_no_position_from_an_anchor_without_a_camera() -> None:
    views = camera(4, lost=(1, 2))
    looks = [anchor(1.5, camera(4), B=(25, 30))]
    assert pull({}, looks, views) == ({}, {})


def test_a_person_astra_never_marks_is_left_out() -> None:
    views = camera(6)
    tracks = {1: track(1, views, lambda t: (15, 25)), 2: track(2, views, lambda t: (30, 25))}
    looks = [anchor(t, views, A=(15, 25)) for t in (0.5, 2, 3.5, 5)]
    out, names = pull(tracks, looks, views)
    assert set(out) == {1} and names == {1: "A"}


def test_track_works_with_no_anchors() -> None:
    views = camera(3)
    boxes, ankles = film([lambda t: (15, 25, 0), lambda t: (30, 25, 0)], views)
    tracks = follow_people(boxes, ankles, views)
    for looks in ([], [Anchor(1.5, [], None)]):
        out, names = pull(tracks, looks, views)
        assert out == tracks and len(out) == 2 and names == {}
    assert sides([]) == {} and numbers([], {}, None) == {}
    assert join(tracks, {}, {}) == {1: 1, 2: 2}


def test_broken_track_becomes_one_player() -> None:
    views = camera(4)

    def path(t: float) -> tuple[float, float]:
        return 15 + 3 * t, 25

    tracks = {
        1: track(1, views, path, end=1.2),
        2: track(2, views, path, start=1.5, end=2.0),  # no look falls on this one
        3: track(3, views, path, start=2.3),
    }
    looks = [anchor(t, views, A=path(t)) for t in (0.6, 3)]
    out, names = pull(tracks, looks, views)
    assert names == {1: "A"} and set(out) == {1}
    assert len(out[1]) == 61 and not far_off(out[1], path)
    assert {round(p.t, 2) for p in out[1] if not p.seen} == {
        round(i * STEP, 2) for i in (18, 19, 20, 21, 22, 30, 31, 32, 33, 34)
    }


# --- Sides and numbers


def test_lighter_shirts_are_home_and_a_split_vote_is_unknown() -> None:
    looks = reads("A", "light", None, None) + reads("A", "dark", None)
    looks += reads("B", "dark", None) + reads("C", "dark", None) + reads("C", "light", None)
    assert sides(looks) == {"A": "home", "B": "away", "C": "other"}


def test_same_number_on_both_teams_stays_separate() -> None:
    looks = reads("A", "light", *["12"] * 3) + reads("B", "dark", *["12"] * 3)
    who = sides(looks)
    found = numbers(looks, who, None)
    assert found == {"A": "12", "B": "12"}
    tracks = {1: still(1, 0, 3), 2: still(2, 5, 8)}
    assert join(tracks, {1: who["A"], 2: who["B"]}, {1: "12", 2: "12"}) == {1: 1, 2: 2}


def test_number_not_on_the_roster_is_unknown() -> None:
    roster = {"home": {"12", "23"}}
    assert numbers(reads("A", "light", *["84"] * 5), {"A": "home"}, roster) == {"A": None}
    # A side with no roster is read without one.
    assert numbers(reads("B", "dark", *["84"] * 3), {"B": "away"}, roster) == {"B": "84"}


def test_a_roster_rules_out_misreads() -> None:
    looks = reads("A", "light", "23", "20", "23", "20")
    assert numbers(looks, {"A": "home"}, None) == {"A": None}
    assert numbers(looks, {"A": "home"}, {"home": {"12", "23"}}) == {"A": "23"}
    one = reads("A", "light", "23")
    assert numbers(one, {"A": "home"}, {"home": {"12", "23"}}) == {"A": None}


@pytest.mark.parametrize(
    "looks, number",
    [
        (reads("A", "light", "23", "23"), None),
        (reads("A", "light", "23", "23", "23"), "23"),
        (reads("A", "light", *["23"] * 5, sure=False), None),
        (reads("A", "light", *["23"] * 6, sure=False), "23"),
        (reads("A", "light", *["23"] * 3, *["20"] * 2), None),
    ],
)
def test_without_a_roster_three_agreeing_reads_are_needed(
    looks: list[Anchor], number: str | None
) -> None:
    assert numbers(looks, {"A": "home"}, None) == {"A": number}


def test_two_players_in_one_picture_cannot_share_a_number() -> None:
    looks = [Anchor(i, [mark("A", number="4"), mark("B", number="4")], None) for i in range(3)]
    who = {"A": "home", "B": "home"}
    assert numbers(looks, who, None) == {"A": None, "B": None}
    looks += reads("A", "light", "4")
    assert numbers(looks, who, None) == {"A": "4", "B": None}


# --- Players who come back


def still(number: int, start: float, end: float, x: float = 20) -> list[Position]:
    return [
        Position(start + i * 0.1, number, x, 25, 0.5, True, True, None)
        for i in range(round((end - start) * 10) + 1)
    ]


HOME = {1: "home", 2: "home", 3: "home"}


def test_long_absence_joins_when_number_and_side_match() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 9, 12, x=50), 3: still(3, 13, 14)}
    assert join(tracks, HOME, {1: "12", 2: "12", 3: "12"}) == {1: 1, 2: 1, 3: 3}


def test_impossible_speed_is_never_joined() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 3.5, 6, x=60)}
    assert join(tracks, HOME, {1: "12", 2: "12"}) == {1: 1, 2: 2}


def test_one_player_is_never_in_two_places() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 2, 6), 3: still(3, 8, 9)}
    assert join({1: still(1, 0, 3), 2: still(2, 3, 6)}, HOME, {1: "12", 2: "12"}) == {1: 1, 2: 2}
    # The third could be either of the first two, so it is neither.
    assert join(tracks, HOME, {1: "12", 2: "12", 3: "12"}) == {1: 1, 2: 2, 3: 3}


def test_players_who_cannot_be_told_apart_stay_separate() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 4, 6)}
    assert join(tracks, HOME, {1: None, 2: None}) == {1: 1, 2: 2}
    assert join(tracks, {1: "home", 2: "other"}, {1: "12", 2: "12"}) == {1: 1, 2: 2}
