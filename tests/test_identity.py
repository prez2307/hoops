import math
from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from film.domain.types import Anchor, AnchorPoint, Position
from film.vision.camera import View, to_pixel
from film.vision.identity import identify, join, pull
from film.vision.looks import anchor_times, chain, numbers, sides
from film.vision.track import follow_people
from tests.test_track import camera, film

WIDTH = 1920  # of the pictures from `camera`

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
    numbers: dict[str, str] | None = None,
    **where: tuple[float, float],
) -> Anchor:
    """A look at players standing at these places. `numbers` is what is read on each id's mark."""
    view = min(views, key=lambda v: abs(v.t - t))
    read = numbers or {}
    return Anchor(
        t,
        [
            AnchorPoint(name, "light", read.get(name), to_pixel(view, (*at, 0)), sure)
            for name, at in where.items()
        ],
        None,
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
    out = chain([first, second], WIDTH)
    assert [a.t for a in out] == [0, 1.5, 3]
    assert out[2].players[0].id == "W2" == out[2].holder == out[1].holder
    other = out[2].players[1].id
    assert other != "W2" and other in {p.id for p in out[1].players}


def test_a_near_tie_on_the_shared_frame_gives_new_ids() -> None:
    rng = np.random.default_rng(3)
    wrong = joined = 0
    for gap in (10, 15, 20, 30) * 50:
        spots = rng.normal(0, 8, (4, 2)) + [(500, 500), (500 + gap, 500)] * 2
        a, b, p, q = (mark(i, x=x, y=y) for i, (x, y) in zip("ABPQ", spots, strict=True))
        after = chain(
            [[Anchor(0, [a, b], None)], [Anchor(0, [p, q], None), Anchor(1, [p], None)]], WIDTH
        )
        name = after[1].players[0].id
        wrong += name == "B"
        joined += name == "A"
    assert wrong <= 1 and joined > 0


def test_numbers_anywhere_in_the_requests_settle_a_near_tie() -> None:
    first = [
        Anchor(t, [mark("A", number="3", x=500), mark("B", number="5", x=510)], None)
        for t in (0, 1)
    ] + [Anchor(2, [mark("A", x=500), mark("B", x=510)], None)]
    second = [Anchor(2, [mark("P", x=503), mark("Q", x=507)], None)] + [
        Anchor(t, [mark("P", number="5", x=500), mark("Q", number="3", x=900)], None)
        for t in (3, 4)
    ]
    assert [p.id for p in chain([first, second], WIDTH)[-1].players] == ["B", "A"]


def test_a_missing_players_id_is_not_given_to_somebody_near() -> None:
    first = [
        Anchor(0, [mark("A", number="12", x=500)], None),
        Anchor(1.5, [mark("A", x=500)], None),
    ]
    near = [Anchor(1.5, [mark("P", x=555)], None), Anchor(3, [mark("P", number="23", x=600)], None)]
    assert chain([first, near], WIDTH)[-1].players[0].id != "A"


def test_side_and_number_settle_a_crowded_shared_frame() -> None:
    a = Anchor(0, [mark("A", "light", "3", x=500), mark("B", "dark", "5", x=510)], None)
    b = Anchor(0, [mark("P", "dark", "5", x=503), mark("Q", "light", "3", x=507)], None)
    later = Anchor(1.5, [mark("P", "dark"), mark("Q", "light", x=99)], None)
    assert [p.id for p in chain([[a], [b, later]], WIDTH)[1].players] == ["B", "A"]


def test_a_failed_request_starts_new_ids() -> None:
    out = chain([[Anchor(0, [mark("W1")], None)], [], [Anchor(9, [mark("W1")], None)]], WIDTH)
    assert out[0].players[0].id != out[1].players[0].id


def test_a_number_only_the_second_reading_has_is_kept() -> None:
    first, again = Anchor(0, [mark("A")], None), Anchor(0, [mark("P", number="3")], None)
    (shared,) = chain([[first], [again]], WIDTH)
    assert [(p.id, p.number) for p in shared.players] == [("A", "3")]


def test_two_ids_never_land_on_one_player_of_a_shared_frame() -> None:
    first = Anchor(0, [mark("A", "light", "3", x=500)], None)
    # Another side and number, so not the same id, but on the same spot. Q stands clear of it.
    again = Anchor(0, [mark("P", "dark", "5", x=510), mark("Q", "dark", x=900)], None)
    (shared,) = chain([[first], [again]], WIDTH)
    assert [p.px[0] for p in shared.players] == [500, 900]


def test_two_answers_on_who_holds_the_ball_are_no_answer() -> None:
    both = [mark("A", x=100), mark("B", x=900)]
    for one, two, holder in (("A", "B", None), ("A", "A", "A"), ("A", None, "A"), (None, "B", "B")):
        (shared,) = chain([[Anchor(0, both, None, one)], [Anchor(0, both, None, two)]], WIDTH)
        assert shared.holder == holder


# --- Tracks onto players


def left(t: float) -> tuple[float, float]:
    return 14 + 4 * t, 24


def right(t: float) -> tuple[float, float]:
    return 38 - 4 * t, 26


def exchange(t: float, views: list[View], swap: bool, read: bool = True) -> Anchor:
    """A look at `left`, who wears 12, and `right`, who wears 23, with their ids exchanged or
    not. The numbers are always right."""
    a, b = ("B", "A") if swap else ("A", "B")
    return anchor(
        t, views, numbers={a: "12", b: "23"} if read else None, **{a: left(t), b: right(t)}
    )


def swapped(views: list[View]) -> dict[int, list[Position]]:
    """Two tracks that change person at 3.0 s, where the players pass each other."""
    return {
        1: track(1, views, lambda t: left(t) if t < 3 else right(t)),
        2: track(2, views, lambda t: right(t) if t < 3 else left(t)),
    }


def steady(views: list[View]) -> dict[int, list[Position]]:
    return {1: track(1, views, left), 2: track(2, views, right)}


Pulled = tuple[dict[int, list[Position]], dict[int, str], list[Anchor]]


def pulled(tracks: dict[int, list[Position]], looks: list[Anchor], views: list[View]) -> Pulled:
    out, names, looks = pull(tracks, looks, views)
    assert len(set(names.values())) == len(names) and set(names) <= set(out)
    assert all(p.track == i for i, points in out.items() for p in points)
    assert all(a.t < b.t for points in out.values() for a, b in pairwise(points))
    return out, names, looks


def by_name(result: Pulled) -> dict[str, list[Position]]:
    return {name: result[0][i] for i, name in result[1].items()}


def by_number(result: Pulled) -> dict[str | None, list[Position]]:
    """The paths of the players whose number is known, by a roster of 12 and 23."""
    _, _, looks = result
    found = numbers(looks, sides(looks), {"home": {"12", "23"}})
    return {found[name]: path for name, path in by_name(result).items() if found[name]}


def far_off(points: list[Position], path: Path) -> list[float]:
    return [p.t for p in points if math.dist((p.x, p.y), path(p.t)) > 1]


def test_anchor_undoes_a_swap() -> None:
    views = camera(6)
    looks = [exchange(t, views, False) for t in (0, 0.7, 1.5, 4.5, 5.2, 5.8)]
    out = by_number(pulled(swapped(views), looks, views))
    assert set(out) == {"12", "23"} and all(len(points) == 91 for points in out.values())
    for name, path in (("12", left), ("23", right)):
        assert all(abs(t - 3) <= 0.3 for t in far_off(out[name], path))


def test_ids_alone_do_not_name_a_player_after_a_crossing() -> None:
    views = camera(6)
    # Either the track or Astra's ids changed person, and without a number nobody can say which.
    for tracks, swap in ((swapped(views), False), (steady(views), True)):
        looks = [exchange(t, views, swap and t > 3, read=False) for t in (0, 1.5, 4.5, 5.8)]
        out = by_name(pulled(tracks, looks, views))
        assert len(out) == 4
        for name, path in (("A", left), ("B", right)):
            assert all(abs(t - 3) <= 0.3 for t in far_off(out[name], path))
            assert out[name][-1].t < 3.3
    looks = [exchange(t, views, False, read=False) for t in (0, 1.5, 4.5, 5.8)]
    assert len(by_name(pulled(steady(views), looks, views))) == 2


@pytest.mark.parametrize("swaps", [(4.5, 6, 7.5, 9), (4.5,), (4.5, 4.8), (9,), ()])
def test_a_number_read_beats_an_exchanged_id(swaps: tuple[float, ...]) -> None:
    views = camera(10)
    looks = [exchange(t, views, t in swaps) for t in (0, 0.7, 1.5, 4.5, 4.8, 6, 7.5, 9)]
    out = by_number(pulled(steady(views), looks, views))
    assert set(out) == {"12", "23"}
    assert not far_off(out["12"], left) and not far_off(out["23"], right)
    assert all(len(points) == 151 for points in out.values())


def test_after_a_crossing_without_a_look_a_player_is_a_guess() -> None:
    views = camera(6)
    # The tracks change person at 3.0 s, and nobody looks after that, or before it.
    for times, doubted in (((0, 0.7, 1.5), (2.5, 6.1)), ((4.5, 5.2, 5.8), (-1, 3.5))):
        result = pulled(swapped(views), [exchange(t, views, False) for t in times], views)
        out = by_number(result)
        assert set(out) == {"12", "23"}
        for path in out.values():
            assert len(path) == 91
            assert not any(p.seen for p in path if doubted[0] < p.t < doubted[1])
            assert all(p.seen for p in path if times[0] <= p.t <= times[-1])


@pytest.mark.parametrize("after", [(4.5,), (4.5, 5.2, 5.8)])
def test_numbers_tell_when_track_and_id_both_change_person(after: tuple[float, ...]) -> None:
    views = camera(6)
    looks = [exchange(t, views, t > 3) for t in (0, 0.7, 1.5, *after)]
    out = by_number(pulled(swapped(views), looks, views))
    for name, path in (("12", left), ("23", right)):
        assert all(abs(t - 3) <= 0.3 for t in far_off(out[name], path))


def test_an_id_alone_does_not_connect_tracks_that_broke_in_a_crowd() -> None:
    views = camera(6)
    tracks = {
        1: track(1, views, left, end=2.6),
        2: track(2, views, right, end=2.6),
        3: track(3, views, left, start=3.6),
        4: track(4, views, right, start=3.6),
    }
    times = (0, 0.7, 1.5, 4.5, 5.2, 5.8)
    looks = [exchange(t, views, t > 3, read=False) for t in times]
    out = by_name(pulled(tracks, looks, views))
    assert len(out) == 4 and not far_off(out["A"], left) and not far_off(out["B"], right)
    # With numbers each player is whole, whatever the ids.
    looks = [exchange(t, views, t > 3) for t in times]
    result = pulled(tracks, looks, views)
    known = numbers(result[2], sides(result[2]), {"home": {"12", "23"}})
    by_track = {i: known[name] for i, name in result[1].items()}
    assert len(set(join(result[0], dict.fromkeys(by_track, "home"), by_track).values())) == 2


def test_one_misread_does_not_break_a_player() -> None:
    views = camera(6)
    looks = [exchange(t, views, False) for t in (0, 0.7, 1.5, 4.5, 5.2)]
    looks[3] = anchor(4.5, views, numbers={"A": "20", "B": "23"}, A=left(4.5), B=right(4.5))
    out = by_number(pulled(steady(views), looks, views))
    assert all(len(points) == 91 for points in out.values()) and not far_off(out["12"], left)


def test_unsure_anchor_never_overrides_a_clean_track() -> None:
    views = camera(5)
    tracks = {1: track(1, views, lambda t: (15, 25)), 2: track(2, views, lambda t: (30, 25))}
    looks = [
        anchor(1.5, views, A=(15, 25), B=(30, 25)),
        anchor(3, views, sure=False, A=(30, 25), B=(15, 25)),
    ]
    out = by_name(pulled(tracks, looks, views))
    assert not far_off(out["A"], lambda t: (15, 25)) and not far_off(out["B"], lambda t: (30, 25))


def test_unsure_anchor_does_not_cut_tracks_that_met() -> None:
    views = camera(6)
    looks = [
        anchor(1.5, views, A=left(1.5), B=right(1.5)),
        anchor(4.5, views, sure=False, B=left(4.5), A=right(4.5)),
    ]
    out = by_name(pulled(steady(views), looks, views))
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
    out = by_name(pulled(tracks, looks, views))
    assert not far_off(out["A"], lambda t: (15, 25)) and not far_off(out["B"], lambda t: (35, 25))


def test_anchor_adds_a_player_the_detector_missed() -> None:
    views = camera(4)
    tracks = {1: track(1, views, lambda t: (15, 25))}
    looks = [anchor(t, views, A=(15, 25), B=(25 + t, 30)) for t in (0, 1.5, 3)]
    out = by_name(pulled(tracks, looks, views))
    marks = [p for p in out["B"] if p.seen]
    guesses = [p for p in out["B"] if not p.seen]
    assert [p.t for p in marks] == [0, 1.5, 3] and len(guesses) == 44
    assert not far_off(out["B"], lambda t: (25 + t, 30))
    assert min(p.err_ft for p in guesses) > max(p.err_ft for p in marks) > 0.3
    # The same with nobody tracked at all.
    alone = by_name(pulled({}, looks, views))["B"]
    assert 40 <= len(alone) <= 50 and all(b.t - a.t < 0.1 for a, b in pairwise(alone))


def test_no_position_from_an_anchor_without_a_camera() -> None:
    views = camera(4, lost=(1, 2))
    looks = [anchor(1.5, camera(4), B=(25, 30))]
    out, names, _ = pulled({}, looks, views)
    assert out == {} and names == {}


def test_a_person_astra_never_marks_is_left_out() -> None:
    views = camera(6)
    tracks = {1: track(1, views, lambda t: (15, 25)), 2: track(2, views, lambda t: (30, 25))}
    out, names, _ = pulled(tracks, [anchor(t, views, A=(15, 25)) for t in (0.5, 2, 3.5, 5)], views)
    assert set(out) == {1} and names == {1: "A"}
    # Four looks within a second say too little.
    out, *_ = pulled(tracks, [anchor(t, views, A=(15, 25)) for t in (2, 2.3, 2.6, 2.9)], views)
    assert set(out) == {1, 2}


def test_a_player_astra_stops_marking_is_kept() -> None:
    views = camera(12)
    tracks = {1: track(1, views, lambda t: (15, 25)), 2: track(2, views, lambda t: (18, 25))}
    looks = [
        anchor(t, views, A=(15, 25), B=(18, 25)) if t < 6 else anchor(t, views, A=(15, 25))
        for t in (0, 1.5, 3, 4.5, 6, 7.5, 9, 10.5)
    ]
    out, names, _ = pulled(tracks, looks, views)
    assert sum(len(points) for points in out.values()) == 2 * 181
    assert names[1] == "A" and "B" in names.values()


def test_track_works_with_no_anchors() -> None:
    views = camera(3)
    boxes, ankles = film([lambda t: (15, 25, 0), lambda t: (30, 25, 0)], views)
    tracks = follow_people(boxes, ankles, views)
    for looks in ([], [Anchor(1.5, [], None)]):
        out, names, _ = pulled(tracks, looks, views)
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
    out, names, _ = pulled(tracks, looks, views)
    # Nobody said who the middle piece is, so it has no name, and A is a guess meanwhile.
    assert names == {1: "A"} and set(out) == {1, 2} and out[2] == tracks[2]
    assert len(out[1]) == 61 and not far_off(out[1], path)
    assert all(p.seen == (p.t < 1.2 or p.t >= 2.3) for p in out[1])


def test_the_looks_come_back_with_the_ids_of_the_players() -> None:
    views = camera(6)
    looks = [exchange(t, views, t > 3) for t in (0, 0.7, 1.5, 4.5, 5.2)]
    looks[-1] = replace(looks[-1], holder="B")  # the id Astra had on the player with 12
    _, _, after = pulled(steady(views), looks, views)
    assert all({p.id: p.number for p in a.players} == {"A": "12", "B": "23"} for a in after)
    assert after[-1].holder == "A"


def test_identify_chains_requests_and_gives_sides_and_numbers_by_track() -> None:
    views = camera(6)
    # The ids are the other way round in the second request, which reads no numbers.
    groups = [
        [exchange(t, views, False) for t in (0, 0.5, 1, 1.5)],
        [exchange(t, views, True, read=False) for t in (1.5, 2, 4.5, 5.2)],
    ]
    tracks = steady(views) | {3: track(3, views, lambda t: (70, 45), end=1)}  # nobody marks him
    roster = {"home": {"12", "23"}}
    people, side, number, looks, who = identify(tracks, groups, views, roster)
    assert set(people) == {1, 2, 3}
    assert number == {1: "12", 2: "23", 3: None}
    assert side == {1: "home", 2: "home", 3: "other"}
    assert set(who) == {1, 2} and set(who.values()) == {p.id for p in looks[0].players}
    assert [a.t for a in looks] == [0, 0.5, 1, 1.5, 2, 4.5, 5.2]
    for look in looks:
        assert {p.id: p.px for p in look.players} == {
            p.id: p.px for p in exchange(look.t, views, False).players
        }


def test_identify_names_nobody_without_a_camera() -> None:
    tracks = {1: track(1, camera(1), left)}
    look = Anchor(0, [mark("A", number="12")], None, "A")
    assert identify(tracks, [[look], [look]], [], None) == (tracks, {1: "other"}, {1: None}, [], {})


# --- Sides and numbers


def test_lighter_shirts_are_home_and_a_split_vote_is_unknown() -> None:
    looks = reads("A", "light", None, None) + reads("A", "dark", None)
    looks += reads("B", "dark", None) + reads("C", "dark", None) + reads("C", "light", None)
    assert sides(looks) == {"A": "home", "B": "away", "C": "other"}


def test_same_number_on_both_teams_stays_separate() -> None:
    looks = reads("A", "light", *["12"] * 5) + reads("B", "dark", *["12"] * 5)
    who = sides(looks)
    found = numbers(looks, who, None)
    assert found == {"A": "12", "B": "12"}
    tracks = {1: still(1, 0, 3), 2: still(2, 5, 8)}
    assert join(tracks, {1: who["A"], 2: who["B"]}, {1: "12", 2: "12"}) == {1: 1, 2: 2}


def test_number_not_on_the_roster_is_unknown() -> None:
    roster = {"home": {"12", "23"}}
    assert numbers(reads("A", "light", *["84"] * 5), {"A": "home"}, roster) == {"A": None}
    # A side with no roster is read without one.
    assert numbers(reads("B", "dark", *["84"] * 5), {"B": "away"}, roster) == {"B": "84"}


def test_a_roster_needs_fewer_reads() -> None:
    looks = reads("A", "light", "23", "20", "23", "23", "23")
    assert numbers(looks, {"A": "home"}, None) == {"A": None}
    assert numbers(looks, {"A": "home"}, {"home": {"12", "23"}}) == {"A": "23"}
    # A number off the roster still speaks against the others.
    looks = reads("A", "light", *["84"] * 3, *["23"] * 3)
    assert numbers(looks, {"A": "home"}, {"home": {"12", "23"}}) == {"A": None}
    one = reads("A", "light", "23", "23")
    assert numbers(one, {"A": "home"}, {"home": {"12", "23"}}) == {"A": None}


@pytest.mark.parametrize(
    "looks, number",
    [
        (reads("A", "light", *["23"] * 4), None),
        (reads("A", "light", *["23"] * 5), "23"),
        (reads("A", "light", *["23"] * 9, sure=False), None),
        (reads("A", "light", *["23"] * 10, sure=False), "23"),
        (reads("A", "light", *["23"] * 5, *["20"] * 3), None),
    ],
)
def test_without_a_roster_five_agreeing_reads_are_needed(
    looks: list[Anchor], number: str | None
) -> None:
    assert numbers(looks, {"A": "home"}, None) == {"A": number}


def test_two_players_in_one_picture_cannot_share_a_number() -> None:
    looks = [Anchor(i, [mark("A", number="4"), mark("B", number="4")], None) for i in range(5)]
    who = {"A": "home", "B": "home"}
    assert numbers(looks, who, None) == {"A": None, "B": None}
    looks += reads("A", "light", "4")  # six against five
    assert numbers(looks, who, None) == {"A": None, "B": None}
    looks += reads("A", "light", *["4"] * 4)  # ten against five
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
