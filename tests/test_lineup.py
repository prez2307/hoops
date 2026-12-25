"""Which player each piece of a track is, from the numbers in play."""

from film.domain.types import Anchor, AnchorPoint, Position
from film.vision.lineup import name_pieces

HOME = dict.fromkeys(range(1, 9), "home")


def still(track: int, start: float, end: float, x: float = 20, seen: bool = True) -> list[Position]:
    return [
        Position(start + i * 0.1, track, x, 25, 0.5, True, seen, None)
        for i in range(round((end - start) * 10) + 1)
    ]


def reads(
    track: int, t: float, *numbers: str, side: str = "light", sure: bool = True
) -> list[Anchor]:
    return [
        Anchor(t + i / 10, [AnchorPoint(str(track), side, n, (0, 0), sure)], None)
        for i, n in enumerate(numbers)
    ]


def test_a_short_piece_is_named_by_one_read_when_the_number_is_in_play() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 9, 12, x=50), 3: still(3, 13, 14, x=50)}
    looks = reads(1, 0, *["12"] * 5) + reads(2, 9, "12", sure=False)
    # Nobody read the last piece.
    assert name_pieces(tracks, HOME, looks, None) == {1: "12", 2: "12"}


def test_a_number_read_too_seldom_is_not_in_play() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 0, 3, x=40)}
    # A misread that keeps coming back, beside a number that is read all the time.
    looks = reads(1, 0, *["12"] * 30) + reads(2, 0, *["17"] * 6)
    assert name_pieces(tracks, HOME, looks, None) == {1: "12"}
    assert name_pieces(tracks, HOME, reads(1, 0, *["12"] * 4), None) == {}


def test_somebody_who_comes_on_later_is_in_play_then() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 200, 203), 3: still(3, 201, 204, x=50)}
    looks = reads(1, 0, *["12"] * 30) + reads(2, 200, *["17"] * 6) + reads(3, 201, "12")
    assert name_pieces(tracks, HOME, looks, None) == {1: "12", 2: "17"}


def test_one_player_is_never_in_two_places() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 2, 6)}
    looks = reads(1, 0, *["12"] * 5) + reads(2, 3, "12")
    assert name_pieces(tracks, HOME, looks, None) == {1: "12"}
    # As likely the one as the other: neither.
    looks = reads(1, 0, *["12"] * 4) + reads(2, 3, *["12"] * 4)
    assert name_pieces(tracks, HOME, looks, None) == {}


def test_nobody_runs_faster_than_a_sprint() -> None:
    looks = reads(1, 0, *["12"] * 5) + reads(2, 4, "12")
    far = {1: still(1, 0, 3), 2: still(2, 3.5, 6, x=60)}
    assert name_pieces(far, HOME, looks, None) == {1: "12"}
    near = {1: still(1, 0, 3), 2: still(2, 3.5, 6, x=30)}
    assert name_pieces(near, HOME, looks, None) == {1: "12", 2: "12"}


def test_reads_that_disagree_name_nobody() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 0, 3, x=40), 3: still(3, 5, 6, x=30)}
    looks = reads(1, 0, *["12"] * 5) + reads(2, 0, *["23"] * 5) + reads(3, 5, "12", "23")
    assert name_pieces(tracks, HOME, looks, None) == {1: "12", 2: "23"}


def test_the_teams_may_wear_the_same_number() -> None:
    tracks = {1: still(1, 0, 3), 2: still(2, 0, 3)}
    looks = reads(1, 0, *["12"] * 5) + reads(2, 0, *["12"] * 5, side="dark")
    assert name_pieces(tracks, {1: "home", 2: "away"}, looks, None) == {1: "12", 2: "12"}
    # Without a side nobody is named.
    assert name_pieces(tracks, {1: "home", 2: "other"}, looks, None) == {1: "12"}


def test_a_number_that_is_not_on_the_roster_is_a_misread() -> None:
    looks = reads(1, 0, *["84"] * 9)
    assert name_pieces({1: still(1, 0, 3)}, HOME, looks, {"home": {"12"}}) == {}
    assert name_pieces({1: still(1, 0, 3)}, HOME, looks, {"away": {"12"}}) == {1: "84"}


def test_guesses_do_not_put_a_player_in_two_places() -> None:
    guessed = still(1, 0, 3) + still(1, 3.1, 6, seen=False)
    tracks = {1: guessed, 2: still(2, 4, 8, x=25)}
    looks = reads(1, 0, *["12"] * 5) + reads(2, 5, "12")
    assert name_pieces(tracks, HOME, looks, None) == {1: "12", 2: "12"}
