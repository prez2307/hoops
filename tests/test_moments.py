"""Which moments are worth asking Astra about."""

from film.domain.types import Position
from film.vision.moments import grouped, look_times


def path(track: int, start: float, end: float, x: float) -> list[Position]:
    steps = round((end - start) * 10) + 1
    return [
        Position(start + i / 10, track, x / 20, 25, 0.5, True, True, (x, 500)) for i in range(steps)
    ]


def apart(start: float, end: float, first: int = 1, count: int = 5) -> dict[int, list[Position]]:
    return {i: path(i, start, end, 200 * (i - first + 1)) for i in range(first, first + count)}


def test_a_path_gets_two_looks_and_a_long_one_two_in_every_part() -> None:
    assert len(look_times(apart(0, 7), 0, 30, 1920)) == 2
    times = look_times(apart(0, 30), 0, 30, 1920)
    assert len(times) == 8 and all(
        any(a <= t <= a + 7.5 for t in times) for a in (0, 7.5, 15, 22.5)
    )


def test_every_set_of_players_is_looked_at_while_they_are_there() -> None:
    times = look_times(apart(0, 7) | apart(20, 27, first=6), 0, 30, 1920)
    assert sum(t <= 7 for t in times) == sum(t >= 20 for t in times) == 2
    assert times == sorted(times)


def test_a_look_waits_until_the_players_stand_apart() -> None:
    # In the first ten seconds they all stand on one spot.
    paths = {i: path(i, 0, 10, 500) + path(i, 10.1, 20, 200 * i) for i in range(1, 6)}
    assert all(t >= 10 for t in look_times(paths, 0, 20, 1920))


def test_short_paths_are_not_worth_a_look_but_a_stretch_gets_one() -> None:
    assert len(look_times(apart(0, 0.5), 0, 30, 1920)) == 1
    assert len(look_times({}, 0, 30, 1920)) == 1
    assert look_times({}, 3, 3, 1920) == []


def test_looks_stay_inside_the_stretch() -> None:
    times = look_times(apart(0, 60), 30, 40, 1920)
    assert times and all(30 <= t < 40 for t in times)


def test_requests_share_a_moment() -> None:
    assert grouped([float(i) for i in range(10)]) == [[0, 1, 2, 3, 4, 5, 6, 7], [7, 8, 9]]
    assert grouped([3.0]) == [[3.0]] and grouped([]) == []


def test_two_looks_at_a_path_are_not_at_almost_the_same_moment() -> None:
    a, b = look_times(apart(0, 7), 0, 30, 1920)
    assert b - a > 3
