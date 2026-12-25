"""Courts read wrong in ways that still fit their own marks."""

from collections.abc import Callable
from functools import cache

import numpy as np
import pytest

from film.domain.court import LANDMARKS, Court, Point
from film.vision.camera import View, solve_marks
from film.vision.follow import find_marks, follow, judge
from tests.gym import SMALL, CamVideo, film, floor_miss, painted_floor

ONE_END = ("left_lane_far", "left_lane_near", "left_ft_far", "left_ft_near", "left_corner_far")
WIDE_LANE: dict[str, Point] = {
    f"left_{across}_{side}": (x, y, 0.0)
    for across, x in (("lane", 0.0), ("ft", 19.0))
    for side, y in (("far", 17.0), ("near", 33.0))
}


BOARD = tuple(f"left_board_{side}_{end}" for side in ("far", "near") for end in ("top", "bottom"))
BASELINE_OUT: dict[str, Point] = {
    "left_lane_far": (-2.0, 19.0, 0.0),
    "left_lane_near": (-2.0, 31.0, 0.0),
}
At = tuple[float, float, float]
Gyms = Callable[[str, At], CamVideo]
PLACE: At = (42.0, 75.0, 14.0)


@pytest.fixture(scope="module")
def gyms(tmp_path_factory: pytest.TempPathFactory) -> Gyms:
    floors = {
        "plain": painted_floor(),
        "crowded": painted_floor(),
        "volleyball": painted_floor(extra=(32.0, 52.0)),
        "wide lane": painted_floor(lane=16.0),
        "faint": painted_floor(white=(136, 181, 216)),
        "college": painted_floor(threes=(22.15,)),
        "both arcs": painted_floor(threes=(19.75, 22.15)),
    }

    @cache
    def gym(name: str, place: At) -> CamVideo:
        folder = tmp_path_factory.mktemp(name.replace(" ", "_"))
        on_arc = 4 if name == "crowded" else 0
        return film(folder, 2.5, lambda t: np.array(place), floor=floors[name], on_arc=on_arc)

    return gym


def one_end_views(
    video: CamVideo, names: tuple[str, ...], wrong: dict[str, Point] | None = None
) -> list[View]:
    places = {name: (wrong or {}).get(name, LANDMARKS[name]) for name in names}
    times = [i * 2.2 / 23 for i in range(24)]
    marks = find_marks(video.path, times, lambda image: video.read(image, places))
    marked = judge(video.path, solve_marks(marks, SMALL, Court())[1])
    return follow(video.path, marked, video.people, 0.0, 2.5)


def false_claims(views: list[View], video: CamVideo) -> list[tuple[float, float]]:
    """How far off, and how far off it said it was, for each view that was badly overconfident."""
    each = [(floor_miss(view, video.near(view.t)), view.err_ft) for view in views if view.ok]
    return [(miss, claim) for miss, claim in each if miss > 3 > claim or miss > claim + 3 + 1]


@pytest.mark.parametrize(
    ("gym", "place", "names", "wrong"),
    [
        ("volleyball", PLACE, ONE_END, {"left_ft_far": (32, 19, 0), "left_ft_near": (32, 31, 0)}),
        ("plain", PLACE, ONE_END, {"left_corner_far": (0, 3, 0)}),
        ("plain", PLACE, (*ONE_END, "left_rim"), {"left_corner_far": (0, -3, 0)}),
        ("wide lane", PLACE, (*ONE_END[:4], "left_rim"), WIDE_LANE),
        ("plain", (28, 108, 30), ONE_END[:4], BASELINE_OUT),
        ("plain", (24, 100, 26), ONE_END[:4], BASELINE_OUT),
    ],
    ids=["volleyball", "corner in", "corner out and rim", "wide lane", "baseline a", "baseline b"],
)
def test_a_court_read_wrong_is_not_trusted(
    gyms: Gyms, gym: str, place: At, names: tuple[str, ...], wrong: dict[str, Point]
) -> None:
    video = gyms(gym, place)
    assert false_claims(one_end_views(video, names, wrong), video) == []


@pytest.mark.parametrize(
    ("gym", "names", "sure"),
    [
        ("plain", (*ONE_END, *BOARD), True),
        ("both arcs", (*ONE_END, *BOARD), True),
        ("college", (*ONE_END, *BOARD), False),  # the marks prove it, nothing else does
        ("faint", (*ONE_END, *BOARD), False),
        ("plain", ONE_END, False),  # the paint agrees, and the marks do not prove it
        ("crowded", (*ONE_END, *BOARD), False),  # players hide the line
    ],
    ids=["plain", "both arcs", "college arc only", "faint", "no hoop read", "players on the arc"],
)
def test_one_end_read_right_stays_ok(
    gyms: Gyms, gym: str, names: tuple[str, ...], sure: bool
) -> None:
    video = gyms(gym, PLACE)
    views = one_end_views(video, names)
    assert all(view.ok for view in views)
    assert all(view.err_ft < 3 if sure else view.err_ft >= 4 for view in views)
    assert false_claims(views, video) == []
