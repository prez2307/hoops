"""Courts read wrong in ways that still fit their own marks."""

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import pytest

from film.domain.court import LANDMARKS, Court, Point
from film.vision.camera import View, solve_marks
from film.vision.follow import find_marks, follow
from tests.gym import HOME, SMALL, CamVideo, film, floor_miss, painted_floor

ONE_END = ("left_lane_far", "left_lane_near", "left_ft_far", "left_ft_near", "left_corner_far")
WIDE_LANE: dict[str, Point] = {
    f"left_{across}_{side}": (x, y, 0.0)
    for across, x in (("lane", 0.0), ("ft", 19.0))
    for side, y in (("far", 17.0), ("near", 33.0))
}


@pytest.fixture(scope="module")
def gyms(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], CamVideo]:
    floors = {
        "plain": painted_floor(),
        "volleyball": painted_floor(extra=(32.0, 52.0)),
        "wide lane": painted_floor(lane=16.0),
        "faint": painted_floor(white=(136, 181, 216)),
    }

    @cache
    def gym(name: str) -> CamVideo:
        folder = tmp_path_factory.mktemp(name.replace(" ", "_"))
        return film(folder, 2.5, lambda t: HOME, floor=floors[name])

    return gym


def one_end_views(video: CamVideo, names: tuple[str, ...], wrong: dict[str, Point]) -> list[View]:
    places = {name: wrong.get(name, LANDMARKS[name]) for name in names}
    times = [i * 2.2 / 23 for i in range(24)]
    marks = find_marks(video.path, times, lambda image: video.read(image, places))
    return follow(video.path, solve_marks(marks, SMALL, Court())[1], video.people, 0.0, 2.5)


def false_claims(views: list[View], video: CamVideo) -> list[tuple[float, float]]:
    """How far off, and how far off it said it was, for each view that was badly overconfident."""
    each = [(floor_miss(view, video.near(view.t)), view.err_ft) for view in views if view.ok]
    return [(miss, claim) for miss, claim in each if miss > 3 > claim]


@pytest.mark.parametrize(
    ("gym", "names", "wrong"),
    [
        ("volleyball", ONE_END, {"left_ft_far": (32, 19, 0), "left_ft_near": (32, 31, 0)}),
        ("plain", ONE_END, {"left_corner_far": (0, -3, 0)}),
        ("plain", ONE_END, {"left_corner_far": (0, 3, 0)}),
        ("plain", (*ONE_END, "left_rim"), {"left_corner_far": (0, -3, 0)}),
        ("wide lane", (*ONE_END[:4], "left_rim"), WIDE_LANE),
    ],
    ids=["volleyball line", "corner out", "corner in", "corner out and rim", "wide lane and rim"],
)
def test_a_court_read_wrong_is_not_trusted(
    gyms: Callable[[str], CamVideo], gym: str, names: tuple[str, ...], wrong: dict[str, Point]
) -> None:
    video = gyms(gym)
    assert false_claims(one_end_views(video, names, wrong), video) == []


@pytest.mark.parametrize("names", [ONE_END, (*ONE_END, "left_rim")])
def test_one_end_read_right_stays_ok(
    gyms: Callable[[str], CamVideo], names: tuple[str, ...]
) -> None:
    video = gyms("plain")
    views = one_end_views(video, names, {})
    assert all(view.ok and view.err_ft < 3 for view in views)
    assert false_claims(views, video) == []


def test_a_floor_too_faint_to_check_is_a_guess(gyms: Callable[[str], CamVideo]) -> None:
    video = gyms("faint")
    marked = {0.0: replace(video.near(0.0), err_ft=0.1)}
    views = follow(video.path, marked, video.people, 0.0, 2.5)
    assert all(view.ok and view.err_ft >= 4 for view in views)
