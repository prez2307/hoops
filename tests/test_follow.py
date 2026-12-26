import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from film.domain.court import LANDMARKS, Court
from film.domain.types import Box
from film.vision.camera import Lens, View, floor_error, solve_marks, to_floor, to_pixel
from film.vision.follow import find_again, find_marks, follow, judge
from film.vision.video import Image
from tests.gym import (
    AWAY,
    HOME,
    SMALL,
    SWEEP,
    CamVideo,
    Reading,
    film,
    floor_miss,
    look,
    photograph,
    texture,
)
from tests.test_video import write


def solve_video(video: CamVideo, times: list[float]) -> dict[float, View]:
    marks = find_marks(video.path, times, video.read)
    return judge(video.path, solve_marks(marks, SMALL, Court())[1])


@pytest.fixture(scope="module")
def cam_video(tmp_path_factory: pytest.TempPathFactory) -> CamVideo:
    return film(tmp_path_factory.mktemp("steady"), SWEEP, lambda t: HOME)


@pytest.fixture(scope="module")
def cam_marked(cam_video: CamVideo) -> dict[float, View]:
    return solve_video(cam_video, SPREAD)


@pytest.fixture(scope="module")
def cam_video_that_jumps(tmp_path_factory: pytest.TempPathFactory) -> CamVideo:
    return film(tmp_path_factory.mktemp("jumps"), 14, lambda t: HOME if t < 7 else AWAY, fps=6)


@pytest.fixture(scope="module")
def jump_views(cam_video_that_jumps: CamVideo) -> list[View]:
    video = cam_video_that_jumps
    return follow(video.path, solve_video(video, SPREAD), video.people, 0.0, 14.0)


SPREAD = [i * 6.4 / 23 for i in range(24)]


def test_unsure_points_are_dropped(cam_video: CamVideo) -> None:
    def read(image: Image) -> Reading:
        found = cam_video.read(image)
        for name in ("left_rim", "right_rim"):
            if name in found:
                found[name] = (found[name][0] + 17, found[name][1], False)
        return found

    marks = find_marks(cam_video.path, SPREAD, read)
    assert marks
    assert not any("rim" in name for found in marks.values() for name in found)


def test_one_wrong_frame_is_outvoted(cam_video: CamVideo) -> None:
    calls = 0

    def read(image: Image) -> Reading:
        nonlocal calls
        calls += 1
        found = cam_video.read(image)
        if calls != 3:
            return found
        ends = {"left": "right", "right": "left"}
        return {
            "_".join(ends.get(part, part) for part in name.split("_")): spot
            for name, spot in found.items()
        }

    marks = find_marks(cam_video.path, SPREAD, read)
    assert calls == 8
    assert len(marks) == 7
    lens, _ = solve_marks(marks, SMALL, Court())
    assert np.linalg.norm(lens.position - HOME) < 1.5


def test_one_bad_point_is_outvoted(cam_video: CamVideo) -> None:
    calls = 0

    def read(image: Image) -> Reading:
        nonlocal calls
        calls += 1
        found = cam_video.read(image)
        if calls == 1:
            x, y, sure = found["left_ft_near"]
            found["left_ft_near"] = (x + 12, y, sure)
        return found

    for t, found in find_marks(cam_video.path, SPREAD, read).items():
        if "left_ft_near" in found:
            true = to_pixel(cam_video.near(t), LANDMARKS["left_ft_near"])
            assert math.dist(found["left_ft_near"], true) < 3


def test_views_follow_the_camera(cam_video: CamVideo, cam_marked: dict[float, View]) -> None:
    views = follow(cam_video.path, cam_marked, cam_video.people, 0.0, 7.0)
    assert len(views) == 70
    assert all(view.ok for view in views)
    assert max(floor_miss(view, cam_video.near(view.t)) for view in views) < 1.5


def test_frames_between_the_matched_ones_follow_too(tmp_path: Path) -> None:
    # At 30 frames a second only some are matched; the camera is mid-sweep here.
    video = film(tmp_path, 1.5, lambda t: HOME, fps=30)
    marked = {t: replace(video.near(t), t=t) for t in (0.0, 1.0)}
    views = follow(video.path, marked, video.people, 0.0, 1.5)
    assert len(views) == 45
    assert all(view.ok for view in views)
    assert max(floor_miss(view, video.near(view.t)) for view in views) < 0.5


def test_a_scoreboard_on_the_picture_is_not_a_match(cam_video: CamVideo, tmp_path: Path) -> None:
    board = texture(160, 60, 5)
    bench = texture(*SMALL, 6)

    def paint(i: int) -> Image:
        picture = photograph(HOME, 600.0, look(HOME, (16, 24, 3))) if i < 10 else bench.copy()
        picture[290:350, 10:170] = board
        return picture

    path = write(tmp_path / "cut.mp4", [i / 10 for i in range(20)], paint)
    lens = Lens(HOME, 0.0, SMALL)
    start = View(0.0, lens, 600.0, look(HOME, (16, 24, 3)), True, 0.1)
    views = follow(path, {0.0: start}, lambda t: [], 0.0, 2.0)
    assert [view.ok for view in views] == [True] * 10 + [False] * 10


def test_a_scoreboard_on_the_picture_does_not_hide_the_court(tmp_path: Path) -> None:
    video = film(tmp_path, SWEEP, lambda t: HOME, printed=texture(200, 90, 5))
    asked = 0

    def read(image: Image) -> Reading:
        nonlocal asked
        asked += 1
        return video.read(image)

    marks = find_marks(video.path, SPREAD, read)
    assert (asked, len(marks)) == (8, 8)
    views = follow(
        video.path,
        judge(video.path, solve_marks(marks, SMALL, Court())[1]),
        video.people,
        0.0,
        SWEEP,
    )
    assert all(view.ok for view in views)
    assert max(floor_miss(view, video.near(view.t)) for view in views) < 1.5


def test_a_fast_break_is_followed_past_midcourt(tmp_path: Path) -> None:
    """Zoomed in, so that neither marked frame shows any of the middle, and blurred."""
    video = film(tmp_path, 3.5, lambda t: HOME, fps=30, zoom=1.8, blurred=True)
    marked = {t: replace(video.near(t), t=t, err_ft=0.2, paint=8.0) for t in (0.0, 0.1, 3.4)}
    views = follow(video.path, marked, video.people, 0.0, 3.5)
    assert sum(view.ok for view in views) > 0.97 * len(views)
    for view in views:
        assert not view.ok or floor_miss(view, video.near(view.t)) < max(2 * view.err_ft, 1.5)


@pytest.mark.parametrize("ends", [(0.0, 0.1), (0.0, 0.1, 3.4)])
def test_a_tripod_nudged_during_a_fast_break_is_not_trusted(
    tmp_path: Path, ends: tuple[float, ...]
) -> None:
    """Whether or not the far end was marked before, from where the camera stood then."""
    still = film(tmp_path, 3.5, lambda t: HOME, fps=30, zoom=1.8, blurred=True)
    marked = {t: replace(still.near(t), t=t, err_ft=0.2, paint=8.0) for t in ends}
    nudged = HOME + [4.0, 0.0, 0.0]
    moved = film(
        tmp_path, 3.5, lambda t: HOME if t < 1.8 else nudged, fps=30, zoom=1.8, blurred=True
    )
    for view in follow(moved.path, marked, moved.people, 0.0, 3.5):
        assert not view.ok or floor_miss(view, moved.near(view.t)) < max(2 * view.err_ft, 1.5)


def test_a_court_seen_again_later_is_not_looked_for(
    cam_video_that_jumps: CamVideo, jump_views: list[View]
) -> None:
    """The camera cannot have been moved when the old marks fit again."""
    lost = [replace(v, ok=False) if v.t < 6 else v for v in jump_views if v.t < 6.5]

    def read(image: Image) -> Reading:
        raise AssertionError("asked")

    video = cam_video_that_jumps
    assert find_again(video.path, lost, read, video.people) == lost


def test_short_gaps_are_filled_and_long_ones_are_not(
    cam_video: CamVideo, cam_marked: dict[float, View]
) -> None:
    everything = [Box(0, 0, *SMALL, 0.9, "player")]

    def people(t: float) -> list[Box]:
        hidden = 1.0 <= t < 1.6 or 4.0 <= t < 6.2
        return everything if hidden else cam_video.people(t)

    views = follow(cam_video.path, cam_marked, people, 0.0, 7.0)
    assert all(view.ok for view in views if view.t < 4.0 or view.t >= 6.2)
    # The frame before is followed for half a second more.
    assert not any(view.ok for view in views if 4.6 <= view.t < 6.2)
    filled = [view for view in views if 1.0 <= view.t < 1.6]
    assert all(floor_miss(view, cam_video.near(view.t)) < 4 * view.err_ft for view in filled)


def test_moved_camera_is_not_trusted(jump_views: list[View]) -> None:
    assert all(view.ok for view in jump_views if view.t < 6.5)
    assert not any(view.ok for view in jump_views if view.t >= 7.0)


def test_a_nudged_tripod_is_not_trusted(tmp_path: Path) -> None:
    # Four feet along the sideline: the far wall still matches, the floor no longer fits.
    nudged = HOME + [4.0, 0.0, 0.0]
    video = film(tmp_path, 3, lambda t: HOME if t < 1 else nudged)
    marked = judge(video.path, {0.0: replace(video.near(0.0), err_ft=0.1)})
    views = follow(video.path, marked, video.people, 1.0, 3.0)
    for view in views:
        assert not view.ok or floor_miss(view, video.near(view.t)) < 2 * view.err_ft


def test_court_is_found_again_after_the_camera_moves(
    cam_video_that_jumps: CamVideo, jump_views: list[View]
) -> None:
    video = cam_video_that_jumps
    again = find_again(video.path, jump_views, video.read, video.people)
    assert [view.t for view in again] == [view.t for view in jump_views]
    late = [view for view in again if view.t >= 7.0]
    assert sum(view.ok for view in late) > 0.95 * len(late)
    assert np.linalg.norm(late[20].lens.position - AWAY) < 1.5
    assert np.linalg.norm(again[20].lens.position - HOME) < 1.5
    assert max(floor_miss(v, video.near(v.t)) for v in again if v.ok) < 1.5


def test_people_are_asked_for_only_in_the_stretch(
    cam_video: CamVideo, cam_marked: dict[float, View]
) -> None:
    asked: list[float] = []

    def people(t: float) -> list[Box]:
        asked.append(t)
        return cam_video.people(t)

    views = follow(cam_video.path, cam_marked, people, 3.0, 4.0)
    assert all(view.ok for view in views)
    assert asked and all(3.0 <= t < 4.0 for t in asked)


def test_a_frame_that_nothing_backs_is_not_returned(cam_video: CamVideo) -> None:
    def read(image: Image) -> Reading:  # one end in the first half and the other in the second
        found = cam_video.read(image)
        end = "left" if cam_video.at(image) < 3 else "right"
        few = {name: spot for name, spot in found.items() if name.startswith(end)}
        return few if cam_video.at(image) in (0.0, 6.4) else {}

    assert find_marks(cam_video.path, SPREAD, read) == {}


def test_no_court_means_no_positions(cam_video: CamVideo) -> None:
    def read(image: Image) -> Reading:
        return {}

    marks = find_marks(cam_video.path, SPREAD, read)
    _, marked = solve_marks(marks, SMALL, Court())
    views = follow(cam_video.path, marked, cam_video.people, 0.0, 7.0)
    views = find_again(cam_video.path, views, read, cam_video.people)
    assert len(views) == 70
    assert not any(view.ok for view in views)
    assert math.isnan(to_floor(views[0], (300.0, 300.0))[0])
    assert floor_error(views[0], (300.0, 300.0)) == math.inf


def test_marks_from_both_sides_of_a_move_give_one_camera(cam_video_that_jumps: CamVideo) -> None:
    video = cam_video_that_jumps
    marks = find_marks(video.path, [i * 13.4 / 23 for i in range(24)], video.read)
    lens, views = solve_marks(marks, SMALL, Court())
    assert any(view.ok for view in views.values())
    assert min(np.linalg.norm(lens.position - place) for place in (HOME, AWAY)) < 1.5


def test_nonsense_from_the_reader_is_ignored(cam_video: CamVideo) -> None:
    def read(image: Image) -> Reading:
        return cam_video.read(image) | {
            "left_basket": (5.0, 5.0, True),
            "half_far": (math.nan, 3.0, True),
            "half_near": (-900.0, 3.0, True),
        }

    for found in find_marks(cam_video.path, SPREAD, read).values():
        assert "left_basket" not in found and "half_near" not in found
        assert all(math.isfinite(value) for spot in found.values() for value in spot)
