import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from film.domain.court import LANDMARKS, Court, landmarks
from film.domain.types import Box
from film.vision.camera import (
    Lens,
    View,
    find_again,
    find_marks,
    floor_error,
    follow,
    solve_marks,
    to_floor,
    to_pixel,
)
from film.vision.video import Image
from tests.test_video import write

Marks = dict[str, tuple[float, float]]
Reading = dict[str, tuple[float, float, bool]]

# --- A made-up camera, with its own projection so the tests do not check the code with itself.


def look(position: np.ndarray, target: tuple[float, float, float], roll: float = 0.0) -> np.ndarray:
    ahead = np.array(target) - position
    ahead = ahead / np.linalg.norm(ahead)
    right = np.array([-ahead[1], ahead[0], 0.0]) / math.hypot(ahead[0], ahead[1])
    down = np.cross(right, ahead)
    tilt = np.array(
        [[math.cos(roll), math.sin(roll), 0], [-math.sin(roll), math.cos(roll), 0], [0, 0, 1]]
    )
    return np.asarray(tilt @ np.stack([right, down, ahead]))


@dataclass
class Cam:
    position: np.ndarray = field(default_factory=lambda: np.array([42.0, 75.0, 14.0]))
    size: tuple[int, int] = (1920, 1080)
    k1: float = 0.0
    court: Court = field(default_factory=Court)
    # (seconds, focal length as a share of the width, where it points, roll)
    shots: tuple[tuple[float, float, tuple[float, float, float], float], ...] = (
        (10.0, 0.95, (12.0, 25.0, 4.0), 0.01),
        (60.0, 1.10, (16.0, 24.0, 4.0), 0.0),
        (90.0, 0.90, (20.0, 26.0, 3.0), -0.01),
        (200.0, 1.05, (72.0, 25.0, 4.0), 0.01),
        (260.0, 0.95, (66.0, 24.0, 4.0), 0.0),
        (300.0, 1.00, (70.0, 26.0, 3.0), 0.0),
    )

    def truth(self) -> dict[float, View]:
        lens = Lens(self.position, self.k1, self.size)
        return {
            t: View(t, lens, f * self.size[0], look(self.position, at, roll), True, 0.0)
            for t, f, at, roll in self.shots
        }

    def pixel(self, view: View, xyz: tuple[float, float, float]) -> tuple[float, float] | None:
        x, y, z = view.rot @ (np.array(xyz) - self.position)
        if z <= 0:
            return None
        a, b = x / z, y / z
        bend = 1 + self.k1 * (a * a + b * b)
        px = view.f * bend * a + self.size[0] / 2
        py = view.f * bend * b + self.size[1] / 2
        inside = 0 <= px < self.size[0] and 0 <= py < self.size[1]
        return (px, py) if inside else None

    def marks(self, without: list[str] | None = None, noise: float = 1.0) -> dict[float, Marks]:
        rng = np.random.default_rng(3)
        out: dict[float, Marks] = {}
        for t, view in self.truth().items():
            out[t] = {}
            for name, xyz in landmarks(self.court).items():
                spot = self.pixel(view, xyz)
                if spot and name not in (without or []):
                    dx, dy = rng.normal(0, noise, 2)
                    out[t][name] = (spot[0] + dx, spot[1] + dy)
        return out


@pytest.fixture
def cam() -> Cam:
    return Cam()


def feet_off_rim(views: dict[float, View], cam: Cam, name: str) -> float:
    """How far to the side of the true rim the solved camera looks, at the rim's distance."""
    worst = 0.0
    for t, view in cam.truth().items():
        true = cam.pixel(view, LANDMARKS[name])
        if true:
            distance = float(np.linalg.norm(cam.position - LANDMARKS[name]))
            miss = math.dist(true, to_pixel(views[t], LANDMARKS[name]))
            worst = max(worst, miss * distance / view.f)
    assert worst > 0
    return worst


def floor_miss(solved: View, true: View) -> float:
    """Largest court error over the floor this picture shows, in feet."""
    width, height = true.lens.size
    worst = 0.0
    for x in range(2, 84, 8):
        for y in range(2, 50, 8):
            px = to_pixel(true, (x, y, 0.0))
            if 0 <= px[0] < width and 0 <= px[1] < height:
                worst = max(worst, math.dist(to_floor(solved, px), (x, y)))
    return worst


# --- Solving from marks


def test_recovers_camera_and_a_rim_it_was_not_given(cam: Cam) -> None:
    lens, views = solve_marks(cam.marks(without=["left_rim"]), cam.size, Court())
    assert np.linalg.norm(lens.position - cam.position) < 1.5
    assert feet_off_rim(views, cam, "left_rim") < 0.5
    assert all(view.ok and view.err_ft < 0.5 for view in views.values())
    assert all(floor_miss(views[t], true) < 1.0 for t, true in cam.truth().items())


@pytest.mark.parametrize(
    "position", [(30.0, 55.0, 9.0), (60.0, 95.0, 28.0), (12.0, 84.0, 13.0), (42.0, 60.0, 14.0)]
)
def test_recovers_cameras_all_along_the_near_side(position: tuple[float, float, float]) -> None:
    cam = Cam(position=np.array(position))
    lens, views = solve_marks(cam.marks(), cam.size, Court())
    assert np.linalg.norm(lens.position - cam.position) < 1.5
    assert all(view.ok for view in views.values())


@pytest.mark.parametrize("k1", [-0.12, 0.08])
def test_recovers_a_bending_lens(k1: float) -> None:
    cam = Cam(k1=k1)
    lens, views = solve_marks(cam.marks(), cam.size, Court())
    assert lens.k1 == pytest.approx(k1, abs=0.03)
    assert all(floor_miss(views[t], true) < 1.0 for t, true in cam.truth().items())


def test_a_four_foot_backboard_is_noticed() -> None:
    # Both 3.5 and 4 ft boards are legal, with the top at 13 ft on each.
    cam = Cam(court=Court(board_bottom=9.0, board_height=4.0))
    lens, views = solve_marks(cam.marks(), cam.size, Court())
    assert np.linalg.norm(lens.position - cam.position) < 1.5
    assert feet_off_rim(views, cam, "left_rim") < 0.2


def test_circle_top_and_arc_top_count_once(cam: Cam) -> None:
    marks = cam.marks()
    one = {t: {n: p for n, p in m.items() if "circle" not in n} for t, m in marks.items()}
    two = {
        t: m | {n.replace("arc_top", "ft_circle_top"): p for n, p in m.items() if "arc" in n}
        for t, m in one.items()
    }
    first, second = (solve_marks(m, cam.size, Court())[0] for m in (one, two))
    assert np.allclose(first.position, second.position, atol=1e-3)


def test_mirrored_marks_do_not_pass() -> None:
    cam = Cam(shots=Cam().shots[1:4])

    def swap(marks: Marks, a: str, b: str) -> Marks:
        return {n.replace(a, "?").replace(b, a).replace("?", b): spot for n, spot in marks.items()}

    for a, b in (("left", "right"), ("far", "near")):
        wrong = {t: swap(m, a, b) for t, m in cam.marks().items()}
        assert not any(view.ok for view in solve_marks(wrong, cam.size, Court())[1].values())


def test_one_mirrored_frame_is_left_out(cam: Cam) -> None:
    marks = cam.marks()
    marks[60.0] = {n.replace("left", "right"): spot for n, spot in marks[60.0].items()}
    lens, views = solve_marks(marks, cam.size, Court())
    assert not views[60.0].ok
    assert sum(view.ok for view in views.values()) == 5
    assert np.linalg.norm(lens.position - cam.position) < 1.5


def test_one_end_in_one_frame_is_honest_about_its_error() -> None:
    cam = Cam(shots=((10.0, 1.6, (12.0, 25.0, 4.0), 0.01),))
    ((_, view),) = solve_marks(cam.marks(), cam.size, Court())[1].items()
    assert floor_miss(view, cam.truth()[10.0]) < max(4 * view.err_ft, 0.5)


def test_real_readings_from_a_school_gym() -> None:
    # Two frames 1708 wide, 4.4 s apart, as read by a model. The gym has 4 ft backboards.
    marks: dict[float, Marks] = {
        0.23: {
            "left_lane_near": (268, 639),
            "left_ft_far": (1234, 645),
            "left_ft_near": (980, 740),
            "left_board_far_top": (630, 76),
            "left_board_near_top": (468, 68),
            "left_board_far_bottom": (634, 244),
            "left_board_near_bottom": (467, 249),
        },
        4.67: {
            "left_lane_near": (489, 670),
            "left_ft_far": (1485, 694),
            "left_ft_near": (1211, 786),
            "left_corner_far": (1170, 532),
            "left_board_far_top": (864, 110),
            "left_board_near_top": (700, 103),
            "left_board_far_bottom": (865, 280),
            "left_board_near_bottom": (699, 285),
        },
    }
    _, views = solve_marks(marks, (1708, 960), Court())
    assert all(view.ok for view in views.values())
    # Read but not given: the top of the free-throw circle.
    for t, px in ((0.23, (1381, 722)), (4.67, (1638, 779))):
        assert math.dist(to_floor(views[t], px), (25, 25)) < 1.0


def test_too_few_marks_is_not_ok(cam: Cam) -> None:
    few = {t: dict(list(m.items())[:2]) for t, m in cam.marks().items()}
    assert not any(view.ok for view in solve_marks(few, cam.size, Court())[1].values())
    assert solve_marks({}, cam.size, Court())[1] == {}


# --- Pixels and floor


@pytest.mark.parametrize("k1", [0.0, -0.12])
def test_floor_and_pixel_are_opposites(k1: float) -> None:
    cam = Cam(k1=k1)
    for view in cam.truth().values():
        for x, y, z in ((10.0, 20.0, 0.0), (30.0, 40.0, 0.0), (70.0, 5.0, 0.0), (12.0, 25.0, 6.0)):
            px = to_pixel(view, (x, y, z))
            if not math.isnan(px[0]):
                assert math.dist(to_floor(view, px, z), (x, y)) < 0.01


def test_depth_error_grows_with_distance(cam: Cam) -> None:
    view = cam.truth()[10.0]
    far = floor_error(view, to_pixel(view, (2.0, 2.0, 0.0)))
    near = floor_error(view, to_pixel(view, (20.0, 40.0, 0.0)))
    assert far > near > 0


def test_nothing_is_sure_near_or_above_the_horizon(cam: Cam) -> None:
    view = cam.truth()[10.0]
    horizon = to_pixel(view, (-1e6, -1e6, 0.0))
    assert floor_error(view, (horizon[0], horizon[1] + 1)) == math.inf
    assert math.isnan(to_floor(view, (horizon[0], horizon[1] - 20))[0])
    assert floor_error(view, (horizon[0], horizon[1] - 20)) == math.inf
    assert math.isnan(to_pixel(view, (42.0, 100.0, 14.0))[0])  # behind the camera
    assert floor_error(replace(view, ok=False), (900.0, 900.0)) == math.inf


# --- A made-up gym on video: floor, two boards and three textured walls

SMALL = (640, 360)
SWEEP = 7.0  # seconds from one end to the other and back


def _texture(width: int, height: int, seed: int) -> Image:
    rng = np.random.default_rng(seed)
    out = np.zeros((height, width, 3))
    for cell, weight in ((8, 0.5), (24, 0.5)):
        coarse = rng.integers(0, 255, (height // cell + 2, width // cell + 2, 3)).astype(np.uint8)
        out += weight * cv2.resize(coarse, (width, height), interpolation=cv2.INTER_NEAREST)
    return out.astype(np.uint8)


def _floor() -> Image:
    """124 x 74 ft from (-20, -12) at 12 pixels a foot."""
    k = 12
    img = np.full((74 * k, 124 * k, 3), (120, 165, 200), np.uint8)
    img = cv2.add(img, _texture(img.shape[1], img.shape[0], 9) // 12).astype(np.uint8)

    def at(x: float, y: float) -> tuple[int, int]:
        return round((x + 20) * k), round((y + 12) * k)

    white = (245, 245, 245)
    cv2.rectangle(img, at(0, 0), at(84, 50), white, 4)
    cv2.line(img, at(42, 0), at(42, 50), white, 4)
    cv2.circle(img, at(42, 25), 6 * k, white, 4)
    for x, way in ((0.0, 1), (84.0, -1)):
        cv2.rectangle(img, at(x, 19), at(x + way * 19, 31), (130, 60, 40), -1)
        cv2.rectangle(img, at(x, 19), at(x + way * 19, 31), white, 4)
        turn = 0 if way == 1 else 180
        size = (round(19.75 * k), round(19.75 * k))
        cv2.ellipse(img, at(x + way * 5.25, 25), size, turn, -90, 90, white, 4)
        cv2.ellipse(img, at(x + way * 19, 25), (6 * k, 6 * k), turn, -90, 90, white, 4)
        for y in (5.25, 44.75):
            cv2.line(img, at(x, y), at(x + way * 5.25, y), white, 4)
    return img


def _board() -> Image:
    img = np.full((42, 72, 3), 235, np.uint8)
    cv2.rectangle(img, (0, 0), (71, 41), (40, 40, 160), 3)
    return img


# (picture, corner, unit vectors of its columns and rows, pixels per foot)
Plane = tuple[Image, np.ndarray, np.ndarray, np.ndarray, float]
X, Y, Z = np.eye(3)
PLANES: list[Plane] = [
    (_floor(), np.float32([-20, -12, 0]), X, Y, 12),
    (_texture(124 * 8, 30 * 8, 1), np.float32([-20, -12, 30]), X, -Z, 8),
    (_texture(74 * 8, 30 * 8, 2), np.float32([-20, -12, 30]), Y, -Z, 8),
    (_texture(74 * 8, 30 * 8, 3), np.float32([104, -12, 30]), Y, -Z, 8),
    (_board(), np.float32([4, 22, 13]), Y, -Z, 12),
    (_board(), np.float32([80, 22, 13]), Y, -Z, 12),
]


def photograph(position: np.ndarray, f: float, rot: np.ndarray) -> Image:
    width, height = SMALL
    u, v = np.meshgrid(np.arange(width) - width / 2, np.arange(height) - height / 2)
    rays = np.stack([u / f, v / f, np.ones_like(u)], -1).astype(np.float32) @ np.float32(rot)
    position = np.asarray(position, np.float32)
    out = np.zeros((height, width, 3), np.uint8)
    nearest = np.full((height, width), np.inf, np.float32)
    for picture, corner, *axes, scale in PLANES:
        across, down = np.float32(axes)
        normal = np.cross(across, down)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.nan_to_num(
                (corner - position) @ normal / (rays @ normal), posinf=1e6, neginf=-1e6
            )
        spot = position + depth[..., None] * rays - corner
        a, b = spot @ across * scale, spot @ down * scale
        hit = (depth > 0) & (depth < nearest)
        hit &= (a >= 0) & (b >= 0) & (a < picture.shape[1] - 1) & (b < picture.shape[0] - 1)
        painted = cv2.remap(picture, a.astype(np.float32), b.astype(np.float32), cv2.INTER_LINEAR)
        out[hit] = painted[hit]
        nearest[hit] = depth[hit]
    return out


@dataclass
class CamVideo:
    path: Path
    truth: dict[float, View]
    people: Callable[[float], list[Box]]
    read: Callable[[Image], Reading]

    def near(self, t: float) -> View:
        return self.truth[min(self.truth, key=lambda other: abs(other - t))]


def film(
    folder: Path,
    seconds: float,
    position: Callable[[float], np.ndarray],
    fps: int = 10,
) -> CamVideo:
    """The camera sweeps from one end to the other and back, with players in the way."""
    times = [i / fps for i in range(round(seconds * fps))]
    truth: dict[float, View] = {}
    pictures: list[Image] = []
    boxes: dict[float, list[Box]] = {}
    for t in times:
        where = position(t)
        x = 42 - 26 * math.cos(2 * math.pi * t / SWEEP)
        f = SMALL[0] * (0.95 + 0.1 * math.sin(t))
        view = View(t, Lens(where, 0.0, SMALL), f, look(where, (x, 24.0, 3.0)), True, 0.0)
        truth[t] = view
        picture = photograph(where, f, view.rot)
        boxes[t] = []
        for i in range(8):
            foot = (x - 14 + 4 * i + 2 * math.sin(t + i), 12.0 + 4 * i, 0.0)
            (x1, y1), (x2, y2) = (
                to_pixel(view, (foot[0] - 1, foot[1], 6)),
                to_pixel(view, (foot[0] + 1, foot[1], 0)),
            )
            colour = (40 * i % 255, 200, 30 * i)
            cv2.rectangle(picture, (int(x1), int(y1)), (int(x2), int(y2)), colour, -1)
            boxes[t].append(Box(x1, y1, x2, y2, 0.9, "player"))
        pictures.append(picture)
    path = write(folder / "game.mp4", times, lambda i: pictures[i])

    def read(image: Image) -> Reading:
        """What a perfect reader would say of this picture, told apart by its looks."""
        small = [np.abs(p[::16, ::16].astype(int) - image[::16, ::16]).sum() for p in pictures]
        view = truth[times[int(np.argmin(small))]]
        found: Reading = {}
        for name, xyz in LANDMARKS.items():
            px, py = to_pixel(view, xyz)
            if 0 <= px < SMALL[0] and 0 <= py < SMALL[1]:
                found[name] = (px, py, True)
        return found

    return CamVideo(path, truth, lambda t: boxes[min(boxes, key=lambda b: abs(b - t))], read)


HOME = np.array([42.0, 75.0, 14.0])
AWAY = np.array([30.0, 70.0, 18.0])


@pytest.fixture(scope="module")
def cam_video(tmp_path_factory: pytest.TempPathFactory) -> CamVideo:
    return film(tmp_path_factory.mktemp("steady"), SWEEP, lambda t: HOME)


@pytest.fixture(scope="module")
def cam_video_that_jumps(tmp_path_factory: pytest.TempPathFactory) -> CamVideo:
    return film(tmp_path_factory.mktemp("jumps"), 14, lambda t: HOME if t < 7 else AWAY, fps=6)


@pytest.fixture(scope="module")
def jump_views(cam_video_that_jumps: CamVideo) -> list[View]:
    video = cam_video_that_jumps
    return follow(video.path, solve_video(video, SPREAD), video.people, 0.0, 14.0)


def solve_video(video: CamVideo, times: list[float]) -> dict[float, View]:
    return solve_marks(find_marks(video.path, times, video.read), SMALL, Court())[1]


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


def test_views_follow_the_camera(cam_video: CamVideo) -> None:
    views = follow(cam_video.path, solve_video(cam_video, SPREAD), cam_video.people, 0.0, 7.0)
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
    board = _texture(160, 60, 5)
    bench = _texture(*SMALL, 6)

    def paint(i: int) -> Image:
        picture = photograph(HOME, 600.0, look(HOME, (16, 24, 3))) if i < 10 else bench.copy()
        picture[290:350, 10:170] = board
        return picture

    path = write(tmp_path / "cut.mp4", [i / 10 for i in range(20)], paint)
    lens = Lens(HOME, 0.0, SMALL)
    start = View(0.0, lens, 600.0, look(HOME, (16, 24, 3)), True, 0.1)
    views = follow(path, {0.0: start}, lambda t: [], 0.0, 2.0)
    assert [view.ok for view in views] == [True] * 10 + [False] * 10


def test_short_gaps_are_filled_and_long_ones_are_not(cam_video: CamVideo) -> None:
    marked = solve_video(cam_video, SPREAD)
    everything = [Box(0, 0, *SMALL, 0.9, "player")]

    def people(t: float) -> list[Box]:
        hidden = 1.0 <= t < 1.6 or 4.0 <= t < 5.5
        return everything if hidden else cam_video.people(t)

    views = follow(cam_video.path, marked, people, 0.0, 7.0)
    assert all(view.ok for view in views if view.t < 4.0 or view.t >= 5.5)
    assert not any(view.ok for view in views if 4.0 <= view.t < 5.5)
    filled = [view for view in views if 1.0 <= view.t < 1.6]
    assert all(floor_miss(view, cam_video.near(view.t)) < 4 * view.err_ft for view in filled)


def test_moved_camera_is_not_trusted(jump_views: list[View]) -> None:
    assert all(view.ok for view in jump_views if view.t < 6.5)
    assert not any(view.ok for view in jump_views if view.t >= 7.0)


def test_a_nudged_tripod_is_not_trusted(tmp_path: Path) -> None:
    # Four feet along the sideline: the far wall still matches, the floor no longer fits.
    nudged = HOME + [4.0, 0.0, 0.0]
    video = film(tmp_path, 3, lambda t: HOME if t < 1 else nudged)
    marked = {0.0: replace(video.near(0.0), err_ft=0.1)}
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
