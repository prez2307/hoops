import math
from dataclasses import replace

import numpy as np
import pytest

from film.domain.court import LANDMARKS, Court
from film.vision.camera import floor_error, solve_marks, to_floor, to_pixel
from tests.gym import Cam, Marks, feet_off_rim, floor_miss


@pytest.fixture
def cam() -> Cam:
    return Cam()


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
    assert lens.court == cam.court  # bank shots need the board's height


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
    lens, views = solve_marks(marks, (1708, 960), Court())
    assert lens.court.board_height == 4.0
    # Alone, the second frame's marks do not prove the court. `follow` checks it with the paint.
    views = {t: replace(view, ok=True) for t, view in views.items()}
    # Read but not given: the top of the free-throw circle.
    for t, px in ((0.23, (1381, 722)), (4.67, (1638, 779))):
        assert math.dist(to_floor(views[t], px), (25, 25)) < 1.0


def test_marks_that_all_have_to_be_right_are_not_proof() -> None:
    # Floor marks at one end, with the free-throw line read 13 ft out on a volleyball line.
    cam = Cam(shots=Cam().shots[1:3])
    wrong = LANDMARKS | {"left_ft_far": (32.0, 19.0, 0.0), "left_ft_near": (32.0, 31.0, 0.0)}
    names = ("left_lane_far", "left_lane_near", "left_ft_far", "left_ft_near", "left_corner_far")
    truth = cam.truth()
    marks = {t: {n: to_pixel(view, wrong[n]) for n in names} for t, view in truth.items()}
    assert not any(view.ok for view in solve_marks(marks, cam.size, Court())[1].values())


def test_a_hoop_and_two_floor_marks_are_not_enough(cam: Cam) -> None:
    keep = ("rim", "board", "ft_far", "lane_far")
    few = {
        t: {
            n: px
            for n, px in marks.items()
            if n.startswith("left") and n.endswith(keep) or "board" in n
        }
        for t, marks in list(cam.marks(noise=0.0).items())[:3]
    }
    assert all(len(marks) >= 4 for marks in few.values())
    views = solve_marks(few, cam.size, Court())[1].values()
    assert not any(view.ok or math.isfinite(view.f) for view in views)


def test_the_chosen_board_and_court_are_kept(cam: Cam) -> None:
    lens, views = solve_marks(cam.marks(), cam.size, Court())
    assert lens.court == Court()
    assert all(view.lens.court == lens.court for view in views.values())


def test_a_shorter_court_is_used_throughout() -> None:
    cam = Cam(court=Court(length=74.0), position=np.array([37.0, 75.0, 14.0]))
    marks = cam.marks()
    lens, views = solve_marks(marks, cam.size, cam.court)
    assert lens.court.length == 74.0
    assert np.linalg.norm(lens.position - cam.position) < 1.5
    assert all(view.ok for view in views.values())


def test_a_view_that_is_not_ok_gives_no_floor_point(cam: Cam) -> None:
    view = cam.truth()[10.0]
    assert math.isfinite(to_floor(view, (960.0, 600.0))[0])
    assert all(map(math.isnan, to_floor(replace(view, ok=False), (960.0, 600.0))))


def test_floor_error_holds_near_the_edge_of_the_picture() -> None:
    # One marked frame, so the camera is loose; reading errors differ each time.
    size, over, seen = (1920, 1080), 0, 0
    for seed in range(12):
        cam = Cam(shots=((10.0, 1.6, (14.0, 25.0, 4.0), 0.01),))
        ((t, view),) = solve_marks(cam.marks(noise=2.0, seed=seed), size, Court())[1].items()
        true, view = cam.truth()[t], replace(view, ok=True)
        for x in (60.0, 1860.0):
            for y in (500.0, 700.0, 900.0, 1040.0):
                there = to_floor(true, (x, y))
                if 0 <= there[0] <= 84 and 0 <= there[1] <= 50:
                    miss = math.dist(there, to_floor(view, (x, y)))
                    over += miss > floor_error(view, (x, y), 0.0)
                    seen += 1
    assert seen > 40
    assert over < 0.15 * seen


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
