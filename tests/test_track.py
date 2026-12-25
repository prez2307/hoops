import math
from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise

import numpy as np

from film.domain.events import find_events
from film.domain.types import Box, Position, Track
from film.vision.camera import Lens, View, to_pixel
from film.vision.detect import Ankles
from film.vision.track import (
    GRAVITY,
    TOP_SPEED,
    Views,
    _Find,
    _match,
    _Path,
    fill,
    follow_people,
    smooth,
)
from tests.play import load
from tests.test_camera import look
from tests.test_events import RIMS, Ball

Place = Callable[[float], tuple[float, float, float]]  # court x, y and feet off the floor

STEP = 1 / 15
EYE = np.array([42.0, 75.0, 14.0])


def camera(end: float, pan: float = 0.0, lost: tuple[float, float] = (9e9, 9e9)) -> list[View]:
    """60 views a second, turning by `pan` feet a second; not ok in lost[0] <= t < lost[1]."""
    lens = Lens(EYE, 0.0, (1920, 1080))
    out = []
    for i in range(round(end * 60) + 1):
        t = i / 60
        ok = not lost[0] <= t < lost[1]
        rot = look(EYE, (20 + pan * t, 25, 3))
        out.append(View(t, lens, 1500.0, rot, ok, 0.3 if ok else math.inf))
    return out


def body(view: View, at: tuple[float, float, float]) -> tuple[Box, Ankles]:
    """A 6.3 ft person, 2 ft wide, with ankles 0.3 ft above the soles."""
    x, y, up = at
    left, right = (to_pixel(view, (x + dx, y, up + 0.3)) for dx in (-0.4, 0.4))
    bottom, top = to_pixel(view, (x, y, up)), to_pixel(view, (x, y, up + 6.3))
    half = (bottom[1] - top[1]) / 6
    box = Box(bottom[0] - half, top[1], bottom[0] + half, bottom[1], 0.9, "player")
    return box, (left, right, 0.9)


def film(
    people: list[Place], views: list[View], ankles_too: bool = True
) -> tuple[dict[float, list[Box]], dict[float, list[Ankles]]]:
    """What the detector gives: boxes 15 times a second and ankles 5 times."""
    boxes, ankles = {}, {}
    for i, view in enumerate(views[::4]):
        found = [body(view, person(view.t)) for person in people]
        boxes[view.t] = [box for box, _ in found]
        if ankles_too and i % 3 == 0:
            ankles[view.t] = [feet for _, feet in found]
    return boxes, ankles


def off(points: list[Position], person: Place) -> float:
    return max(math.dist((p.x, p.y), person(p.t)[:2]) for p in points)


def moved_ft(points: list[Position]) -> list[float]:
    return [math.dist((a.x, a.y), (b.x, b.y)) for a, b in pairwise(points)]


def test_players_who_cross_on_screen_but_not_on_court_keep_their_ids() -> None:
    # Far apart from the camera's view only in depth: 6 ft.
    def near(t: float) -> tuple[float, float, float]:
        return 38 + 4 * t, 28, 0

    def far(t: float) -> tuple[float, float, float]:
        return 46 - 4 * t, 22, 0

    views = camera(2, pan=5)
    tracks = follow_people(*film([near, far], views), views)
    assert len(tracks) == 2
    assert sorted(len(points) for points in tracks.values()) == [31, 31]
    for points in tracks.values():
        assert min(off(points, near), off(points, far)) < 1


def test_the_court_decides_when_boxes_mislead() -> None:
    def find(t: float, top: float, y: float) -> _Find:
        return _Find(t, np.array([100, top, 160, top + 180]), 0.9, (130, 0), True, (30, y), 0.5)

    paths = [_Path([find(0, top, y)], np.zeros(2), np.zeros(2)) for top, y in ((0, 22), (20, 28))]
    # The boxes changed places from one frame to the next; the feet did not.
    finds = [find(STEP, 0, 28), find(STEP, 20, 22)]
    pairs = _match(paths, finds, {id(path): np.zeros(2) for path in paths})
    assert [(path.finds[0].spot, new.spot) for path, new in pairs] == [
        ((30, 22), (30, 22)),
        ((30, 28), (30, 28)),
    ]


def test_jump_does_not_throw_a_player_backwards() -> None:
    def jumper(t: float) -> tuple[float, float, float]:
        up = 60 / 27 if 1 <= t < 1.5 else 0  # about 60 px
        return 20, 25, up

    views = camera(3, pan=4)
    boxes, ankles = film([jumper], views)
    tracks = follow_people(boxes, ankles, views)
    (track,) = tracks.values()
    assert max(moved_ft(track)) < 1.5 and any(not p.on_floor for p in track)
    assert off(track, jumper) < 1
    assert all(p.on_floor == (jumper(p.t)[2] == 0) for p in track)


def test_a_clean_jump_shot_stays_sure() -> None:
    def shooter(t: float) -> tuple[float, float, float]:
        s = t - 1  # up for 0.6 s, 1.45 ft high
        return 14, 25, max(0.0, GRAVITY / 2 * s * (0.6 - s))

    views = camera(3)
    (track,) = follow_people(*film([shooter], views), views).values()
    air = [p for p in track if not p.on_floor]
    assert air and off(track, shooter) < 1
    # Straightening adds to the error, without counting how wrong the floor point was.
    ground = max(p.err_ft for p in track if p.on_floor)
    assert all(ground < p.err_ft <= ground + 2 for p in air)
    people = {1: smooth(track)}
    # He lets go at the top, at 1.3 s.
    ball = Ball(people).hold(1, 1.4).shoot((5.25, 25.0, 10.0), make=True)
    (shot,) = find_events(people, ball.points, [Track(1, "home", None, None)], RIMS)
    assert (shot.type, shot.result, shot.value, shot.confidence) == ("shot", "make", 2, 0.8)


def test_running_away_from_the_camera_is_not_a_jump() -> None:
    def runner(t: float) -> tuple[float, float, float]:
        return 20 + 2 * t, 45 - 18 * t, 0

    views = camera(2)
    (track,) = follow_people(*film([runner], views), views).values()
    assert all(p.on_floor for p in track) and off(track, runner) < 1


def test_a_quick_step_back_and_forth_is_not_a_jump() -> None:
    def stepper(t: float) -> tuple[float, float, float]:
        return 20, 30 - (4 * math.sin(math.pi * (t - 1)) if 1 <= t < 2 else 0), 0

    views = camera(3)
    (track,) = follow_people(*film([stepper], views), views).values()
    assert all(p.on_floor for p in track) and off(track, stepper) < 1


def test_missing_ankles_add_a_foot_of_error() -> None:
    views = camera(1)
    person: list[Place] = [lambda t: (20, 25, 0)]
    (track,) = follow_people(*film(person, views, ankles_too=False), views).values()
    (sharper,) = follow_people(*film(person, views), views).values()
    assert (
        track[0].err_ft == sharper[1].err_ft and abs(track[0].err_ft - sharper[0].err_ft - 1) < 0.1
    )


def test_a_lost_camera_gives_guesses_and_no_nan() -> None:
    def walker(t: float) -> tuple[float, float, float]:
        return 15 + 4 * t, 25, 0

    seen = film([walker], camera(3))
    views = [v if v.ok else replace(v, f=math.nan, rot=np.eye(3)) for v in camera(3, lost=(1, 2))]
    (track,) = follow_people(*seen, views).values()
    assert len(track) == 46
    for p in track:
        assert math.isfinite(p.x + p.y + p.err_ft) and p.img
        assert p.seen == (not 1 <= p.t < 2)
    worst = max(track, key=lambda p: p.err_ft)
    assert 1.4 < worst.t < 1.6 and worst.err_ft > 3
    assert off(track, walker) < 1
    # A camera that never found the court gives no court positions at all.
    lost = camera(1, lost=(0, 9))
    assert follow_people(*film([walker], lost), lost) == {}


def test_one_person_found_as_player_and_referee_is_one_track() -> None:
    views = camera(1)
    boxes, ankles = film([lambda t: (20, 25, 0)], views)
    boxes = {t: [*bs, replace(bs[0], conf=0.6, kind="referee")] for t, bs in boxes.items()}
    boxes[0.0].append(Box(5, 5, 20, 20, 0.9, "ball"))
    assert len(follow_people(boxes, ankles, views)) == 1


def test_fill_guesses_short_gaps_only_and_knows_the_picture() -> None:
    views = camera(20)
    a = Position(0, 1, 20, 25, 0.5, True, True, (1, 1))
    out_of_sight = Position(2, 1, 80, 25, 0.5, True, True, (1, 1))
    later = Position(12, 1, 20, 25, 0.5, True, True, (1, 1))
    filled = fill([a, out_of_sight, later], [0, 0.5, 1.0, 1.9, 2, 6], Views(views))
    assert [p.t for p in filled] == [0, 0.5, 1.0, 1.9, 2, 12]
    assert [p.seen for p in filled] == [True, False, False, False, True, True]
    assert filled[1].img and filled[3].img is None
    assert filled[2].x == 50 and filled[2].err_ft > filled[1].err_ft > 0.5


def test_smooth_keeps_the_speed_limit_and_steadies_a_real_play() -> None:
    people, *_ = load("hazen_352.json")
    rng = np.random.default_rng(1)
    for points in people.values():
        times = np.arange(points[0].t, points[-1].t, STEP)
        x, y = (
            np.interp(times, [p.t for p in points], [getattr(p, k) for p in points]) for k in "xy"
        )
        noise = rng.normal(0, 0.7, (2, len(times)))
        shaky = [
            Position(float(t), 1, float(a), float(b), 1.0, True, True, None)
            for t, a, b in zip(times, x + noise[0], y + noise[1], strict=True)
        ]
        steady = smooth(shaky)
        assert [p.t for p in steady] == [p.t for p in shaky]
        assert all(p.err_ft >= 1 for p in steady)
        miss = [
            [
                math.dist((p.x, p.y), true)
                for p, true in zip(ps, zip(x, y, strict=True), strict=True)
            ]
            for ps in (shaky, steady)
        ]
        assert np.mean(miss[1]) < 0.7 * np.mean(miss[0])
        for (a, b), far in zip(pairwise(steady), moved_ft(steady), strict=True):
            assert far <= TOP_SPEED * (b.t - a.t) + 1e-6


def test_smooth_does_not_follow_a_leap_and_says_so() -> None:
    points = [
        Position(i * STEP, 1, 20 + 40 * (i >= 15), 25, 0.5, True, True, None) for i in range(30)
    ]
    out = smooth(points)
    assert max(moved_ft(out)) <= TOP_SPEED * STEP + 1e-6
    assert max(p.err_ft for p in out) > 10
    assert smooth([]) == [] and smooth(points[:1]) == points[:1]
