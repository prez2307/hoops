"""Made-up balls thrown past the made-up camera of test_camera, whose own projection is used."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pytest

from film.domain.events import find_events
from film.domain.types import Anchor, AnchorPoint, BallPoint, Box, Position, Track
from film.vision.ball import (
    BALL_R,
    GRAVITY,
    Contact,
    ball_track,
    fly,
    segment,
)
from film.vision.ball_path import PathPoint, choose_path
from film.vision.camera import Lens, View
from tests.play import load
from tests.test_camera import Cam, look

Point = tuple[float, float, float]
LEFT = (5.25, 25.0, 10.0)
RIMS = {"left": LEFT, "right": (78.75, 25.0, 10.0)}
CAM = Cam()
SPOTS = {1: (22.0, 30.0), 2: (30.0, 12.0), 3: (12.0, 22.0)}


def film_views(until: float, start: float = 0.0) -> list[View]:
    """60 frames a second from a camera that pans slowly."""
    lens = Lens(CAM.position, 0.0, CAM.size)
    return [
        View(t, lens, 1900.0, look(CAM.position, (16 + t, 25.0, 5.0)), True, 0.1)
        for t in (start + i / 60 for i in range(round((until - start) * 60) + 1))
    ]


def seen_at(view: View, xyz: Point) -> tuple[float, float]:
    px = CAM.pixel(view, xyz)
    assert px, f"{xyz} is outside the picture"
    return px


def thrown(
    a: Point, b: Point, start: float, end: float, g: float = GRAVITY
) -> Callable[[float], Point]:
    """Free flight from a to b."""

    def at(t: float) -> Point:
        s, whole = t - start, end - start
        x, y, z = (p + (q - p) * s / whole for p, q in zip(a, b, strict=True))
        return x, y, z + g / 2 * s * (whole - s)

    return at


def off(p: BallPoint, xyz: Point) -> float:
    assert p.z is not None
    return math.dist((p.x, p.y, p.z), xyz)


@dataclass
class Play:
    """A ball that follows pieces of path, and what the models would say about it."""

    until: float
    truth: Callable[[float], Point]
    spots: dict[int, tuple[float, float]] = field(default_factory=lambda: dict(SPOTS))
    holder: Callable[[float], int | None] = lambda t: None
    marks: tuple[float, ...] = ()
    missed: float = 0.0
    noise: float = 1.5
    seed: int = 5

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.views = film_views(self.until)
        self.candidates: dict[float, list[Box]] = {}
        for view in self.views[::2]:  # searched 30 times a second
            x, y = np.array(seen_at(view, self.truth(view.t))) + rng.normal(0, self.noise, 2)
            found = rng.random() >= self.missed
            self.candidates[view.t] = [ball(x, y, 0.6)] if found else []
        self.anchors = [self.anchor(t) for t in self.marks]
        self.people = {
            i: [
                Position(k / 15, i, x, y, 0.4, True, True, None)
                for k in range(round(self.until * 15) + 1)
            ]
            for i, (x, y) in self.spots.items()
        }

    def view(self, t: float) -> View:
        return min(self.views, key=lambda v: abs(v.t - t))

    def anchor(self, t: float) -> Anchor:
        view = self.view(t)
        x, y = seen_at(view, self.truth(view.t))
        players = [
            AnchorPoint(f"P{i}", "home", None, tuple(np.add(seen_at(view, (*s, 0.0)), 8)), True)  # type: ignore[arg-type]
            for i, s in self.spots.items()
        ]
        who = self.holder(view.t)
        return Anchor(view.t, players, (x + 6, y - 5), f"P{who}" if who else None)

    def run(self, rate: float = 1.0) -> list[BallPoint]:
        out = ball_track(self.candidates, self.anchors, self.people, RIMS, self.views, rate)
        assert all(math.isfinite(v) for b in out for v in (b.t, b.x, b.y, b.z or 0, b.err_ft))
        assert [b.t for b in out] == sorted({b.t for b in out})
        assert set(self.candidates) <= {b.t for b in out}
        return out

    def events(self, points: list[BallPoint]) -> list[tuple[str, int | None, str | None, bool]]:
        sides = {1: "home", 2: "home", 3: "away"}
        tracks = [Track(i, sides[i], None, None) for i in self.spots]  # type: ignore[arg-type]
        found = find_events(self.people, points, tracks, RIMS)
        return [(e.type, e.track, e.result, e.confidence > 0.5) for e in found]


def ball(x: float, y: float, conf: float) -> Box:
    return Box(x - 12, y - 12, x + 12, y + 12, conf, "ball")


def pieces(*parts: tuple[float, Callable[[float], Point]]) -> Callable[[float], Point]:
    """Each part holds until its time."""
    return lambda t: next((at for end, at in parts if t < end), parts[-1][1])(t)


def still(*xyz: float) -> Callable[[float], Point]:
    return lambda t: (xyz[0], xyz[1], xyz[2])


# --- One flight


@dataclass
class Shot:
    rate: float = 1.0

    def __post_init__(self) -> None:
        start, end = (22.0, 30.0, 8.0), LEFT
        seconds = 1.1 / self.rate
        self.truth = thrown(start, end, 0.0, seconds, GRAVITY * self.rate**2)
        self.views = film_views(seconds)
        rng = np.random.default_rng(2)
        self.pixels: list[PathPoint] = []
        for view in self.views[::2]:
            x, y = np.array(seen_at(view, self.truth(view.t))) + rng.normal(0, 1.5, 2)
            self.pixels.append((view.t, float(x), float(y), True))
        self.hands = Contact("hands", (22.8, 29.3, 7.6), 1.5)
        self.rim = Contact("rim", self.truth(self.pixels[-1][0]), 0.3)


@pytest.fixture
def shot() -> Shot:
    return Shot()


def test_shot_tied_at_both_ends_is_right_in_the_middle(shot: Shot) -> None:
    pts = fly(shot.pixels, shot.hands, shot.rim, shot.views)
    assert max(off(p, shot.truth(p.t)) for p in pts) < 1.5
    assert max(p.z or 0 for p in pts) > 13


def test_flight_with_one_loose_end_has_no_height(shot: Shot) -> None:
    pts = fly(shot.pixels, shot.hands, None, shot.views)
    assert all(p.z is None and p.err_ft > 3 and not p.seen for p in pts)


def test_a_flight_that_misses_its_own_end_has_no_height(shot: Shot) -> None:
    x, y, z = shot.rim.xyz
    elsewhere = Contact("hands", (x + 6.0, y + 6.0, z), 2.0)
    assert all(p.z is None for p in fly(shot.pixels, shot.hands, elsewhere, shot.views))


def test_slow_motion_uses_the_playback_rate() -> None:
    slow = Shot(rate=0.5)
    pts = fly(slow.pixels, slow.hands, slow.rim, slow.views, rate=0.5)
    assert max(off(p, slow.truth(p.t)) for p in pts) < 1.5
    wrong = fly(slow.pixels, slow.hands, slow.rim, slow.views)
    assert all(p.z is None for p in wrong)  # the picture does not fit normal gravity


def test_one_false_find_does_not_bend_a_flight(shot: Shot) -> None:
    t, x, y, seen = shot.pixels[12]
    shot.pixels[12] = (t, x + 200, y - 90, seen)
    pts = fly(shot.pixels, shot.hands, shot.rim, shot.views)
    assert max(off(p, shot.truth(p.t)) for p in pts) < 1.5


def test_untrusted_camera_gives_no_height(shot: Shot) -> None:
    lost = [replace(v, ok=False, rot=np.full((3, 3), math.nan)) for v in shot.views]
    pts = fly(shot.pixels, None, None, lost)
    assert all(math.isfinite(p.x + p.y + p.err_ft) and p.z is None and not p.seen for p in pts)


def test_a_camera_far_off_gives_no_height(shot: Shot) -> None:
    drifted = [replace(v, err_ft=20.0) for v in shot.views]
    pts = fly(shot.pixels, shot.hands, shot.rim, drifted)
    assert all(p.z is None and not p.seen for p in pts)


# --- Choosing the path


def test_ball_printed_on_a_banner_is_ignored() -> None:
    play = Play(4.0, still(22.0, 30.0, 4.0), marks=(0.5, 2.0, 3.5), missed=0.5)
    for view in play.views[::2]:
        play.candidates[view.t].append(ball(*seen_at(view, (10.0, 0.0, 12.0)), 0.95))
    path = choose_path(play.candidates, play.views, play.anchors)
    assert all(math.dist(p[1:3], seen_at(play.view(p[0]), (22.0, 30.0, 4.0))) < 12 for p in path)


def test_anchor_ball_picks_the_right_candidate() -> None:
    play = Play(2.0, still(22.0, 30.0, 4.0), marks=(1.0,))
    for t in play.candidates:  # an orange shoe, looking more like a ball than the ball
        play.candidates[t].insert(0, ball(*seen_at(play.view(t), (12.0, 36.0, 0.3)), 0.7))
    path = choose_path(play.candidates, play.views, play.anchors)
    assert all(math.dist(p[1:3], seen_at(play.view(p[0]), (22.0, 30.0, 4.0))) < 12 for p in path)
    play.anchors = []
    path = choose_path(play.candidates, play.views)
    assert math.dist(path[5][1:3], seen_at(play.view(path[5][0]), (12.0, 36.0, 0.3))) < 12


def test_frames_that_were_not_searched_are_not_gaps() -> None:
    play = Play(2.0, still(22.0, 30.0, 4.0))
    path = choose_path(play.candidates, play.views)
    assert [p[0] for p in path] == sorted(play.candidates) and all(p[3] for p in path)
    third = sorted(play.candidates)[3]
    play.candidates[third] = []
    assert [p[0] for p in choose_path(play.candidates, play.views) if not p[3]] == [third]


def test_a_mark_no_path_can_reach_lowers_certainty_only() -> None:
    play = Play(4.5, still(22.0, 30.0, 3.5), holder=lambda t: 1, marks=(0.5, 2.0, 3.5))
    good = play.run()
    wrong = play.anchors[1]
    play.anchors[1] = replace(wrong, ball=seen_at(play.view(2.0), (12.0, 22.0, 4.0)), holder="P3")
    points = play.run()
    assert [(b.x, b.y, b.holder) for b in points] == [(b.x, b.y, b.holder) for b in good]
    assert all(b.seen for b in good)
    assert all(b.seen == (abs(b.t - 2.0) > 0.5) for b in points)
    assert all(b.err_ft > 3 for b in points if not b.seen)


# --- Whole plays


SHOOTER = (18.0, 29.0)  # clear of the three-point line, so that the value is sure
HANDS: Point = (17.0, 28.5, 8.0)


def made() -> Play:
    """Held to 1 s, in at 2.1 s, floor at 2.9 s, picked up by 3 at 3.5 s."""
    truth = pieces(
        (0.8, still(18.0, 29.0, 4.0)),
        (1.0, lambda t: (18 - 5 * (t - 0.8), 29 - 2.5 * (t - 0.8), 4 + 20 * (t - 0.8))),
        (2.1, thrown(HANDS, LEFT, 1.0, 2.1)),
        (2.9, thrown(LEFT, (6.0, 24.5, BALL_R), 2.1, 2.9)),
        (3.5, thrown((6.0, 24.5, BALL_R), (11.0, 22.5, 3.5), 2.9, 3.5)),
        (9.0, still(11.0, 22.5, 3.5)),
    )
    return Play(
        5.0,
        truth,
        SPOTS | {1: SHOOTER},
        holder=lambda t: 1 if t < 1 else 3 if t > 3.5 else None,
        marks=(0.1, 1.6, 3.1, 4.6),
        missed=0.25,
    )


def test_a_made_shot_is_a_shot_whose_result_astra_has_to_give() -> None:
    play = made()
    points = play.run()
    assert play.events(points)[0] == ("shot", 1, None, False)
    flight = [b for b in points if 1.05 < b.t < 2.0]
    assert all(b.state == "shot" and b.holder is None for b in flight)
    assert max(off(b, play.truth(b.t)) for b in flight) < 1.5
    # What the ball did after a touch that only the path speaks for is a guess.
    assert all(b.z is None and b.err_ft >= 3.5 and not b.seen for b in points if 2.2 < b.t < 3.2)
    assert {b.holder for b in points if b.state == "held"} == {1, 3}


def test_a_whole_play_in_slow_motion() -> None:
    rate, fast = 0.47, made()
    play = Play(
        5.0 / rate,
        lambda t: fast.truth(t * rate),
        fast.spots,
        lambda t: fast.holder(t * rate),
        tuple(t / rate for t in fast.marks),
        missed=0.25,
    )
    points = play.run(rate)
    assert play.events(points)[0] == ("shot", 1, None, False)
    flight = [b for b in points if 1.05 < b.t * rate < 2.0]
    assert max(off(b, play.truth(b.t)) for b in flight) < 1.5


def test_a_shot_nobody_saw_near_the_rim_has_no_result() -> None:
    play = made()
    for t in play.candidates:
        if 1.7 < t < 3.0:
            play.candidates[t] = []
    points = play.run()
    assert play.events(points)[0] == ("shot", 1, None, False)
    assert all(not b.seen and b.z is None for b in points if 1.75 < b.t < 2.95)


@pytest.mark.parametrize("beyond", [-4.0, -2.0, 2.0, 4.0])
def test_an_airball_in_line_with_the_rim_is_not_a_make(beyond: float) -> None:
    """In the picture it drops through the rim, but it is feet in front of it or behind it."""
    ray = np.array(LEFT) - CAM.position
    x, y, z = np.array(LEFT) + beyond * ray / np.linalg.norm(ray)
    arc = thrown(HANDS, (x, y, z), 1.0, 2.1)
    down = next(t for t in np.arange(2.1, 4, 0.005) if arc(t)[2] <= BALL_R)
    truth = pieces(
        (1.0, made().truth),
        (down, arc),
        (down + 0.6, thrown(arc(down), (11.0, 22.5, 3.5), down, down + 0.6)),
        (9.0, still(11.0, 22.5, 3.5)),
    )
    holder = made().holder
    play = Play(5.0, truth, SPOTS | {1: SHOOTER}, holder, marks=(0.1, 1.6, 4.6), missed=0.25)
    shots = [e for e in play.events(play.run()) if e[0] == "shot"]
    assert len(shots) == 1 and shots[0][2] != "make"


def shot_then(end: float, hit: Point, seed: int = 5, missed: float = 0.25) -> Play:
    """Shot by 1 and flying to `hit` at `end`, where it dies, drops, and 3 picks it up."""
    whole = thrown(HANDS, hit, 1.0, end)
    drop = (hit[0] + 0.6, hit[1] - 0.5, BALL_R)
    down = end + math.sqrt(2 * (hit[2] - BALL_R) / GRAVITY)
    truth = pieces(
        (1.0, made().truth),
        (end, whole),
        (down, thrown(hit, drop, end, down)),
        (down + 0.6, thrown(drop, (11.0, 22.5, 3.5), down, down + 0.6)),
        (9.0, still(11.0, 22.5, 3.5)),
    )
    return Play(
        5.0,
        truth,
        SPOTS | {1: SHOOTER},
        holder=lambda t: 1 if t < 1 else 3 if t > down + 0.6 else None,
        marks=(0.1, 1.6, 3.1, 4.6),
        missed=missed,
        seed=seed,
    )


def along_sight(feet: float, z: float = 10.0) -> Point:
    """A spot level with the rim, in front of it or behind it as the camera sees it."""
    ray = np.array(LEFT[:2]) - CAM.position[:2]
    x, y = np.array(LEFT[:2]) + feet * ray / np.linalg.norm(ray)
    return float(x), float(y), z


def nothing_sure_but_a_shot(play: Play) -> None:
    found = play.events(play.run())
    assert found[0][:2] == ("shot", 1), found
    assert not any(sure for *_, sure in found), found


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("edge", [-0.75, 0.75])
def test_a_ball_killed_on_the_rims_edge_is_not_a_make(edge: float, seed: int) -> None:
    """It drops in line with the net, but in front of the rim or behind it."""
    nothing_sure_but_a_shot(shot_then(2.1, along_sight(edge, 10.3), seed))


@pytest.mark.parametrize("seed", range(4))
def test_a_ball_tipped_near_the_rim_is_not_a_make(seed: int) -> None:
    x, y, z = along_sight(-1.5, 11.0)
    nothing_sure_but_a_shot(shot_then(2.0, (x, y, z), seed))


@pytest.mark.parametrize("seed", range(4))
def test_a_wide_airball_is_a_shot_and_not_a_steal(seed: int) -> None:
    arc = thrown(HANDS, (9.0, 21.0, 10.0), 1.0, 2.1)
    down = next(t for t in np.arange(2.1, 4, 0.005) if arc(t)[2] <= 5.0)
    caught = arc(down)
    truth = pieces((1.0, made().truth), (down, arc), (9.0, still(caught[0], caught[1], 4.5)))
    spots = SPOTS | {1: SHOOTER, 3: (caught[0] + 0.8, caught[1] + 0.5)}
    marks = (0.1, 1.6, 3.1, 4.6)

    def holder(t: float) -> int | None:
        return 1 if t < 1 else 3 if t > down else None

    play = Play(5.0, truth, spots, holder, marks, missed=0.25, seed=seed)
    found = play.events(play.run())
    assert found[0][:2] == ("shot", 1) and found[0][2] != "make"
    assert "steal" not in [kind for kind, *_ in found]


def test_an_airball_by_the_rim_is_left_to_astra() -> None:
    arc = thrown(HANDS, (7.5, 29.0, 10.0), 1.0, 2.1)
    down = next(t for t in np.arange(2.1, 4, 0.005) if arc(t)[2] <= 5.0)
    x, y, _ = arc(down)
    truth = pieces((1.0, made().truth), (down, arc), (9.0, still(x, y, 4.5)))
    spots = SPOTS | {1: SHOOTER, 3: (x + 0.8, y + 0.5)}

    def holder(t: float) -> int | None:
        return 1 if t < 1 else 3 if t > down else None

    for seed in range(4):
        play = Play(5.0, truth, spots, holder, (0.1, 1.6, 3.1, 4.6), 0.25, seed=seed)
        shot_event = play.events(play.run())[0]
        assert shot_event[:2] == ("shot", 1)
        assert shot_event[2:] in ((None, False), ("miss", False)), shot_event


def quick_catch(seed: int) -> Play:
    """A make from anywhere, in the hands of 3 at any height 0.1 to 0.6 s after the rim. He stands
    in the camera's line; some finds are missing, and all of them for a while around the rim."""
    rng = np.random.default_rng(seed)
    turn, far = rng.uniform(-1.2, 0.9), rng.uniform(5, 26)
    x, y = 5.25 + far * math.cos(turn), 25 + far * math.sin(turn)
    hand = (x - 0.8 * math.cos(turn), y - 0.8 * math.sin(turn), rng.uniform(6.5, 8.5))
    rim = 1.6 + 0.018 * far + rng.uniform(0, 0.2)
    got = rim + rng.uniform(0.1, 0.6)
    drop = thrown(LEFT, (*(LEFT[:2] + rng.normal(0, 0.3, 2)), 2.0), rim, rim + 0.6)
    end = drop(got)
    truth = pieces((1.0, still(*hand)), (rim, thrown(hand, LEFT, 1.0, rim)), (got, drop))
    truth = pieces((got, truth), (9.0, still(end[0], end[1], max(end[2], 3.5))))
    ray = np.array(LEFT[:2]) - CAM.position[:2]
    beside = np.array(end[:2]) + rng.uniform(-3, 4) * ray / np.linalg.norm(ray)
    spots = SPOTS | {1: (x, y), 3: (max(0.5, float(beside[0])), float(beside[1]))}

    def holder(t: float) -> int | None:
        return 1 if t < 1 else 3 if t > got else None

    missed = rng.uniform(0.1, 0.5)
    play = Play(4.0, truth, spots, holder, (0.1, 1.6, 3.1), missed, seed=seed)
    hidden = rim - rng.uniform(0, 0.15), rim + rng.uniform(0, 0.3)
    for t in play.candidates:
        if hidden[0] < t < hidden[1]:
            play.candidates[t] = []
    return play


def test_a_make_caught_soon_after_the_rim_never_has_a_sure_result() -> None:
    # About 1 play in 1,300 went wrong before: 583 is one, and 601 if a flight may miss its end.
    for seed in range(500, 650):
        play = quick_catch(seed)
        found = play.events(play.run())
        assert not any(result and sure for _, _, result, sure in found), (seed, found)


def test_astra_naming_a_holder_while_the_shot_flies_does_not_end_it() -> None:
    play = made()
    play.anchors[1] = replace(play.anchors[1], holder="P3")  # the ball is high in the air
    points = play.run()
    assert [e[:3] for e in play.events(points)] == [e[:3] for e in made().events(made().run())]
    assert all(b.holder is None for b in points if 1.1 < b.t < 2.0)


def test_events_from_a_hold_astra_did_not_mark_are_unsure() -> None:
    a, b, c = (19.0, 28.0, 4.5), (29.5, 13.0, 4.5), (13.0, 21.0, 4.5)
    truth = pieces(
        (0.8, still(*a)),
        (1.4, thrown(a, b, 0.8, 1.4)),
        (2.2, still(*b)),
        (2.9, thrown(b, c, 2.2, 2.9)),
        (9.0, still(*c)),
    )
    spots = SPOTS | {1: SHOOTER}
    for seed in range(6):
        play = Play(4.5, truth, spots, lambda t: 1 if t < 1 else 3, (0.3, 3.8), 0.1, seed=seed)
        found = play.events(play.run())
        assert found and not any(sure for *_, sure in found), found


@pytest.mark.parametrize("seed", range(4))
def test_a_pass_along_the_line_of_sight_is_not_claimed_to_have_arrived(seed: int) -> None:
    near = np.array([24.0, 40.0])
    ray = (near - CAM.position[:2]) / np.linalg.norm(near - CAM.position[:2])
    far = near + 20 * ray
    a, b = (*near, 4.5), (*far, 4.5)
    truth = pieces((1.0, still(*a)), (1.7, thrown(a, b, 1.0, 1.7)), (9.0, still(*b)))  # type: ignore[arg-type]
    spots = {1: (float(near[0]), float(near[1])), 2: (float(far[0]), float(far[1]))}
    play = Play(3.5, truth, spots, lambda t: 1 if t < 1 else 2, (0.4, 2.6), 0.25, seed=seed)
    for p in play.run():
        x, y, _ = truth(p.t)
        assert math.dist((p.x, p.y), (x, y)) < 2 * p.err_ft + 0.5, p


@pytest.mark.parametrize("seed", range(4))
def test_a_dribble_with_half_the_finds_missing_is_no_event(seed: int) -> None:
    play = dribbling()
    play = Play(3.0, play.truth, holder=lambda t: 1, marks=(0.2, 1.7), missed=0.5, seed=seed)
    points = play.run()
    assert play.events(points) == []
    assert all(b.holder == 1 for b in points if 0.2 <= b.t <= 1.7)
    low = [b.t for b in points if b.state == "dribble" and b.z == pytest.approx(BALL_R)]
    assert all(min(abs(t - at) for at in (0.4, 1.0, 1.6, 2.2, 2.8)) < 0.12 for t in low)


def test_a_miss_off_the_rim_and_its_rebound() -> None:
    edge = (5.9, 25.2, 10.3)
    play = made()
    truth = pieces(
        (1.0, play.truth),
        (2.1, thrown(HANDS, edge, 1.0, 2.1)),
        (3.1, thrown(edge, (12.0, 22.5, 7.0), 2.1, 3.1)),
        (9.0, still(12.0, 22.5, 4.0)),
    )
    play = Play(
        5.0,
        truth,
        SPOTS | {1: SHOOTER},
        holder=lambda t: 1 if t < 1 else 3,
        marks=(0.1, 3.2, 4.6),
        missed=0.25,
    )
    points = play.run()
    found = play.events(points)
    assert [(kind, who) for kind, who, _, _ in found] == [("shot", 1), ("rebound", 3)]
    assert found[0][2] != "make"
    flight = [b for b in points if 1.05 < b.t < 2.0]
    assert max(off(b, truth(b.t)) for b in flight) < 1.5


def test_bank_shot_is_two_flights_joined_at_the_board() -> None:
    glass = (4.0 + BALL_R, 25.3, 11.6)
    truth = pieces(
        (0.5, still(*HANDS)),
        (1.5, thrown(HANDS, glass, 0.5, 1.5)),
        (1.75, thrown(glass, LEFT, 1.5, 1.75)),
        (9.0, thrown(LEFT, (6.0, 25.0, BALL_R), 1.75, 2.5)),
    )
    play = Play(
        2.45, truth, SPOTS | {1: SHOOTER}, holder=lambda t: 1 if t < 0.5 else None, marks=(0.1, 1.2)
    )
    path = choose_path(play.candidates, play.views, play.anchors)
    found = segment(path, play.people, RIMS, play.views, play.anchors)
    kinds = [s.end_at.kind if s.end_at else None for s in found if s.state == "shot"]
    assert kinds[:2] == ["board", "rim"]
    first, second = [s for s in found if s.state == "shot"][:2]
    assert first.end_at is second.start_at and first.end_at and first.end == second.start
    assert first.end == pytest.approx(1.5, abs=0.04)
    assert math.dist(first.end_at.xyz, glass) < 1.0
    flight = [b for b in play.run() if 0.6 < b.t < 1.45]
    assert max(off(b, truth(b.t)) for b in flight) < 1.5


def guarded_dribbler(seed: int) -> Play:
    """1 dribbles with a guard (3) in the camera's line, then passes to 2."""
    x, y = 24.0, 28.0
    ray = np.array([x, y]) - CAM.position[:2]
    gx, gy = np.array([x, y]) - 3.5 * ray / np.linalg.norm(ray)
    start = 0.1 * (seed % 6)  # so that Astra's one mark falls anywhere in a bounce

    def dribble(t: float) -> Point:
        return x - 0.8, y + 0.8, bounce_height(t + start)

    hand = (x - 0.8, y + 0.8, 3.5)
    truth = pieces(
        (2.6, dribble),
        (3.0, still(*hand)),
        (3.7, thrown(hand, (32.0, 11.0, 4.5), 3.0, 3.7)),
        (9.0, still(32.0, 11.0, 4.5)),
    )
    spots = {1: (x, y), 2: (32.5, 10.5), 3: (float(gx), float(gy))}
    return Play(5.5, truth, spots, lambda t: 1 if t < 3 else 2, (1.5, 4.3), 0.2, seed=seed)


def test_a_guard_in_line_does_not_take_the_ball_from_a_dribbler() -> None:
    for seed in range(24):
        play = guarded_dribbler(seed)
        found = play.events(play.run())
        assert [e[:2] for e in found] == [("pass", 1)], (seed, found)


@pytest.mark.parametrize("seed", range(6))
def test_a_clear_skip_pass_is_sure(seed: int) -> None:
    a, b = (14.0, 40.0, 5.0), (26.0, 8.0, 5.0)
    truth = pieces((1.0, still(*a)), (2.1, thrown(a, b, 1.0, 2.1)), (9.0, still(*b)))
    spots = {1: (13.5, 40.5), 2: (26.5, 7.5)}
    play = Play(3.5, truth, spots, lambda t: 1 if t < 1 else 2, (0.4, 2.7), 0.25, seed=seed)
    assert play.events(play.run()) == [("pass", 1, None, True)]


@pytest.mark.parametrize("seed", range(6))
def test_a_perimeter_pass_keeps_its_height_though_its_place_is_unsure(seed: int) -> None:
    a, b = (27.0, 42.0, 5.0), (31.0, 25.0, 5.0)  # mostly along the camera's line
    truth = pieces((1.0, still(*a)), (1.6, thrown(a, b, 1.0, 1.6)), (9.0, still(*b)))
    play = Play(
        3.5, truth, {1: a[:2], 2: b[:2]}, lambda t: 1 if t < 1 else 2, (0.4, 2.2), 0.25, seed=seed
    )
    points = [p for p in play.run() if p.state == "pass"]
    assert points
    for p in points:
        x, y, z = truth(p.t)
        assert p.z is not None and abs(p.z - z) < 1.5, p
        assert math.dist((p.x, p.y), (x, y)) < 1.5 * p.err_ft, p


def test_a_fast_pass_does_not_bounce_off_a_far_floor() -> None:
    a, b = (8.0147, 38.9814, 4.5), (24.5148, 28.9045, 4.5)
    truth = pieces((1.0, still(*a)), (1.4827, thrown(a, b, 1.0, 1.4827)), (9.0, still(*b)))
    spots = {1: a[:2], 2: b[:2]}
    play = Play(
        4.5, truth, spots, lambda t: 1 if t < 1 else 2, (0.4, 2.4253), missed=0.25, seed=1022
    )
    points = [p for p in play.run() if p.state == "pass" and p.z is not None]
    assert all(p.z is not None and abs(p.z - truth(p.t)[2]) < 1.5 for p in points), points


def test_a_pass_ends_in_the_other_players_hands() -> None:
    a, b = (23.0, 29.0, 4.5), (29.5, 13.0, 4.5)
    truth = pieces((1.0, still(*a)), (1.6, thrown(a, b, 1.0, 1.6)), (9.0, still(*b)))
    play = Play(3.0, truth, holder=lambda t: 1 if t < 1 else 2, marks=(0.4, 1.9), missed=0.25)
    points = play.run()
    assert play.events(points) == [("pass", 1, None, True)]
    assert max(off(p, truth(p.t)) for p in points if p.state == "pass") < 3.0
    assert any(p.state == "pass" for p in points)


def test_the_hand_traced_play_keeps_its_shooter_and_rebounder() -> None:
    people, traced, tracks, rims = load("hazen_352.json")
    times = [b.t for b in traced]

    def truth(t: float) -> Point:
        x, y, z = (float(np.interp(t, times, [getattr(b, k) for b in traced])) for k in "xyz")
        return x, y, z

    play = Play(times[-1], truth, missed=0.25)
    anchors = []
    for t in (0.23, 1.73, 3.23, 4.73):
        view = play.view(t)
        players = [
            AnchorPoint(f"P{i}", "home", None, px, True)
            for i, rows in people.items()
            for now in [min(rows, key=lambda p: abs(p.t - t))]
            if (px := CAM.pixel(view, (now.x, now.y, 0.0)))
        ]
        who = min(traced, key=lambda b: abs(b.t - t)).holder
        anchors.append(Anchor(view.t, players, seen_at(view, truth(view.t)), f"P{who}"))
    points = ball_track(play.candidates, anchors, people, rims, play.views)
    events = find_events(people, points, tracks, rims)
    assert [(e.type, e.track) for e in events] == [("shot", 1), ("rebound", 7)]
    # The traced ball rattles on the rim without following gravity, so nothing is claimed.
    assert events[0].result is None


def bounce_height(t: float) -> float:
    """A dribble that touches the floor at 0.4, 1.0, 1.6 s and so on."""
    return BALL_R + 2.8 * abs(math.sin(math.pi * (t - 0.4) / 0.6))


def dribbling(until: float = 3.0) -> Play:
    return Play(
        until, lambda t: (21.0, 31.5, bounce_height(t)), holder=lambda t: 1, marks=(0.2, 1.7)
    )


def test_a_dribble_touches_the_floor_at_each_low_point() -> None:
    low = [b.t for b in dribbling().run() if b.state == "dribble" and b.z == pytest.approx(BALL_R)]
    assert [min(abs(t - at) for t in low) < 0.04 for at in (1.0, 1.6, 2.2)] == [True] * 3


def test_gap_over_two_seconds_is_a_guess() -> None:
    play = Play(5.0, still(22.0, 30.0, 3.5), holder=lambda t: 1, marks=(0.5, 4.5))
    for t in play.candidates:
        if 1.0 < t < 3.5:
            play.candidates[t] = []
    points = play.run()
    hidden = [b for b in points if 1.05 < b.t < 3.45]
    assert hidden and all(
        b.state == "unknown" and not b.seen and b.z is None and b.err_ft > 3 for b in hidden
    )
    assert all(b.holder == 1 and b.seen for b in points if b not in hidden and not 1 < b.t < 3.5)


def test_a_short_gap_stays_with_the_holder() -> None:
    play = Play(3.0, still(22.0, 30.0, 3.5), holder=lambda t: 1, marks=(0.5, 2.0))
    for t in play.candidates:
        if 0.8 < t < 1.7:
            play.candidates[t] = []
    points = play.run()
    assert all(b.holder == 1 and b.state == "held" for b in points)
    assert all(b.seen == (not 0.8 < b.t < 1.7) for b in points)


def test_without_astra_a_long_touch_is_an_unsure_hold() -> None:
    play = Play(2.0, still(22.0, 30.0, 3.5))
    points = play.run()
    assert {b.holder for b in points} == {1} and all(b.err_ft >= 3 for b in points)


def test_a_holder_who_was_not_placed_on_court_is_left_out() -> None:
    play = Play(2.0, still(22.0, 30.0, 3.5), holder=lambda t: 1, marks=(1.0,))
    spot = seen_at(play.view(1.0), (22.0, 30.0, 0.0))
    play.people[1] = [Position(1.0, 1, math.nan, math.nan, math.inf, True, False, spot)]
    points = play.run()  # which also checks that every number is finite
    assert not any(b.holder for b in points)


def test_nothing_found_or_no_court_is_an_empty_path() -> None:
    play = dribbling()
    assert ball_track({t: [] for t in play.candidates}, [], play.people, RIMS, play.views) == []
    lost = [replace(v, ok=False) for v in play.views]
    assert ball_track(play.candidates, play.anchors, play.people, RIMS, lost) == []
