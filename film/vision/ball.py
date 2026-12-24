"""The ball's path on the court, with height from physics.

Astra's marks (anchors) say where the ball is and who holds it about every 1.5 s. The small
model's candidates fill in the frames between. One camera cannot see depth, so a flight gets a
height only when both its ends touch something whose place is known: hands, floor, board or rim.
Everything else is kept, but marked unsure.

Linking candidates and filling gaps are ported from ClutchMetrics model/basketball_pipeline.py
(`link_ball_path`, `fill_ball_gaps`; MIT, see THIRD_PARTY.md). Its shared picture is replaced by
directions from the camera, and its restarts by Astra's marks.
"""

import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import av
import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, find_peaks, sosfilt, spectrogram

from film.domain.types import Anchor, BallPoint, BallState, Box, Position
from film.vision.camera import FULL_WIDTH, View, floor_error, to_floor, to_pixel

Floats = npt.NDArray[np.float64]
Point = tuple[float, float, float]
PathPoint = tuple[float, float, float, bool]  # t, px, py, seen
Sound = tuple[float, Literal["thump", "whistle"]]

GRAVITY = 32.17
BALL_R = 0.39  # feet
PIXEL = 2.0  # how well the ball's centre is found, px

# Linking, in radians seen from the camera
SPEED = 1.2  # per second: 60 ft/s at 50 ft
SLACK = 0.01
FLOOR_CONF = 0.1
FAR_COST = 0.3  # as in ClutchMetrics
LENGTH_COST = 10.0  # per radian, so a detour to a false ball has to pay for itself
STILL = 0.006  # finds this close, seconds apart, are one printed ball
SNAP_PX = 30.0  # an Astra mark is this good, on a picture FULL_WIDTH wide

HOLD_REACH = 3.0  # feet from a player's middle that he can hold or dribble the ball
TOP = 8.5  # higher than this over the holder's spot, it has left his hands
OUT = 3  # finds out of reach in a row that end a hold
TOUCH_S = 0.5  # a hold Astra did not mark must last this long
GAP_S = 0.5  # what happened in a longer gap is only known if one arc explains both sides
LOST_S = 2.0  # after this long unseen, anything may have happened
THUMP_S = 0.1
DRIBBLE_S = 1.5  # bounces further apart are separate dribbles
BREAK_COST = 20.0  # how much better two arcs must fit than one
MAX_MISS = 9.0  # a find this many squared errors off counts no more: it may be a false one
UNSURE_FT = 3.0  # worse than this and the height is not worth giving
DOUBT_S = 0.5  # around an Astra mark that no path can reach


@dataclass(frozen=True)
class Contact:
    kind: Literal["hands", "floor", "board", "rim"]
    xyz: Point
    err_ft: float


@dataclass(frozen=True)
class Segment:
    """A stretch of one state. Times no segment covers are unknown."""

    start: float
    end: float
    state: BallState
    holder: int | None
    start_at: Contact | None
    end_at: Contact | None


# --- Directions


def _view(views: Sequence[View], t: float) -> View | None:
    """The trusted view of the frame at t; views are in time order."""
    i = bisect_left(views, t, key=lambda v: v.t)
    near = min(views[max(i - 1, 0) : i + 1], key=lambda v: abs(v.t - t), default=None)
    return near if near and near.ok and abs(near.t - t) <= 0.02 else None


def _way(view: View, px: tuple[float, float]) -> Floats | None:
    """The court direction the camera sees a pixel in."""
    # A ray meets the floor or, above the horizon, a level higher than any camera stands.
    for z in (0.0, 100.0):
        x, y = to_floor(view, px, z)
        if math.isfinite(x) and math.isfinite(y):
            way = np.array([x, y, z]) - view.lens.position
            return np.asarray(way / np.linalg.norm(way))
    return None


def _angle(a: Any, b: Any) -> Any:
    return np.linalg.norm(a - b, axis=-1)  # small angles between unit vectors


# --- Choosing the path


@dataclass
class _Find:
    t: float
    px: tuple[float, float]
    way: Floats
    reward: float
    unit: float  # radians that one pixel of a FULL_WIDTH picture covers


def _find(view: View, px: tuple[float, float], reward: float) -> _Find | None:
    way = _way(view, px)
    unit = view.lens.size[0] / FULL_WIDTH / view.f
    return None if way is None else _Find(view.t, px, way, reward, unit)


def _without_printed(finds: list[_Find], marks: list[_Find]) -> list[_Find]:
    """Drops spots that stay put although Astra marks the ball elsewhere.

    Two marks have to say so when there are two, because one can be wrong.
    """
    if not marks or not finds:
        return finds
    ways, times = np.array([f.way for f in finds]), np.array([f.t for f in finds])
    against = np.zeros(len(finds), int)
    for mark in marks:
        apart = np.abs(times - mark.t)
        wrong = (apart <= 0.1) & (_angle(ways, mark.way) > SPEED * apart + SNAP_PX * mark.unit)
        if wrong.any():
            against += _angle(ways[:, None], ways[wrong][None]).min(1) < STILL
    return [f for f, count in zip(finds, against, strict=True) if count < min(2, len(marks))]


def _chain(finds: list[_Find], first: _Find | None, last: _Find | None) -> list[_Find] | None:
    """The best path a ball could take through the finds, between two marks if they are given.

    Finds may be skipped. None when the last mark cannot be reached from the first.
    """
    low = first.t if first else -math.inf
    high = last.t if last else math.inf
    row = [f for f in finds if low < f.t < high]
    row = ([first] if first else []) + row + ([last] if last else [])
    if not row:
        return []
    times, ways = np.array([f.t for f in row]), np.array([f.way for f in row])
    score, back = np.full(len(row), -np.inf), np.full(len(row), -1)
    for i, find in enumerate(row):
        if not first or i == 0:
            score[i] = find.reward
        gap = find.t - times[:i]
        far = _angle(ways[:i], find.way)
        limit = SPEED * gap + SLACK
        link = score[:i] + find.reward - FAR_COST * far / limit - LENGTH_COST * far
        link[(gap <= 0) | (far > limit)] = -np.inf
        if i and link.max() > score[i]:
            back[i] = link.argmax()
            score[i] = link[back[i]]
    at = len(row) - 1 if last else int(score.argmax())
    if not np.isfinite(score[at]):
        return None
    path = [row[at]]
    while back[at] >= 0:
        at = int(back[at])
        path.append(row[at])
    return path[::-1]


def _contradicted(mark: _Find, chain: list[_Find] | None) -> bool:
    """Was the ball followed without a break, somewhere else, while Astra marked it here?"""
    if not chain:
        return False
    # A jump while unseen could be a jump onto a false ball, so then Astra is believed.
    for a, b in pairwise(chain):
        if b.t - a.t > 0.1 and _angle(a.way, b.way) > 2 * SNAP_PX * mark.unit:
            return False
    before = [f for f in chain if mark.t - 0.15 <= f.t <= mark.t]
    after = [f for f in chain if mark.t <= f.t <= mark.t + 0.15]
    return bool(before and after) and all(
        _angle(f.way, mark.way) > SPEED * abs(f.t - mark.t) + 2 * SNAP_PX * mark.unit
        for f in (before[-1], after[0])
    )


def choose_path(
    candidates: Mapping[float, list[Box]], views: Sequence[View], anchors: Sequence[Anchor] = ()
) -> list[PathPoint]:
    """Where the ball is in the picture at every searched frame and mark, first to last find.

    Frames without a trusted view are left out. A mark that contradicts an unbroken path through
    the marks around it is dropped.
    """
    finds: list[_Find] = []
    for t, boxes in sorted(candidates.items()):
        view = _view(views, t)
        for box in boxes if view else []:
            assert view is not None
            centre = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
            find = _find(view, centre, box.conf - FLOOR_CONF)
            if find:
                finds.append(replace(find, t=t))
    marks: list[_Find] = []
    for anchor in sorted(anchors, key=lambda a: a.t):
        view = _view(views, anchor.t)
        mark = _find(view, anchor.ball, 0.5) if view and anchor.ball else None
        if mark:
            marks.append(replace(mark, t=anchor.t))
    finds = _without_printed(finds, marks)

    # The small model places the ball better than Astra does, once Astra says which one it is.
    snapped: list[_Find] = []
    for mark in marks:
        near = [
            f
            for f in finds
            if abs(f.t - mark.t) <= 0.04 and _angle(f.way, mark.way) <= SNAP_PX * mark.unit
        ]
        best = min(near, key=lambda f: (abs(f.t - mark.t), _angle(f.way, mark.way)), default=mark)
        if not snapped or best.t > snapped[-1].t:
            snapped.append(best)

    kept: list[_Find | None] = [None]  # None: open ends
    chains: list[list[_Find]] = []
    for n, stop in enumerate([*snapped, None]):
        if stop and not any(stop is f for f in finds):
            later = snapped[n + 1] if n + 1 < len(snapped) else None
            if (kept[-1] or later) and _contradicted(stop, _chain(finds, kept[-1], later)):
                continue
        chain = _chain(finds, kept[-1], stop)
        if chain is None:  # no ball is that fast; the mark before it is as good, so keep that
            continue
        kept.append(stop)
        chains.append(chain)
    path = {f.t: f for chain in chains for f in chain}
    if not path:
        return []

    known = [path[t] for t in sorted(path)]
    out: list[PathPoint] = []
    for t in sorted({*candidates, *path}):
        if t in path:
            out.append((t, *path[t].px, True))
        elif known[0].t < t < known[-1].t and (view := _view(views, t)):
            i = bisect_left(known, t, key=lambda f: f.t)
            a, b = known[i - 1], known[i]
            way = a.way + (b.way - a.way) * (t - a.t) / (b.t - a.t)
            x, y, z = view.lens.position + 50 * way
            px = to_pixel(view, (float(x), float(y), float(z)))
            if math.isfinite(px[0]) and math.isfinite(px[1]):
                out.append((t, *px, False))
    return out


# --- Flights


class _Sight:
    """The path as rays from the camera."""

    def __init__(self, path: Sequence[PathPoint], views: Sequence[View]) -> None:
        n = len(path)
        self.t = np.array([p[0] for p in path])
        self.px = [(p[1], p[2]) for p in path]
        self.views = [_view(views, p[0]) for p in path]
        self.eye, self.way = np.full((n, 3), math.nan), np.full((n, 3), math.nan)
        self.sharp = np.full(n, math.nan)  # radians the ball's direction may be off
        for i, view in enumerate(self.views):
            way = _way(view, self.px[i]) if view else None
            if view and way is not None:
                self.eye[i], self.way[i], self.sharp[i] = view.lens.position, way, PIXEL / view.f
        self.seen = np.array([p[3] for p in path], bool) & np.isfinite(self.way[:, 0])
        flat = np.hypot(self.way[:, 0], self.way[:, 1])
        # Two directions across each ray: level, and square to that.
        level = np.stack([-self.way[:, 1] / flat, self.way[:, 0] / flat, 0 * flat], -1)
        self.across = np.stack([level, np.cross(self.way, level)], 1)

    def beside(self, x: Any, y: Any) -> tuple[Floats, Floats]:
        """How far each ray passes from the upright line at (x, y), and how high up."""
        dx, dy = x - self.eye[:, 0], y - self.eye[:, 1]
        wx, wy, wz = self.way.T
        flat = np.hypot(wx, wy)
        along = (dx * wx + dy * wy) / flat**2
        miss = np.where(along > 0, np.abs(dx * wy - dy * wx) / flat, math.inf)
        return miss, self.eye[:, 2] + along * wz

    def from_point(self, xyz: Point) -> Floats:
        """How far each ray passes from a point, in feet."""
        return np.asarray(np.linalg.norm(np.cross(np.array(xyz) - self.eye, self.way), axis=1))


@dataclass
class _Arc:
    """Free flight: place and speed at t0, and how sure they are."""

    t0: float
    g: float
    p: Floats
    cov: Floats
    cost: float
    off: float  # mean squared miss, in expected errors

    def at(self, t: float) -> Floats:
        s = t - self.t0
        return np.asarray(self.p[:3] + self.p[3:] * s - np.array([0, 0, self.g / 2 * s * s]))

    def err(self, t: float) -> float:
        s = t - self.t0
        move = np.hstack([np.eye(3), np.eye(3) * s])
        spread = float(np.sqrt(np.trace(move @ self.cov @ move.T)))
        return spread * max(1.0, math.sqrt(self.off))


# With nothing to tie it to, a ball is somewhere over the court at a speed people throw at.
_USUAL = np.array([42.0, 25.0, 6.0, 0.0, 0.0, 0.0])
_USUAL_ERR = np.array([40.0, 25.0, 6.0, 40.0, 40.0, 40.0])


def _arc(sight: _Sight, rows: Any, ties: Sequence[tuple[float, Contact]], g: float) -> _Arc:
    """The free flight that best fits the seen rays and the contacts. Linear, because a point on
    an arc at a known time is linear in the arc's start and speed."""
    rows = np.asarray(rows, int)
    rows = rows[sight.seen[rows]]
    times = np.concatenate([sight.t[rows], [t for t, _ in ties]])
    t0 = float(times.mean()) if len(times) else 0.0
    s = sight.t[rows] - t0
    across = sight.across[rows]
    fall = across[:, :, 2] * (g / 2 * s**2)[:, None]
    lines = np.concatenate([across, across * s[:, None, None]], -1).reshape(-1, 6)
    goals = (np.einsum("nij,nj->ni", across, sight.eye[rows]) + fall).ravel()

    tied, tied_goals = [], []
    for t, contact in ties:
        s_c = t - t0
        tied.append(np.hstack([np.eye(3), np.eye(3) * s_c]) / contact.err_ft)
        lifted = np.array(contact.xyz) + [0, 0, g / 2 * s_c * s_c]
        tied_goals.append(lifted / contact.err_ft)
    hold = np.vstack([*tied, np.diag(1 / _USUAL_ERR)])
    hold_goal = np.concatenate([*tied_goals, _USUAL / _USUAL_ERR])

    place = np.array(ties[0][1].xyz) if ties else _USUAL[:3]
    far = np.linalg.norm(place - sight.eye[rows], axis=1)
    trust = np.ones(len(rows))
    p, cov = _USUAL, np.diag(_USUAL_ERR**2)
    for _ in range(5):
        weight = np.repeat(np.sqrt(trust) / (sight.sharp[rows] * far), 2)
        a = np.vstack([lines * weight[:, None], hold])
        b = np.concatenate([goals * weight, hold_goal])
        cov = np.linalg.inv(a.T @ a)
        p = cov @ (a.T @ b)
        where = p[:3] + np.outer(s, p[3:]) - np.outer(g / 2 * s**2, [0, 0, 1])
        far = np.maximum(np.linalg.norm(where - sight.eye[rows], axis=1), 5.0)
        miss = (lines @ p - goals).reshape(-1, 2) / (sight.sharp[rows] * far)[:, None]
        square = (miss**2).sum(1)
        trust = 1 / np.sqrt(1 + square)  # soft L1, so one false find does not bend the arc
    ends = hold[:-6] @ p - hold_goal[:-6]
    each = np.concatenate([square, (ends.reshape(-1, 3) ** 2).sum(1)])
    capped = np.minimum(each, MAX_MISS)
    return _Arc(t0, g, p, cov, float(capped.sum()), float(capped.mean()) if len(each) else 0.0)


def fly(
    points: Sequence[PathPoint],
    start_at: Contact | None,
    end_at: Contact | None,
    views: Sequence[View],
    rate: float = 1.0,
) -> list[BallPoint]:
    """One free flight, touching `start_at` at the first point's time and `end_at` at the last's.

    `rate` is the playback speed: at half speed things fall a quarter as fast on the video's
    clock. With a loose end the depth is a guess, so there is no height.
    """
    if not points:
        return []
    sight = _Sight(points, views)
    ends = ((points[0][0], start_at), (points[-1][0], end_at))
    ties = [(t, contact) for t, contact in ends if contact]
    arc = _arc(sight, range(len(points)), ties, GRAVITY * rate**2)
    out = []
    for i, (t, _, _, seen) in enumerate(points):
        x, y, z = (float(v) for v in arc.at(t))
        view = sight.views[i]
        camera = 0.0
        if view:
            # A floor error is mostly along the grazing ray; across it, where a tied ball can
            # still be off, it is smaller by the ray's slope.
            eye = view.lens.position
            camera = view.err_ft * min(1.0, float(eye[2]) / math.dist(eye, (x, y, z)))
        err = math.hypot(arc.err(t), camera)
        sure = len(ties) == 2 and err <= UNSURE_FT and arc.off <= MAX_MISS / 2
        if not sure:
            err = max(err, UNSURE_FT + 0.5)
        out.append(
            BallPoint(
                t, x, y, max(z, BALL_R) if sure else None, err, "unknown", None, seen and sure
            )
        )
    return out


# --- Who has it, and what it touched


def _stand(rows: list[Position], times: Any) -> Floats:
    """x, y and error of one player at each time; nan where he was not followed."""
    good = sorted((p for p in rows if math.isfinite(p.x + p.y + p.err_ft)), key=lambda p: p.t)
    times = np.asarray(times, float)
    if not good:
        return np.full((len(times), 3), math.nan)
    known = np.array([p.t for p in good])
    out = np.stack(
        [np.interp(times, known, [getattr(p, k) for p in good]) for k in ("x", "y", "err_ft")], 1
    )
    after = np.searchsorted(known, times)
    last = known[np.minimum(after, len(known) - 1)] - times
    first = times - known[np.maximum(after - 1, 0)]
    # Between two sightings up to 1 s apart, or within half a second of one.
    near = np.minimum(np.abs(last), np.abs(first)) <= 0.5
    out[~near] = math.nan
    return out


def _tracks_of(
    anchor: Anchor, people: Mapping[int, list[Position]], view: View | None
) -> dict[str, int]:
    """The track of each player Astra marked, pairing everyone at once by place in the picture."""
    spots: dict[int, tuple[float, float]] = {}
    for track, rows in people.items():
        x, y, _ = _stand(rows, [anchor.t])[0]
        if view and math.isfinite(x):
            spots[track] = to_pixel(view, (float(x), float(y), 0.0))
        elif rows:
            near = min(rows, key=lambda p: abs(p.t - anchor.t))
            if near.img and abs(near.t - anchor.t) <= 0.1:
                spots[track] = near.img
    spots = {i: s for i, s in spots.items() if math.isfinite(s[0] + s[1])}
    if not spots or not anchor.players:
        return {}
    limit = 80.0 * (view.lens.size[0] / FULL_WIDTH if view else 1.0)
    apart = np.array([[math.dist(p.px, s) for s in spots.values()] for p in anchor.players])
    tracks = list(spots)
    return {
        anchor.players[i].id: tracks[j]
        for i, j in zip(*linear_sum_assignment(np.minimum(apart, limit)), strict=True)
        if apart[i, j] < limit
    }


def _disputed(path: Sequence[PathPoint], anchor: Anchor, views: Sequence[View]) -> bool:
    """Did the path go somewhere other than where Astra marked the ball?"""
    view = _view(views, anchor.t)
    if not view or not anchor.ball or not path:
        return False
    i = bisect_left(path, anchor.t, key=lambda p: p[0])
    near = min(path[max(i - 1, 0) : i + 1], key=lambda p: abs(p[0] - anchor.t))
    scale = view.lens.size[0] / FULL_WIDTH
    return (
        abs(near[0] - anchor.t) <= 0.1 and math.dist(near[1:3], anchor.ball) > 2 * SNAP_PX * scale
    )


@dataclass
class _Hold:
    track: int
    first: int  # path rows
    last: int
    seed: int
    err: float  # feet the ball may be from the player's middle
    hands_err: float = 1.5  # how well the ends are placed


class _Finder:
    def __init__(
        self,
        path: Sequence[PathPoint],
        people: Mapping[int, list[Position]],
        rims: Mapping[str, Point],
        views: Sequence[View],
        anchors: Sequence[Anchor],
        sounds: Iterable[Sound],
        rate: float,
    ) -> None:
        self.path, self.views, self.rims = path, views, rims
        self.sight = _Sight(path, views)
        self.t, self.seen = self.sight.t, self.sight.seen
        self.g = GRAVITY * rate**2
        self.thumps = [t for t, kind in sounds if kind == "thump"]
        self.spot = {i: _stand(rows, self.t) for i, rows in people.items()}
        self.miss: dict[int, Floats] = {}
        self.high: dict[int, Floats] = {}
        self.reach: dict[int, npt.NDArray[np.bool_]] = {}
        for i, spot in self.spot.items():
            miss, high = self.sight.beside(spot[:, 0], spot[:, 1])
            near = miss <= HOLD_REACH + np.minimum(spot[:, 2], 2.0)
            self.miss[i], self.high[i] = miss, high
            self.reach[i] = near & (high >= -1.5) & (high <= TOP)
        self.seeds: list[tuple[int, int]] = []
        for anchor in sorted(anchors, key=lambda a: a.t):
            if anchor.holder is None:
                continue
            track = _tracks_of(anchor, people, _view(views, anchor.t)).get(anchor.holder)
            row = int(np.abs(self.t - anchor.t).argmin())
            if track is None or abs(self.t[row] - anchor.t) > 0.05:
                continue
            if not math.isfinite(self.spot[track][row][0]):  # matched, but not placed on court
                continue
            # When the mark itself is not believed, the name needs the path's support.
            if _disputed(path, anchor, views) and not self.reach[track][row]:
                continue
            if not self.seeds or row > self.seeds[-1][0]:
                self.seeds.append((row, track))
        self.out: list[Segment] = []

    def run(self) -> list[Segment]:
        holds = self.holds()
        for hold in holds:
            self.held(hold)
        edges: list[_Hold | None] = [None, *holds, None]
        for a, b in pairwise(edges):
            self.free(a.last if a else 0, b.first if b else len(self.t) - 1, a, b)
        return sorted(self.out, key=lambda s: (s.start, s.end))

    # Holds

    def grow(self, row: int, step: int, stop: int, track: int, same: bool) -> int:
        """The last find within the holder's reach, going from Astra's mark towards `stop`."""
        best = last_seen = row
        out = 0
        for i in range(row + step, stop + step, step):
            if not self.seen[i]:
                continue
            gap = abs(self.t[i] - self.t[last_seen])
            if gap > (LOST_S if same else GAP_S):
                break
            last_seen = i
            if self.reach[track][i]:
                best, out = i, 0
            else:
                out += 1
                if out == OUT:
                    break
        return best

    def holds(self) -> list[_Hold]:
        out: list[_Hold] = []
        for n, (row, track) in enumerate(self.seeds):
            before = self.seeds[n - 1] if n else (0, None)
            after = self.seeds[n + 1] if n + 1 < len(self.seeds) else (len(self.t) - 1, None)
            # Never onto the row where Astra gives the ball to someone else.
            low = before[0] + (before[1] not in (None, track))
            high = after[0] - (after[1] not in (None, track))
            first = self.grow(row, -1, low, track, before[1] == track)
            last = self.grow(row, 1, high, track, after[1] == track)
            hold = _Hold(track, first, last, row, 1.0)
            previous = out[-1] if out else None
            if previous and previous.track == track:
                between = np.arange(previous.last + 1, first)
                left = (self.seen[between] & ~self.reach[track][between]).any()
                if first <= previous.last or (
                    not left and self.t[first] - self.t[previous.last] <= LOST_S
                ):
                    previous.last, previous.seed = max(previous.last, last), row
                    continue
            elif previous and first <= previous.last:
                self.hand_over(previous, hold)
            out.append(hold)
        return out

    def hand_over(self, a: _Hold, b: _Hold) -> None:
        """Both could have it for a while: change hands where the ball gets nearer to the other."""
        rows = np.arange(max(b.first, a.seed), min(a.last, b.seed) + 1)
        near_a = np.minimum(np.nan_to_num(self.miss[a.track][rows], nan=10.0), 10.0)
        near_b = np.minimum(np.nan_to_num(self.miss[b.track][rows], nan=10.0), 10.0)
        cut = int(rows[np.argmin(np.cumsum(near_a) + near_b.sum() - np.cumsum(near_b))])
        a.last, b.first = min(cut, b.seed - 1), min(cut + 1, b.seed)
        apart = math.dist(self.spot[a.track][cut][:2], self.spot[b.track][cut][:2])
        if apart > 2 * HOLD_REACH:
            # One stands behind the other: the pass went along the camera's line of sight, so
            # it took time that cannot be seen. 30 ft/s is an ordinary pass.
            half = apart / 30 / 2
            middle = (self.t[a.last] + self.t[b.first]) / 2
            a.last = max(a.seed, int(np.searchsorted(self.t, middle - half, "right")) - 1)
            b.first = min(b.seed, int(np.searchsorted(self.t, middle + half)))
            a.hands_err = b.hands_err = 3.0

    def hands(self, hold: _Hold, row: int) -> Contact:
        """The point of the ball's ray nearest to the player."""
        x, y, err = self.spot[hold.track][row]
        miss, high = self.miss[hold.track][row], self.high[hold.track][row]
        if not math.isfinite(miss + high):
            return Contact("hands", (float(x), float(y), 3.5), hold.hands_err + 3.0)
        eye, way = self.sight.eye[row], self.sight.way[row]
        flat = way[:2] / np.linalg.norm(way[:2])
        nearest = eye[:2] + flat * ((np.array([x, y]) - eye[:2]) @ flat)
        beyond = max(0.0, float(miss) - HOLD_REACH)
        height = min(max(float(high), BALL_R), 10.0)
        return Contact(
            "hands",
            (float(nearest[0]), float(nearest[1]), height),
            math.hypot(hold.hands_err, float(err), beyond),
        )

    def held(self, hold: _Hold) -> None:
        """Splits a hold into holding and dribbling."""
        rows = np.arange(hold.first, hold.last + 1)
        spot = self.spot[hold.track]
        rows = rows[np.isfinite(spot[rows, 0])]
        if not len(rows):
            return

        def body(t: float) -> Contact:
            x, y, err = (float(np.interp(t, self.t[rows], spot[rows, k])) for k in range(3))
            row = int(np.abs(self.t - t).argmin())
            miss = float(self.miss[hold.track][row])
            beyond = max(0.0, miss - HOLD_REACH) if math.isfinite(miss) else 0.0
            return Contact("hands", (x, y, 3.5), math.hypot(hold.err, err, beyond))

        def add(start: float, end: float, state: BallState, a: Contact, b: Contact) -> None:
            if end > start or state == "held":
                self.out.append(Segment(start, end, state, hold.track, a, b))

        start, end = float(self.t[rows[0]]), float(self.t[rows[-1]])
        seen = rows[self.seen[rows]]
        low, _ = find_peaks(-self.high[hold.track][seen], height=-1.8, prominence=1.0)
        bounces = [self.bounce(int(i), hold.track) for i in seen[low]]
        bounces = [b for b in bounces if start < b[0] < end]
        groups: list[list[tuple[float, Contact]]] = []
        for bounce in bounces:
            if groups and bounce[0] - groups[-1][-1][0] <= 0.15:
                continue
            if groups and bounce[0] - groups[-1][-1][0] <= DRIBBLE_S:
                groups[-1].append(bounce)
            else:
                groups.append([bounce])
        at = start
        for group in groups:
            # From the hand down to the first bounce, and up from the last.
            gaps = [b[0] - a[0] for a, b in pairwise(group)]
            half = min(gaps) / 2 if gaps else 0.3
            down, up = max(at, group[0][0] - half), min(end, group[-1][0] + half)
            if down > at:
                add(at, down, "held", body(at), body(down))
            touches = [(down, body(down)), *group, (up, body(up))]
            for (a, a_at), (b, b_at) in pairwise(touches):
                add(a, b, "dribble", a_at, b_at)
            at = up
        if at < end or not groups:
            add(at, end, "held", body(at), body(end))

    def thump(self, t: float) -> float:
        near = min(self.thumps, key=lambda s: abs(s - t), default=math.inf)
        return near if abs(near - t) <= THUMP_S else t

    def on_floor(self, row: int) -> Contact | None:
        view = self.sight.views[row]
        if view is None:
            return None
        x, y = to_floor(view, self.sight.px[row], BALL_R)
        err = math.hypot(floor_error(view, self.sight.px[row], PIXEL), 0.3)
        return Contact("floor", (x, y, BALL_R), err) if math.isfinite(x + y + err) else None

    def bounce(self, row: int, track: int) -> tuple[float, Contact]:
        contact = self.on_floor(row)
        x, y, err = (float(v) for v in self.spot[track][row])
        if contact is None or math.dist(contact.xyz[:2], (x, y)) > 2 * HOLD_REACH:
            contact = Contact("floor", (x, y, BALL_R), math.hypot(2.0, err))
        return self.thump(float(self.t[row])), contact

    # Between holds

    def free(self, i: int, j: int, a: _Hold | None, b: _Hold | None) -> None:
        if j <= i or (a and b and j - i <= 1):
            return
        hold = self.touch_between(i + 1 if a else i, j - 1 if b else j)
        if hold:
            self.held(hold)
            self.free(i, hold.first, a, hold)
            self.free(hold.last, j, hold, b)
        else:
            self.flight(i, j, a, b)

    def touch_between(self, i: int, j: int) -> _Hold | None:
        """The longest stretch the ball stayed by one player without flying freely. Astra did
        not say so, so it is unsure."""
        rows = np.arange(i, j + 1)
        rows = rows[self.seen[rows]]
        best: tuple[float, _Hold] | None = None
        for track, reach in self.reach.items():
            inside = rows[reach[rows]]
            if not len(inside):
                continue
            # A run ends at OUT finds elsewhere, or at a gap.
            order = np.searchsorted(rows, inside)
            cuts = (np.diff(order) > OUT) | (np.diff(self.t[inside]) > GAP_S)
            for run in np.split(inside, np.flatnonzero(cuts) + 1):
                long = float(self.t[run[-1]] - self.t[run[0]])
                if long < TOUCH_S:
                    continue
                worth = long / (1 + float(self.miss[track][run].mean()))
                if (best is None or worth > best[0]) and _arc(self.sight, run, [], self.g).off > 2:
                    first, last = int(run[0]), int(run[-1])
                    best = worth, _Hold(track, first, last, first, UNSURE_FT)
        return best[1] if best else None

    def flight(self, i: int, j: int, a: _Hold | None, b: _Hold | None) -> None:
        rows = np.arange(i, j + 1)
        rows = rows[self.seen[rows]]
        if len(rows) < 2:
            return
        for p, q in pairwise(rows):
            gap = self.t[q] - self.t[p]
            sides = (rows <= p).sum(), (rows >= q).sum()
            if gap > LOST_S or (gap > GAP_S and min(sides) < 3):
                self.flight(i, int(p), a, None)
                self.flight(int(q), j, None, b)
                return

        nodes: list[tuple[float, Contact | None]] = [
            (float(self.t[rows[0]]), self.hands(a, i) if a and rows[0] == i else None),
            (float(self.t[rows[-1]]), self.hands(b, j) if b and rows[-1] == j else None),
        ]
        nodes[1:1] = self.through(rows)
        times = [t for t, _ in nodes]
        for start, end in pairwise(times):
            inside = rows[(self.t[rows] >= start) & (self.t[rows] <= end)]
            nodes += self.breaks(inside)
        nodes.sort(key=lambda n: n[0])

        hoop = [t for t, c in nodes if c and c.kind in ("rim", "board")]
        until = max(hoop, default=-math.inf)
        if not hoop:
            for rim in self.rims.values():
                far = self.sight.from_point(rim)[rows]
                if far.min() <= 2.5:  # only a ball about rim high is in line with a rim
                    until = max(until, float(self.t[rows[far.argmin()]]))
        rest: BallState = "pass" if a and b and a.track != b.track and not hoop else "loose"
        for (start, start_at), (end, end_at) in pairwise(nodes):
            if end > start:
                state: BallState = "shot" if start < until else rest
                self.out.append(Segment(start, end, state, None, start_at, end_at))

    def through(self, rows: Any) -> list[tuple[float, Contact | None]]:
        """The ball seen dropping through a rim: at the rim, then lower in line with the net.

        A ball in front of or behind the rim looks the same from one camera, but only a net slows
        it. If one free flight explains both sides, nothing is claimed here, and the flight's
        own ends decide how close it came.
        """
        for x, y, z in self.rims.values():
            miss, high = self.sight.beside(x, y)
            for p, q in pairwise(rows):
                if self.t[q] - self.t[p] > 0.2 or not high[p] >= z > high[q]:
                    continue
                part = float((high[p] - z) / (high[p] - high[q]))
                if miss[p] + (miss[q] - miss[p]) * part > 0.6:
                    continue
                net = [
                    int(r)
                    for r in rows
                    if q <= r
                    and self.t[r] <= self.t[p] + 0.35
                    and miss[r] <= 0.9
                    and z - 3 <= high[r] <= z - 0.7
                ]
                # Not so long after that the ball could have reached the floor.
                near = rows[(self.t[rows] >= self.t[p] - 0.5) & (self.t[rows] <= self.t[p] + 0.3)]
                whole, above, below = (
                    _arc(self.sight, part_rows, [], self.g).cost
                    for part_rows in (near, near[near <= p], near[near > p])
                )
                if net and whole > above + below + BREAK_COST:
                    out = net[0]
                    crossed = float(self.t[p] + (self.t[q] - self.t[p]) * part)
                    return [
                        (crossed, Contact("rim", (x, y, z), 0.4)),
                        (float(self.t[out]), Contact("rim", (x, y, float(high[out])), 0.6)),
                    ]
        return []

    def breaks(self, rows: Any) -> list[tuple[float, Contact | None]]:
        """Moments where one free flight cannot explain the path, and what was touched there."""
        if len(rows) < 5:
            return []
        whole = _arc(self.sight, rows, [], self.g)
        if whole.cost <= BREAK_COST:
            return []
        splits = [
            (_arc(self.sight, rows[:k], [], self.g), _arc(self.sight, rows[k:], [], self.g), k)
            for k in range(2, len(rows) - 1)
        ]
        left, right, k = min(splits, key=lambda s: s[0].cost + s[1].cost)
        if left.cost + right.cost + BREAK_COST >= whole.cost:
            return []
        before, after = int(rows[k - 1]), int(rows[k])
        t, contact = (float(self.t[before]) + float(self.t[after])) / 2, None
        if self.t[after] - self.t[before] <= 0.2:
            t, contact = self.touched(rows[:k], rows[k:], left, right)
        return [*self.breaks(rows[:k]), (t, contact), *self.breaks(rows[k:])]

    def touched(
        self, before: Any, after: Any, left: _Arc, right: _Arc
    ) -> tuple[float, Contact | None]:
        """When two flights meet, and the rim, board or floor there if both flights allow it."""
        a, b = int(before[-1]), int(after[0])
        eye = self.sight.eye[a]

        def ray(arc: _Arc, t: float) -> Floats:
            way = arc.at(t) - eye
            return np.asarray(way / np.linalg.norm(way))

        times = np.linspace(self.t[a], self.t[b], 9)
        t = float(min(times, key=lambda s: _angle(ray(left, s), ray(right, s))))
        way = ray(left, t) + ray(right, t)
        way /= np.linalg.norm(way)

        def allowed(contact: Contact, at: float) -> bool:
            sides = ((before, left), (after, right))
            return all(
                _arc(self.sight, rows, [(at, contact)], self.g).cost <= free.cost + 10
                for rows, free in sides
            )

        for rim in self.rims.values():
            off = float(np.linalg.norm(np.cross(np.array(rim) - eye, way)))
            soon = after[self.t[after] <= t + 0.5]
            later = float(self.sight.from_point(rim)[soon].min()) if len(soon) else math.inf
            board = self.board(rim, eye, way, float(self.sight.sharp[a]))
            # Off the glass the ball still has to get to the rim.
            if board and (off > 1.3 or later < off - 0.3) and allowed(board, t):
                return t, board
            on_rim = Contact("rim", rim, 0.8)
            if off <= 1.3 and allowed(on_rim, t):
                return t, on_rim

        down = (
            (ray(left, t) - ray(left, t - 0.02))[2] < 0 < (ray(right, t + 0.02) - ray(right, t))[2]
        )
        # Where the two flights meet is a better floor spot than either frame beside it.
        view = self.sight.views[a]
        if down and view and way[2] < 0:
            x, y, z = eye + way * (BALL_R - eye[2]) / way[2]
            err = math.hypot(floor_error(view, self.sight.px[a], PIXEL), 0.5)
            if -6 <= x <= 90 and -6 <= y <= 56 and math.isfinite(err):
                floor = Contact("floor", (float(x), float(y), float(z)), err)
                if allowed(floor, t):
                    return self.thump(t), floor
        return t, None

    def board(self, rim: Point, eye: Floats, way: Floats, sharp: float) -> Contact | None:
        """Where the ray meets the glass above the rim. The face is 1.25 ft behind the rim's
        centre and its top 13 ft up in every gym; lower down, boards differ."""
        out = -1.0 if rim[0] < 42 else 1.0
        plane = rim[0] + out * (1.25 - BALL_R)
        if abs(way[0]) < 1e-3 or (plane - eye[0]) / way[0] <= 0:
            return None
        along = (plane - eye[0]) / way[0]
        _, y, z = eye + along * way
        if abs(y - rim[1]) > 3.3 or not rim[2] + 0.6 <= z <= 13.3:
            return None
        err = math.hypot(0.5, sharp * along / abs(way[0]))
        return Contact("board", (float(plane), float(y), float(z)), float(err))


def segment(
    path: Sequence[PathPoint],
    people: Mapping[int, list[Position]],
    rims: Mapping[str, Point],
    views: Sequence[View],
    anchors: Sequence[Anchor] = (),
    sounds: Iterable[Sound] = (),
    rate: float = 1.0,
) -> list[Segment]:
    """Holds, dribbles and flights, with what the ball touched at each end.

    The holder at an anchor is Astra's; between anchors he keeps it while the ball stays in his
    reach. Times that no segment covers are unknown.
    """
    if not path:
        return []
    return _Finder(path, people, rims, views, anchors, sounds, rate).run()


# --- Sound


def sounds(video: Path, start_s: float, end_s: float) -> list[Sound]:
    """Thumps (ball on floor) and whistles in start_s <= time < end_s, on the video's clock."""
    rate = 16000
    base = start_s - 0.5  # so that a sound right at the start still has a before
    wave = np.zeros(max(0, math.ceil((end_s - base) * rate)), np.float32)
    with av.open(str(video)) as container:
        if not container.streams.audio or not len(wave):
            return []
        stream = container.streams.audio[0]
        first = float((stream.start_time or 0) * (stream.time_base or 0))
        if base > first + 1:
            container.seek(int((base - 1) * av.time_base))
            stream = container.streams.audio[0]
        resampler = av.AudioResampler("fltp", "mono", rate)
        for frame in container.decode(stream):
            if frame.time is not None and frame.time >= end_s:
                break
            for part in resampler.resample(frame):
                if part.time is None:
                    continue
                at = round((part.time - base) * rate)
                data = part.to_ndarray()[0][max(0, -at) :]
                at = max(at, 0)
                data = data[: max(0, len(wave) - at)]
                wave[at : at + len(data)] = data
    found: list[Sound] = [(base + t, "thump") for t in _thumps(wave, rate)]
    found += [(base + t, "whistle") for t in _whistles(wave, rate)]
    return sorted(s for s in found if start_s <= s[0] < end_s)


def _thumps(wave: npt.NDArray[np.float32], rate: int) -> list[float]:
    """Sudden rises of the loudness between 50 and 300 Hz."""
    low = sosfilt(butter(2, (50, 300), "bandpass", fs=rate, output="sos"), wave)
    step = rate // 100
    count = len(low) // step
    loud = np.sqrt((low[: count * step].reshape(count, step) ** 2).mean(1)) + 1e-4
    out: list[float] = []
    for i in range(10, count - 3):
        before = float(np.median(loud[i - 10 : i]))
        peak = float(loud[i : i + 3].max())
        # The first loud 10 ms step, with the peak right behind it.
        rises = loud[i] > 3 * before and peak > 5 * before and peak > 0.005
        if rises and (not out or i / 100 - out[-1] > 0.15):
            out.append(i / 100)
    return out


def _whistles(wave: npt.NDArray[np.float32], rate: int) -> list[float]:
    """A steady tone between 2 and 4.5 kHz for a quarter of a second or more."""
    if len(wave) < 1024:
        return []
    pitch, times, power = spectrogram(wave, rate, nperseg=1024, noverlap=768)
    heard = power[pitch >= 300]
    band = power[(pitch >= 2000) & (pitch <= 4500)]
    peak = band.argmax(0)
    # A tone is a few of the 16 Hz bins wide.
    near = np.abs(np.arange(len(band))[:, None] - peak) <= 6
    tone = (band * near).sum(0) > 0.5 * heard.sum(0) + 1e-12
    need = math.ceil(0.25 / float(times[1] - times[0])) if len(times) > 1 else 1
    out: list[float] = []
    run = 0
    for i in range(len(times)):
        steady = run == 0 or abs(int(peak[i]) - int(peak[i - 1])) <= 12
        run = (run + 1 if steady else 1) if tone[i] else 0
        if run == need:
            out.append(float(times[i - need + 1]))
    return out


# --- All together


def _bounced(seg: Segment, t: float) -> tuple[Point, float]:
    """A dribble between two touches: straight along the floor, highest at the hand."""
    assert seg.start_at and seg.end_at
    a, b = seg.start_at, seg.end_at
    part = (t - seg.start) / (seg.end - seg.start)
    x, y = (a.xyz[k] + (b.xyz[k] - a.xyz[k]) * part for k in (0, 1))
    if a.kind == b.kind == "floor":
        rise = math.sin(math.pi * part)
    else:
        rise = math.sin(math.pi / 2 * (part if a.kind == "floor" else 1 - part))
    return (x, y, BALL_R + (3.5 - BALL_R) * rise), max(a.err_ft, b.err_ft)


def ball_track(
    candidates: Mapping[float, list[Box]],
    anchors: Sequence[Anchor],
    sounds: Iterable[Sound],
    people: Mapping[int, list[Position]],
    rims: Mapping[str, Point],
    views: Sequence[View],
    rate: float = 1.0,
) -> list[BallPoint]:
    """The ball at every searched frame, plus the exact moments it touched something.

    `candidates` has an entry only for frames that were searched. Where nothing says what the
    ball did, its state is unknown, its place a straight line between known ones, and its error
    grows with the time since. Empty when the ball or the court was never found.
    """
    views = sorted(views, key=lambda v: v.t)
    path = choose_path(candidates, views, anchors)
    segments = segment(path, people, rims, views, anchors, sounds, rate)
    times = [p[0] for p in path]
    seen_at = {p[0]: p[3] for p in path}
    flights: dict[float, BallPoint] = {}
    holds: dict[float, BallPoint] = {}
    for seg in segments:
        inside = path[bisect_left(times, seg.start) : bisect_left(times, seg.end)]
        inside += [p for p in path[bisect_left(times, seg.end) :][:1] if p[0] == seg.end]
        if seg.holder is None:
            points = list(inside)
            for t in (seg.start, seg.end):  # a touch usually falls between two frames
                if t not in seen_at:
                    px, py = (float(np.interp(t, times, [p[k] for p in path])) for k in (1, 2))
                    points.append((t, px, py, False))
            flown = fly(sorted(points), seg.start_at, seg.end_at, views, rate)
            for point in flown:
                old = flights.get(point.t)
                # Two flights share the touch between them; the surer one places it.
                if old is None or point.err_ft < old.err_ft:
                    flights[point.t] = replace(point, state=seg.state)
            continue
        wanted = [p[0] for p in inside]
        if seg.state == "dribble":
            wanted = sorted({*wanted, seg.start, seg.end})
        spots = _stand(people[seg.holder], wanted)
        for t, (x, y, err) in zip(wanted, spots, strict=True):
            assert seg.start_at and seg.end_at
            if seg.state == "dribble":
                xyz, off = _bounced(seg, t)
            elif math.isfinite(x):
                part = (t - seg.start) / (seg.end - seg.start) if seg.end > seg.start else 0.0
                loose = seg.start_at.err_ft + (seg.end_at.err_ft - seg.start_at.err_ft) * part
                xyz, off = (float(x), float(y), 3.5), max(loose, float(err))
            else:
                continue
            holds[t] = BallPoint(t, *xyz, off, seg.state, seg.holder, seen_at.get(t, False))
    known = {**flights, **holds}
    if not known:
        return []

    ordered = [known[t] for t in sorted(known)]
    at = np.array([b.t for b in ordered])
    for t in {*candidates, *times} - set(known):
        i = int(np.searchsorted(at, t))
        beside = ordered[max(i - 1, 0) : i + 1]
        x, y = (float(np.interp(t, at, [getattr(b, k) for b in ordered])) for k in ("x", "y"))
        err = min(40.0, max(3.5, min(b.err_ft + 20 * abs(b.t - t) for b in beside)))
        known[t] = BallPoint(t, x, y, None, err, "unknown", None, False)

    # Where Astra and the path disagree, neither is sure.
    for anchor in anchors:
        if not _disputed(path, anchor, views):
            continue
        for t, point in known.items():
            if abs(t - anchor.t) <= DOUBT_S:
                err = max(point.err_ft, UNSURE_FT + 0.5)
                known[t] = replace(point, err_ft=err, seen=False)
    return [known[t] for t in sorted(known)]
