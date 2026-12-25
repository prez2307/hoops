"""The ball's path on the court, with height from physics.

Astra's marks (anchors) say who holds the ball about every 1.5 s, and ball_path.py where it is
in the picture. One camera cannot see depth, so a flight gets a
height only when both its ends touch something whose place is known: hands, floor, board or rim.
Everything else is kept, but marked unsure.
"""

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from film.domain.types import Anchor, BallPoint, BallState, Box, Position
from film.vision.ball_path import SNAP_PX, Floats, PathPoint, angle, choose_path, view_at, way_to
from film.vision.camera import FULL_WIDTH, View, floor_error, to_floor, to_pixel

Point = tuple[float, float, float]

GRAVITY = 32.17
BALL_R = 0.39  # feet
PIXEL = 2.0  # how well the ball's centre is found, px

HOLD_REACH = 3.0  # feet from a player's middle that he can hold or dribble the ball
TOP = 8.5  # higher than this over the holder's spot, it has left his hands
OUT = 3  # finds out of reach in a row that end a hold

# Seconds of play, so slow motion stretches them on the video's clock
TOUCH_S = 0.5  # a hold Astra did not mark must last this long
GAP_S = 0.5  # what happened in a longer gap is only known if one arc explains both sides
LOST_S = 2.0  # after this long unseen, anything may have happened
DRIBBLE_S = 1.5  # bounces further apart are separate dribbles
FLIGHT_S = 3.0  # nothing thrown indoors flies longer
DOUBT_S = 0.5  # around an Astra mark that no path can reach

PASS_SPEED = 30.0  # feet a second an ordinary pass covers
TOP_SPEED = 60.0  # feet a second that no ball gets to or from the hands faster than
RIM_R = 0.75  # feet
NEAR_RIM = 6.0  # a throw coming down this close to a rim is a shot
BREAK_COST = 20.0  # how much better two arcs must fit than one
MAX_MISS = 9.0  # a find this many squared errors off counts no more: it may be a false one
UNSURE_FT = 3.0  # worse than this and the height is not worth giving
GUESS_FT = UNSURE_FT + 0.5  # the least error of anything not known; events trust less than this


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


# --- Flights


class _Sight:
    """The path as rays from the camera, on the clock of the game: `t` runs slower than the
    video when it is played in slow motion, so gravity and every time limit stay the same."""

    def __init__(self, path: Sequence[PathPoint], views: Sequence[View], rate: float) -> None:
        n = len(path)
        self.t = np.array([p[0] for p in path]) * rate
        self.px = [(p[1], p[2]) for p in path]
        self.views = [view_at(views, p[0]) for p in path]
        self.eye, self.way = np.full((n, 3), math.nan), np.full((n, 3), math.nan)
        self.sharp = np.full(n, math.nan)  # radians the ball's direction may be off
        for i, view in enumerate(self.views):
            way = way_to(view, self.px[i]) if view else None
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
    p: Floats
    cov: Floats
    cost: float
    off: float  # mean squared miss, in expected errors

    def at(self, t: float) -> Floats:
        s = t - self.t0
        return np.asarray(self.p[:3] + self.p[3:] * s - np.array([0, 0, GRAVITY / 2 * s * s]))

    def spread(self, t: float) -> Floats:
        """Covariance of the place at t."""
        move = np.hstack([np.eye(3), np.eye(3) * (t - self.t0)])
        return np.asarray(move @ self.cov @ move.T * max(1.0, self.off))

    def err(self, t: float) -> float:
        return math.sqrt(float(np.trace(self.spread(t))))


# With nothing to tie it to, a ball is somewhere over the court at a speed people throw at.
_USUAL = np.array([42.0, 25.0, 6.0, 0.0, 0.0, 0.0])
_USUAL_ERR = np.array([40.0, 25.0, 6.0, 40.0, 40.0, 40.0])


def _arc(sight: _Sight, rows: Any, ties: Sequence[tuple[float, Contact]]) -> _Arc:
    """The free flight that best fits the seen rays and the contacts. Linear, because a point on
    an arc at a known time is linear in the arc's start and speed."""
    rows = np.asarray(rows, int)
    rows = rows[sight.seen[rows]]
    times = np.concatenate([sight.t[rows], [t for t, _ in ties]])
    t0 = float(times.mean()) if len(times) else 0.0
    s = sight.t[rows] - t0
    across = sight.across[rows]
    fall = across[:, :, 2] * (GRAVITY / 2 * s**2)[:, None]
    lines = np.concatenate([across, across * s[:, None, None]], -1).reshape(-1, 6)
    goals = (np.einsum("nij,nj->ni", across, sight.eye[rows]) + fall).ravel()

    tied, tied_goals = [], []
    for t, contact in ties:
        s_c = t - t0
        tied.append(np.hstack([np.eye(3), np.eye(3) * s_c]) / contact.err_ft)
        lifted = np.array(contact.xyz) + [0, 0, GRAVITY / 2 * s_c * s_c]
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
        where = p[:3] + np.outer(s, p[3:]) - np.outer(GRAVITY / 2 * s**2, [0, 0, 1])
        far = np.maximum(np.linalg.norm(where - sight.eye[rows], axis=1), 5.0)
        miss = (lines @ p - goals).reshape(-1, 2) / (sight.sharp[rows] * far)[:, None]
        square = (miss**2).sum(1)
        trust = 1 / np.sqrt(1 + square)  # soft L1, so one false find does not bend the arc
    ends = hold[:-6] @ p - hold_goal[:-6]
    each = np.concatenate([square, (ends.reshape(-1, 3) ** 2).sum(1)])
    capped = np.minimum(each, MAX_MISS)
    return _Arc(t0, p, cov, float(capped.sum()), float(capped.mean()) if len(each) else 0.0)


def fly(
    points: Sequence[PathPoint],
    start_at: Contact | None,
    end_at: Contact | None,
    views: Sequence[View],
    rate: float = 1.0,
    hints: tuple[Contact | None, Contact | None] = (None, None),
) -> list[BallPoint]:
    """One free flight, touching `start_at` at the first point's time and `end_at` at the last's.

    `rate` is the playback speed, 0.5 in half-speed slow motion. With a loose end the depth is a
    guess, so there is no height; `hints` say roughly where that end is, to keep the guess sensible.
    """
    ends = start_at, end_at
    if not points:
        return []
    sight = _Sight(points, views, rate)
    times = float(sight.t[0]), float(sight.t[-1])
    both = zip(times, ends, hints, strict=True)
    ties = [(t, tie) for t, end, hint in both if (tie := end or hint)]
    arc = _arc(sight, range(len(points)), ties)
    lost = not all(_over_court(*arc.at(t)[:2]) for t in sight.t)
    # The fit may write an end off like any false find. Then this was not one flight.
    joined = all(math.dist(arc.at(t), tie.xyz) <= 2 * tie.err_ft for t, tie in ties)
    out = []
    for i, (t, _, _, seen) in enumerate(points):
        x, y, z = (float(v) for v in arc.at(t * rate))
        view = sight.views[i]
        camera = 0.0
        if view:
            # A floor error is mostly along the grazing ray; across it, where a tied ball can
            # still be off, it is smaller by the ray's slope.
            eye = view.lens.position
            camera = view.err_ft * min(1.0, float(eye[2]) / math.dist(eye, (x, y, z)))
        err = math.hypot(arc.err(t * rate), camera)
        if lost and ties:  # too little was seen to fit: go straight from one end to the other
            known = [(*tie.xyz[:2], tie.err_ft) for _, tie in ties]
            x, y, err = (
                float(np.interp(t * rate, [s for s, _ in ties], one))
                for one in zip(*known, strict=True)
            )
        tied = not lost and None not in ends and joined and arc.off <= MAX_MISS / 2
        sure = tied and err <= UNSURE_FT
        # Most of the error is along the camera's line, which hardly moves the height.
        high = math.hypot(math.sqrt(arc.spread(t * rate)[2, 2]), camera) <= UNSURE_FT
        if not sure:
            err = max(err, GUESS_FT)
        out.append(
            BallPoint(
                t,
                x,
                y,
                max(z, BALL_R) if tied and high else None,
                err,
                "unknown",
                None,
                seen and sure,
            )
        )
    return out


def _over_court(x: float, y: float) -> bool:
    return -6 <= x <= 90 and -6 <= y <= 56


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
    view = view_at(views, anchor.t)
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
    # Stretches it may still have been on its way: from, error then, to, error then.
    away: list[tuple[float, float, float, float]] = field(default_factory=list)

    def off(self, t: float) -> float:
        """How far from him the ball may be at t, however near it looks."""
        errs = [np.interp(t, (a, b), (at_a, at_b)) for a, at_a, b, at_b in self.away if a <= t <= b]
        return max([self.err, *map(float, errs)])


class _Finder:
    def __init__(
        self,
        path: Sequence[PathPoint],
        people: Mapping[int, list[Position]],
        rims: Mapping[str, Point],
        views: Sequence[View],
        anchors: Sequence[Anchor],
        rate: float,
    ) -> None:
        self.path, self.rims, self.rate = path, rims, rate
        self.sight = _Sight(path, views, rate)
        self.t, self.seen = self.sight.t, self.sight.seen
        video = np.array([p[0] for p in path])
        self.spot = {i: _stand(rows, video) for i, rows in people.items()}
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
            track = _tracks_of(anchor, people, view_at(views, anchor.t)).get(anchor.holder)
            row = int(np.abs(video - anchor.t).argmin())
            if track is None or abs(video[row] - anchor.t) > 0.05:
                continue
            if not math.isfinite(self.spot[track][row][0]):  # matched, but not placed on court
                continue
            # When the mark itself is not believed, the name needs the path's support.
            if _disputed(path, anchor, views) and not self.reach[track][row]:
                continue
            if self.flying(row, track):
                continue
            if not self.seeds or row > self.seeds[-1][0]:
                self.seeds.append((row, track))
        self.out: list[Segment] = []

    def run(self) -> list[Segment]:
        holds = self.holds()
        edges: list[_Hold | None] = [None, *holds, None]
        self.all_holds = holds
        for a, b in pairwise(edges):
            self.free(a.last if a else 0, b.first if b else len(self.t) - 1, a, b)
        for hold in self.all_holds:
            self.held(hold)
        return sorted(self.out, key=lambda s: (s.start, s.end))

    def add(
        self,
        start: float,
        end: float,
        state: BallState,
        holder: int | None,
        a: Contact | None,
        b: Contact | None,
    ) -> None:
        def video(t: float) -> float:
            row = int(np.abs(self.t - t).argmin())
            return self.path[row][0] if abs(self.t[row] - t) < 1e-9 else t / self.rate

        self.out.append(Segment(video(start), video(end), state, holder, a, b))

    # Holds

    def flying(self, row: int, track: int) -> bool:
        """Is the ball plainly in the air where Astra gives it to a player?"""
        far = self.miss[track][row] > 2 * HOLD_REACH + self.spot[track][row][2]
        return bool(far or self.high[track][row] > TOP + 2)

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
        """Both could have it for a while: change hands halfway, and be unsure throughout."""
        low, high = max(b.first, a.seed), min(a.last, b.seed)
        a.last = min((low + high) // 2, b.seed - 1)
        b.first = a.last + 1
        apart = math.dist(self.spot[a.track][a.seed][:2], self.spot[b.track][b.seed][:2])
        a.away.append((self.t[low], apart, self.t[a.last], apart))
        b.away.append((self.t[b.first], apart, self.t[high], apart))

    def hands(self, hold: _Hold, row: int) -> Contact:
        """The point of the ball's ray nearest to the player."""
        near = max(1.5, hold.off(self.t[row]))
        x, y, err = self.spot[hold.track][row]
        miss, high = self.miss[hold.track][row], self.high[hold.track][row]
        if not math.isfinite(miss + high):
            return Contact("hands", (float(x), float(y), 3.5), near + 3.0)
        eye, way = self.sight.eye[row], self.sight.way[row]
        flat = way[:2] / np.linalg.norm(way[:2])
        nearest = eye[:2] + flat * ((np.array([x, y]) - eye[:2]) @ flat)
        beyond = max(0.0, float(miss) - HOLD_REACH)
        height = min(max(float(high), BALL_R), 10.0)
        return Contact(
            "hands",
            (float(nearest[0]), float(nearest[1]), height),
            math.hypot(near, float(err), beyond),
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
            return Contact("hands", (x, y, 3.5), math.hypot(hold.off(t), err, beyond))

        def keep(start: float, end: float) -> None:
            # The error runs straight between a segment's ends, so cut where it bends.
            bends = [t for a, _, b, _ in hold.away for t in (a, b) if start < t < end]
            for a, b in pairwise([start, *sorted(bends), end]):
                self.add(a, b, "held", hold.track, body(a), body(b))

        start, end = float(self.t[rows[0]]), float(self.t[rows[-1]])
        seen = rows[self.seen[rows]]
        low, _ = find_peaks(-self.high[hold.track][seen], height=-1.8, prominence=1.0)
        bounces = [self.bounce(int(i), hold) for i in seen[low]]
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
                keep(at, down)
            touches = [(down, body(down)), *group, (up, body(up))]
            for (a, a_at), (b, b_at) in pairwise(touches):
                if b > a:
                    self.add(a, b, "dribble", hold.track, a_at, b_at)
            at = up
        if at < end or not groups:
            keep(at, end)

    def on_floor(self, row: int) -> Contact | None:
        view = self.sight.views[row]
        if view is None:
            return None
        x, y = to_floor(view, self.sight.px[row], BALL_R)
        err = math.hypot(floor_error(view, self.sight.px[row], PIXEL), 0.3)
        return Contact("floor", (x, y, BALL_R), err) if math.isfinite(x + y + err) else None

    def bounce(self, row: int, hold: _Hold) -> tuple[float, Contact]:
        t = float(self.t[row])
        contact = self.on_floor(row)
        x, y, err = (float(v) for v in self.spot[hold.track][row])
        if contact is None or math.dist(contact.xyz[:2], (x, y)) > 2 * HOLD_REACH:
            contact = Contact("floor", (x, y, BALL_R), math.hypot(2.0, err))
        return t, replace(contact, err_ft=max(contact.err_ft, hold.off(t)))

    # Between holds

    def free(self, i: int, j: int, a: _Hold | None, b: _Hold | None) -> None:
        if j <= i or (a and b and j - i <= 1):
            return
        hold = self.touch_between(i + 1 if a else i, j - 1 if b else j)
        if hold:
            self.all_holds.append(hold)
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
                if (best is None or worth > best[0]) and _arc(self.sight, run, []).off > 2:
                    first, last = int(run[0]), int(run[-1])
                    best = worth, _Hold(track, first, last, first, GUESS_FT)
        return best[1] if best else None

    def flight(
        self, i: int, j: int, a: _Hold | None, b: _Hold | None, until: float | None = None
    ) -> None:
        """What happened between two holds. `until` is when the ball was next seen, if that is
        after row j."""
        rows = np.arange(i, j + 1)
        rows = rows[self.seen[rows]]
        if len(rows) < 2:
            if b:
                self.near_flight(b, float(self.t[b.first]), None, 1)
            return
        for p, q in pairwise(rows):
            gap = self.t[q] - self.t[p]
            sides = (rows <= p).sum(), (rows >= q).sum()
            if gap > LOST_S or (gap > GAP_S and min(sides) < 3):
                self.flight(i, int(p), a, None, float(self.t[q]))
                self.flight(int(q), j, None, b, until)
                return

        first, last = float(self.t[rows[0]]), float(self.t[rows[-1]])
        start = self.hands(a, i) if a and rows[0] == i else None
        end = self.hands(b, j) if b and rows[-1] == j else None

        def near(t: float, c: Contact | None) -> bool:
            return c is None or all(
                math.dist(c.xyz, h.xyz) <= TOP_SPEED * abs(t - u) + 2 * HOLD_REACH
                for u, h in ((first, start), (last, end))
                if h
            )

        broken = [(t, c if near(t, c) else None) for t, c in self.breaks(rows)]
        nodes = [(first, start), *broken, (last, end)]
        if a:
            self.near_flight(a, first, nodes[1], -1)
        if b:
            self.near_flight(b, last, nodes[-2], 1)
        # Again, now that each hold knows how far off the ball may be.
        if a and start:
            nodes[0] = first, (start := self.hands(a, i))
        if b and end:
            nodes[-1] = last, self.hands(b, j)

        hoop = [t for t, c in nodes if c and c.kind in ("rim", "board")]
        shot = max(hoop, default=-math.inf)
        if not hoop:
            for rim in self.rims.values():
                far = self.sight.from_point(rim)[rows]
                if far.min() <= 2.5:  # only a ball about rim high is in line with a rim
                    shot = max(shot, float(self.t[rows[far.argmin()]]))
            if start:
                free = rows[self.t[rows] <= nodes[1][0]]
                # A ball that was stopped on the way was still thrown where it was going.
                limit = math.inf if broken else (until or last) + 0.2
                shot = max(shot, self.comes_down(free, (first, start), limit))
        rest: BallState = "pass" if a and b and a.track != b.track and not hoop else "loose"
        for (t, touch), (u, next_touch) in pairwise(nodes):
            if u > t:
                self.add(t, u, "shot" if t < shot else rest, None, touch, next_touch)

    def near_flight(
        self, hold: _Hold, t: float, other: tuple[float, Contact | None] | None, way: int
    ) -> None:
        """Allows for a ball that looks to be in his hands but is still coming (way 1), or already
        gone (way -1), along the camera's line of sight. `other` is the far end of the flight."""
        mark = abs(float(self.t[hold.seed]) - t)
        if not mark:
            return  # at Astra's mark he has it
        if other is None or other[1] is None:
            start = end = GUESS_FT
            long = TOUCH_S
        else:
            here = self.hands(hold, hold.first if way > 0 else hold.last)
            left = math.dist(here.xyz, other[1].xyz) - PASS_SPEED * abs(t - other[0])
            start, end = max(HOLD_REACH, left), 0.0  # it came into reach, not yet into his hands
            long = start / PASS_SPEED
        if mark < long:
            long, end = mark, start + (end - start) * mark / long
        away = (t, start, t + long, end) if way > 0 else (t - long, end, t, start)
        hold.away.append(away)

    def comes_down(self, rows: Any, start: tuple[float, Contact], limit: float) -> float:
        """When a throw drops to rim height by a rim, going by how it left the hands."""
        if len(rows) < 3:
            return -math.inf
        arc = _arc(self.sight, rows, [start])
        for x, y, z in self.rims.values():
            rise = arc.p[5]
            height = rise**2 + 2 * GRAVITY * (arc.p[2] - z)
            if height < 0:
                continue
            t = arc.t0 + float(rise + math.sqrt(height)) / GRAVITY
            if not start[0] < t <= limit:
                continue
            away = arc.at(t)[:2] - (x, y)
            # Along the camera's line the arc is known far less well than across it.
            spread = arc.spread(t)[:2, :2] + np.eye(2) * 4
            if np.hypot(*away) <= NEAR_RIM or away @ np.linalg.solve(spread, away) <= 6:
                return t
        return -math.inf

    def split(self, rows: Any) -> int | None:
        """Where two flights explain the rows much better than one, if anywhere."""
        if len(rows) < 5:
            return None
        whole = _arc(self.sight, rows, []).cost
        if whole <= BREAK_COST:
            return None
        costs = [
            _arc(self.sight, rows[:k], []).cost + _arc(self.sight, rows[k:], []).cost
            for k in range(2, len(rows) - 1)
        ]
        best = int(np.argmin(costs))
        return best + 2 if costs[best] + BREAK_COST < whole else None

    def cuts(self, rows: Any) -> list[int]:
        if len(rows) > 1 and self.t[rows[-1]] - self.t[rows[0]] > FLIGHT_S:
            k: int | None = len(rows) // 2  # no one arc covers this, and trying all is slow
        else:
            k = self.split(rows)
        if k is None:
            return []
        return [*self.cuts(rows[:k]), k, *(k + more for more in self.cuts(rows[k:]))]

    def breaks(self, rows: Any) -> list[tuple[float, Contact | None]]:
        """Moments where one free flight cannot explain the path, and what was touched there."""
        at = [0]
        found = [*self.cuts(rows), len(rows)]
        for _, after in pairwise(found):
            # The first cuts were made with later touches still mixed in, so place each again.
            k = self.split(rows[at[-1] : after])
            if k is not None:
                at.append(at[-1] + k)
        at.append(len(rows))
        pieces = [rows[a:b] for a, b in pairwise(at)]
        return [self.touched(a, b) for a, b in pairwise(pieces)]

    def touched(self, before: Any, after: Any) -> tuple[float, Contact | None]:
        """When two flights meet, and the rim, board or floor there if both flights allow it."""
        a, b = int(before[-1]), int(after[0])
        if self.t[b] - self.t[a] > 0.2:
            return float(self.t[a] + self.t[b]) / 2, None
        left, right = _arc(self.sight, before, []), _arc(self.sight, after, [])
        eye = self.sight.eye[a]

        def ray(arc: _Arc, t: float) -> Floats:
            way = arc.at(t) - eye
            return np.asarray(way / np.linalg.norm(way))

        times = np.linspace(self.t[a], self.t[b], 9)
        t = float(min(times, key=lambda s: angle(ray(left, s), ray(right, s))))
        way = ray(left, t) + ray(right, t)
        way /= np.linalg.norm(way)

        def allowed(contact: Contact, at: float) -> bool:
            sides = ((before, left), (after, right))
            return all(
                _arc(self.sight, rows, [(at, contact)]).cost <= free.cost + 10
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
            on_rim = Contact("rim", rim, 2.0)  # the ring, the net, or a hand just in front of it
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
            if _over_court(x, y) and math.isfinite(err):
                floor = Contact("floor", (float(x), float(y), float(z)), err)
                if allowed(floor, t):
                    return t, floor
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
        err = math.hypot(2.0, sharp * along / abs(way[0]))
        return Contact("board", (float(plane), float(y), float(z)), float(err))


def segment(
    path: Sequence[PathPoint],
    people: Mapping[int, list[Position]],
    rims: Mapping[str, Point],
    views: Sequence[View],
    anchors: Sequence[Anchor] = (),
    rate: float = 1.0,
) -> list[Segment]:
    """Holds, dribbles and flights, with what the ball touched at each end.

    The holder at an anchor is Astra's; between anchors he keeps it while the ball stays in his
    reach. Times that no segment covers are unknown.
    """
    if not path:
        return []
    return _Finder(path, people, rims, views, anchors, rate).run()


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


def _reaches(a: BallPoint, b: BallPoint, rim: Point) -> bool:
    """Could the ball have touched this rim on its way from a to b?"""
    if a.z is None or b.z is None:
        return False
    start, way = np.array([a.x, a.y, a.z]), np.array([b.x - a.x, b.y - a.y, b.z - a.z])
    part = np.clip((np.array(rim) - start) @ way / max(way @ way, 1e-9), 0, 1)
    off = float(np.linalg.norm(start + part * way - rim))
    return off <= RIM_R + BALL_R + max(a.err_ft, b.err_ft)


def ball_track(
    candidates: Mapping[float, list[Box]],
    anchors: Sequence[Anchor],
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
    segments = segment(path, people, rims, views, anchors, rate)
    times = [p[0] for p in path]
    seen_at = {p[0]: p[3] for p in path}
    flights: dict[float, BallPoint] = {}
    holds: dict[float, BallPoint] = {}
    touches = [
        (t, c)
        for seg in segments
        for t, c in ((seg.start, seg.start_at), (seg.end, seg.end_at))
        if c is not None
    ]

    def hint(t: float) -> Contact | None:
        """Between the touches before and after, for the loose end of a flight."""
        i = bisect_left(touches, t, key=lambda touch: touch[0])
        beside = touches[max(i - 1, 0) : i + 1]
        if not beside:
            return None
        at = [touch[0] for touch in beside]
        x, y = (float(np.interp(t, at, [c.xyz[k] for _, c in beside])) for k in (0, 1))
        err = PASS_SPEED * rate * min(abs(t - s) for s in at)
        return Contact("hands", (x, y, 6.0), min(max(err, GUESS_FT), 15.0))

    guessed = False  # since a touch of rim or board that only the path speaks for
    for seg in segments:
        guessed = seg.holder is None and (
            guessed or (seg.start_at is not None and seg.start_at.kind in ("rim", "board"))
        )
        inside = path[bisect_left(times, seg.start) : bisect_left(times, seg.end)]
        inside += [p for p in path[bisect_left(times, seg.end) :][:1] if p[0] == seg.end]
        if seg.holder is None:
            points = list(inside)
            for t in (seg.start, seg.end):  # a touch usually falls between two frames
                if t not in seen_at:
                    px, py = (float(np.interp(t, times, [p[k] for p in path])) for k in (1, 2))
                    points.append((t, px, py, False))
            hints = hint(seg.start), hint(seg.end)
            flown = fly(sorted(points), seg.start_at, seg.end_at, views, rate, hints)
            for last, point in pairwise([flown[0], *flown]):
                # From a rim on, only the path speaks for what the ball did, touch found or not.
                guessed = guessed or any(_reaches(last, point, rim) for rim in rims.values())
                # The touch itself is as much a guess: the ball may have been above or below.
                touched = seg.end_at and seg.end_at.kind in ("rim", "board")
                if guessed or (touched and point.t == flown[-1].t):
                    point = replace(point, z=None, err_ft=max(point.err_ft, GUESS_FT), seen=False)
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
            if abs(t - anchor.t) * rate <= DOUBT_S:
                err = max(point.err_ft, GUESS_FT)
                known[t] = replace(point, err_ft=err, seen=False)
    return [known[t] for t in sorted(known)]
