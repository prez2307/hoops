"""One court path per person between Astra's looks: short tracks, jumps, gaps and smoothing.

Who a track is comes from Astra, in identity.py. Everything here is geometry and motion.

The two-stage matching in `follow_people` is ported from ClutchMetrics
(https://github.com/raghav1210gupta/ClutchMetrics, model/basketball_pipeline.py, PlayerTracker,
MIT, see THIRD_PARTY.md), with court distance in place of its shirt colours and the solved camera
in place of its estimate of camera motion.
"""

import math
from bisect import bisect_left
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

from film.domain.types import Box, Position
from film.vision.camera import View, floor_error, to_floor, to_pixel
from film.vision.detect import Ankles

Floats = npt.NDArray[np.float64]
Point = tuple[float, float]

TOP_SPEED = 28.0  # ft/s, a sprint

SURE_BOX = 0.5  # a weaker box continues a track but never starts one
SAME_BOX = 0.9  # a player and a referee box sharing this much are one person
GROW = 0.3  # boxes are enlarged by this share, so fast players still overlap themselves
FAR_FT = 6.0  # this far apart on the court costs the full half
MAX_COST = 0.75
LOST_S = 1.0

ANKLE_CONF = 0.5  # only ankles above this were shown to be accurate
ANKLE_FT = 0.3  # an ankle is this far above the floor
FOOT_PX = 4 / 1920  # how far off a foot is read, as a share of the picture's width
NO_ANKLE_FT = 1.0

JUMP_S = 1.1  # the longest from the last step to the landing, a little over a real jump
LIFT_FT = 0.5  # how high a jump goes at least
OFF_FT = 0.2  # higher than this is off the floor
GRAVITY = 32.17
JUMP_FT = 2.0  # error a straightened point adds; without it, false jumps were up to 1.9 past theirs

GUESS_FT_S = 6.0  # how fast a position gets worse while nobody sees the player
GUESS_MAX_FT = 50.0  # the width of the court: he may be anywhere
FILL_S = 5.0  # a longer gap stays a gap; he may be on the bench
CLOSE_S = 0.05  # a view this near in time shows the same picture

AGILITY = 100.0  # ft^2/s^3, how suddenly players change speed
LEAST_FT = 0.3  # no reading is trusted closer than this


@dataclass
class _Find:
    """One person in one frame."""

    t: float
    box: Floats
    conf: float
    foot: Point
    ankles: bool
    spot: Point | None  # on the court; None when the camera is lost
    err: float


@dataclass
class _Path:
    finds: list[_Find]
    pace: Floats  # px/s, with the camera's own motion taken out
    speed: Floats  # ft/s


def floor_spot(
    view: View | None, px: Point, share: float, z: float = 0.0
) -> tuple[Point, float] | None:
    """The court point under a pixel read to within `share` of the picture's width, and its
    error in feet. None when it cannot be known."""
    if view is None or not view.ok:
        return None
    err = floor_error(view, px, share * view.lens.size[0])
    x, y = to_floor(view, px, z)
    return ((x, y), err) if math.isfinite(err) and math.isfinite(x + y) else None


class Views:
    """The view nearest to a time."""

    def __init__(self, views: Sequence[View]) -> None:
        self.views = views
        self.times = [view.t for view in views]

    def at(self, t: float) -> View | None:
        after = bisect_left(self.times, t)
        near = self.views[max(after - 1, 0) : after + 1]
        best = min(near, key=lambda view: abs(view.t - t), default=None)
        return best if best and best.ok and abs(best.t - t) <= CLOSE_S else None


# --- Finding people in each frame


def _overlap(a: Floats, b: Floats) -> Floats:
    """Shared area over joint area, for every box of a against every box of b."""
    a, b = a[:, None], b[None]
    size = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    shared = np.maximum(size, 0).prod(-1)
    joint = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - shared
    return np.asarray(shared / np.maximum(joint, 1e-9), float)


def _grown(boxes: Floats) -> Floats:
    more = (boxes[:, 2:] - boxes[:, :2]) * GROW / 2
    return np.concatenate([boxes[:, :2] - more, boxes[:, 2:] + more], 1)


def _feet(boxes: Floats, ankles: Sequence[Ankles]) -> dict[int, Point]:
    """The lower ankle of each box that has a pair of ankles where its feet should be."""
    lower = [max(left, right, key=lambda p: p[1]) for left, right, c in ankles if c >= ANKLE_CONF]
    if not lower or not len(boxes):
        return {}
    feet = np.array(lower)[None]
    wide, tall = (boxes[:, None, 2:] - boxes[:, None, :2]).transpose(2, 0, 1)
    aside = np.abs(feet[..., 0] - (boxes[:, None, 0] + boxes[:, None, 2]) / 2)
    above = boxes[:, None, 3] - feet[..., 1]
    fits = (aside <= 0.65 * wide) & (above <= 0.4 * tall) & (above >= -0.1 * tall)
    cost = np.where(fits, np.hypot(aside, above) / np.maximum(tall, 1), 10.0)
    pairs = zip(*linear_sum_assignment(cost), strict=True)
    return {int(i): lower[j] for i, j in pairs if fits[i, j]}


def _finds(t: float, boxes: list[Box], ankles: Sequence[Ankles], view: View | None) -> list[_Find]:
    # Astra says who is a referee, so both kinds are followed.
    people = sorted((b for b in boxes if b.kind in ("player", "referee")), key=lambda b: -b.conf)
    corners = np.array([(b.x1, b.y1, b.x2, b.y2) for b in people], float).reshape(-1, 4)
    same = _overlap(corners, corners) > SAME_BOX
    kept = [
        i
        for i, box in enumerate(people)
        if not any(same[i, j] and people[j].kind != box.kind for j in range(i))
    ]
    corners = corners[kept]
    feet = _feet(corners, ankles)
    out = []
    for i, box in enumerate(corners):
        foot = feet.get(i, (float(box[0] + box[2]) / 2, float(box[3])))
        spot = floor_spot(view, foot, FOOT_PX, ANKLE_FT if i in feet else 0.0)
        err = spot[1] + (0.0 if i in feet else NO_ANKLE_FT) if spot else math.inf
        out.append(
            _Find(t, box, people[kept[i]].conf, foot, i in feet, spot[0] if spot else None, err)
        )
    return out


# --- Linking them


def _bottom(box: Floats) -> Point:
    return float(box[0] + box[2]) / 2, float(box[3])


def _camera_shift(find: _Find, old: View | None, new: View | None) -> Floats:
    """How far the camera's motion carried the floor under a box across the picture."""
    if old is None or new is None:
        return np.zeros(2)
    foot = _bottom(find.box)
    moved = np.array(to_pixel(new, (*to_floor(old, foot), 0.0))) - foot
    return moved if np.isfinite(moved).all() else np.zeros(2)


def _match(
    paths: list[_Path], finds: list[_Find], shifts: dict[int, Floats]
) -> list[tuple[_Path, _Find]]:
    """Half of the cost is box overlap and half is court distance."""
    if not paths or not finds:
        return []
    now = finds[0].t
    last = [path.finds[-1] for path in paths]
    steps = np.array([now - find.t for find in last])
    moved = [shifts[id(p)] + p.pace * s for p, s in zip(paths, steps, strict=True)]
    expected = np.stack([f.box + np.tile(m, 2) for f, m in zip(last, moved, strict=True)])
    apart = 1 - _overlap(_grown(expected), _grown(np.stack([find.box for find in finds])))
    nowhere = (math.nan, math.nan)
    spots = np.array([f.spot or nowhere for f in last]) + steps[:, None] * [p.speed for p in paths]
    far = np.linalg.norm(spots[:, None] - np.array([f.spot or nowhere for f in finds]), axis=-1)
    # Without a camera only the boxes can tell.
    far = np.where(np.isnan(far), apart, np.minimum(far / FAR_FT, 1))
    cost = (apart + far) / 2
    pairs = zip(*linear_sum_assignment(cost), strict=True)
    return [(paths[i], finds[j]) for i, j in pairs if cost[i, j] <= MAX_COST]


def _extend(path: _Path, find: _Find, shift: Floats) -> None:
    last = path.finds[-1]
    step = find.t - last.t
    moved = np.array(_bottom(find.box)) - _bottom(last.box) - shift
    path.pace = 0.7 * path.pace + 0.3 * moved / step
    if last.spot and find.spot:
        speed = 0.7 * path.speed + 0.3 * (np.array(find.spot) - last.spot) / step
        path.speed = speed * min(1.0, TOP_SPEED / max(float(np.linalg.norm(speed)), 1e-9))
    path.finds.append(find)


def follow_people(
    boxes: Mapping[float, list[Box]],
    ankles: Mapping[float, list[Ankles]],
    views: Sequence[View],
) -> dict[int, list[Position]]:
    """Short anonymous tracks of everybody in the picture, not yet smoothed.

    `boxes` has an entry for every frame the people model ran on and `ankles` for every frame
    the pose model ran on. A track ends when it is unsure; `identity.pull` joins the pieces.
    """
    look = Views(views)
    live: list[_Path] = []
    done: list[_Path] = []
    for t in sorted(boxes):
        view = look.at(t)
        finds = _finds(t, boxes[t], ankles.get(t, []), view)
        done += [path for path in live if t - path.finds[-1].t > LOST_S]
        live = [path for path in live if t - path.finds[-1].t <= LOST_S]
        shifts = {id(p): _camera_shift(p.finds[-1], look.at(p.finds[-1].t), view) for p in live}
        strong = _match(live, [f for f in finds if f.conf >= SURE_BOX], shifts)
        taken = {id(path) for path, _ in strong}
        rest = [path for path in live if id(path) not in taken]
        pairs = strong + _match(rest, [f for f in finds if f.conf < SURE_BOX], shifts)
        for path, find in pairs:
            _extend(path, find, shifts[id(path)])
        used = {id(find) for _, find in pairs}
        for find in finds:
            if id(find) not in used and find.conf >= SURE_BOX:
                live.append(_Path([find], np.zeros(2), np.zeros(2)))
    out: dict[int, list[Position]] = {}
    for path in sorted(done + live, key=lambda path: path.finds[0].t):
        track = len(out) + 1
        points = _positions(track, path.finds, look)
        if points:
            out[track] = points
    return out


# --- From finds to court positions


def _jumps(finds: list[_Find], look: Views) -> list[tuple[int, int]]:
    """Pairs of finds, the last on the floor and the first back on it, with a jump between.

    Feet in the air look as if they stood further from the camera. Seen from a camera H high,
    a foot h up on the way from C to a floor point P appears at F, with |F - C| / |P - C| equal
    to H / (H - h). P runs straight from take-off to landing.
    """
    if len(finds) < 3:
        return []
    times = np.array([find.t for find in finds])
    spots = np.array([find.spot for find in finds], float)
    eyes = np.array([view.lens.position if (view := look.at(t)) else [math.nan] * 3 for t in times])
    reach = np.linalg.norm(spots - eyes[:, :2], axis=1)

    def lifts(a: int, b: int) -> Floats:
        inside = slice(a + 1, b)
        along = ((times[inside] - times[a]) / (times[b] - times[a]))[:, None]
        floor = spots[a] + along * (spots[b] - spots[a])
        near = np.linalg.norm(floor - eyes[inside, :2], axis=1)
        return np.asarray(eyes[inside, 2] * (1 - near / reach[inside]), float)

    found = []
    a = 0
    while a < len(finds) - 2:
        landed = None
        last = int(np.searchsorted(times, times[a] + JUMP_S, "right")) - 1
        for b in range(last, a + 1, -1):
            up = lifts(a, b)
            # Hanging that long takes this height, so running away and back is not a jump.
            needed = max(LIFT_FT, 0.4 * GRAVITY * (times[b] - times[a]) ** 2 / 8)
            if up.min() > OFF_FT and up.max() >= needed:
                landed = b
                break
        if landed:
            found.append((a, landed))
        a = landed or a + 1
    return found


def _positions(track: int, finds: list[_Find], look: Views) -> list[Position]:
    """Court positions, straight through jumps, and guessed where the camera is lost."""
    known = [find for find in finds if find.spot]
    points = [Position(f.t, track, *f.spot, f.err, True, True, f.foot) for f in known if f.spot]
    for a, b in _jumps(known, look):
        # The lowest part of a box also rises when somebody hides the feet, so only ankles
        # say that he jumped. Either way his place runs straight.
        up = any(find.ankles for find in known[a + 1 : b])
        for i in range(a + 1, b):
            x, y = _along(points[a], points[b], points[i].t)
            err = math.hypot(max(points[a].err_ft, points[b].err_ft), JUMP_FT)
            points[i] = replace(points[i], x=x, y=y, err_ft=err, on_floor=not up)
    if not points or len(points) == len(finds):
        return points
    times = [point.t for point in points]
    everything = list(points)
    for find in finds:
        if not find.spot:
            after = bisect_left(times, find.t)
            before = points[max(after - 1, 0)]
            guess = _guess(before, points[min(after, len(points) - 1)], find.t)
            everything.append(replace(guess, img=find.foot))
    return sorted(everything, key=lambda point: point.t)


def _along(a: Position, b: Position, t: float) -> Point:
    share = min(max((t - a.t) / (b.t - a.t), 0.0), 1.0) if b.t > a.t else 0.0
    return a.x + share * (b.x - a.x), a.y + share * (b.y - a.y)


def _guess(a: Position, b: Position, t: float) -> Position:
    """Straight between two known positions, or still beside one, and worse the longer unseen."""
    unseen = min(abs(t - a.t), abs(t - b.t))
    err = min(max(a.err_ft, b.err_ft) + GUESS_FT_S * unseen, GUESS_MAX_FT)
    return Position(t, a.track, *_along(a, b, t), err, True, False, None)


def fill(points: list[Position], times: Iterable[float], views: Views) -> list[Position]:
    """Adds guesses at the given times that fall in gaps of up to FILL_S."""
    clock = sorted(times)
    out = points[:1]
    for a, b in pairwise(points):
        if b.t - a.t <= FILL_S:
            for t in clock[bisect_left(clock, a.t) : bisect_left(clock, b.t)]:
                if t > a.t:
                    guess = _guess(a, b, t)
                    out.append(replace(guess, img=_in_picture(views.at(t), guess)))
        out.append(b)
    return out


def _in_picture(view: View | None, at: Position) -> Point | None:
    if view is None:
        return None
    x, y = to_pixel(view, (at.x, at.y, 0.0))
    width, height = view.lens.size
    return (x, y) if 0 <= x < width and 0 <= y < height else None


# --- Smoothing


def smooth(points: list[Position]) -> list[Position]:
    """Forward and backward Kalman pass at steady speed, then no faster than TOP_SPEED.

    A reading counts for as much as its error allows. Errors never shrink here: the camera's
    share of them is the same from frame to frame, so averaging does not remove it.
    """
    if len(points) < 2:
        return list(points)
    seen = np.array([(p.x, p.y) for p in points])
    noise = np.array([max(p.err_ft, LEAST_FT) for p in points]) ** 2
    steps = np.diff([p.t for p in points])
    path = _limited(_kalman(seen, noise, steps), steps)
    moved = np.linalg.norm(path - seen, axis=1)
    return [
        replace(p, x=float(x), y=float(y), err_ft=max(p.err_ft, float(far)))
        for p, (x, y), far in zip(points, path, moved, strict=True)
    ]


def _kalman(seen: Floats, noise: Floats, steps: Floats) -> Floats:
    count = len(seen)
    state, spread = np.zeros((count, 2, 2)), np.zeros((count, 2, 2))
    ahead, ahead_spread = state.copy(), spread.copy()
    go = np.tile(np.eye(2), (count, 1, 1))
    go[1:, 0, 1] = steps
    state[0, 0], spread[0] = seen[0], np.diag([noise[0], TOP_SPEED**2])
    for i in range(1, count):
        s = steps[i - 1]
        drift = AGILITY * np.array([[s**3 / 3, s**2 / 2], [s**2 / 2, s]])
        ahead[i] = go[i] @ state[i - 1]
        ahead_spread[i] = go[i] @ spread[i - 1] @ go[i].T + drift
        gain = ahead_spread[i][:, 0] / (ahead_spread[i][0, 0] + noise[i])
        state[i] = ahead[i] + np.outer(gain, seen[i] - ahead[i][0])
        spread[i] = ahead_spread[i] - np.outer(gain, ahead_spread[i][0])
    for i in range(count - 2, -1, -1):
        back = spread[i] @ go[i + 1].T @ np.linalg.inv(ahead_spread[i + 1])
        state[i] += back @ (state[i + 1] - ahead[i + 1])
    return np.asarray(state[:, 0], float)


def _limited(path: Floats, steps: Floats) -> Floats:
    """Follows the path at TOP_SPEED at most, from each end. The mean of the two keeps the
    limit too, and a path that never breaks it is unchanged."""

    def chase(goal: Any, waits: Any) -> Floats:
        out = np.array(goal)
        for i in range(1, len(out)):
            move = goal[i] - out[i - 1]
            far = math.hypot(*move)
            most = TOP_SPEED * waits[i - 1]
            out[i] = goal[i] if far <= most else out[i - 1] + move * most / far
        return out

    return (chase(path, steps) + chase(path[::-1], steps[::-1])[::-1]) / 2
