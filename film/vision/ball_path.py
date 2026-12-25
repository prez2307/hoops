"""Which of the ball finds are the ball, and where it is in the picture on every frame.

Astra's marks (anchors) say where the ball is about every 1.5 s. The small model's candidates
fill in the frames between.

Linking candidates and filling gaps are ported from ClutchMetrics model/basketball_pipeline.py
(`link_ball_path`, `fill_ball_gaps`; MIT, see THIRD_PARTY.md). Its shared picture is replaced by
directions from the camera, and its restarts by Astra's marks.
"""

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt

from film.domain.types import Anchor, Box
from film.vision.camera import FULL_WIDTH, View, to_floor, to_pixel

Floats = npt.NDArray[np.float64]
PathPoint = tuple[float, float, float, bool]  # t, px, py, seen

# Linking, in radians seen from the camera
SPEED = 1.2  # per second: 60 ft/s at 50 ft
SLACK = 0.01
FLOOR_CONF = 0.1
FAR_COST = 0.3  # as in ClutchMetrics
LENGTH_COST = 10.0  # per radian, so a detour to a false ball has to pay for itself
STILL = 0.006  # finds this close, seconds apart, are one printed ball
SNAP_PX = 30.0  # an Astra mark is this good, on a picture FULL_WIDTH wide


# --- Directions


def view_at(views: Sequence[View], t: float) -> View | None:
    """The trusted view of the frame at t; views are in time order."""
    i = bisect_left(views, t, key=lambda v: v.t)
    near = min(views[max(i - 1, 0) : i + 1], key=lambda v: abs(v.t - t), default=None)
    return near if near and near.ok and abs(near.t - t) <= 0.02 else None


def way_to(view: View, px: tuple[float, float]) -> Floats | None:
    """The court direction the camera sees a pixel in."""
    # A ray meets the floor or, above the horizon, a level higher than any camera stands.
    for z in (0.0, 100.0):
        x, y = to_floor(view, px, z)
        if math.isfinite(x) and math.isfinite(y):
            way = np.array([x, y, z]) - view.lens.position
            return np.asarray(way / np.linalg.norm(way))
    return None


def angle(a: Any, b: Any) -> Any:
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
    way = way_to(view, px)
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
        wrong = (apart <= 0.1) & (angle(ways, mark.way) > SPEED * apart + SNAP_PX * mark.unit)
        if wrong.any():
            against += angle(ways[:, None], ways[wrong][None]).min(1) < STILL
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
        far = angle(ways[:i], find.way)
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
        if b.t - a.t > 0.1 and angle(a.way, b.way) > 2 * SNAP_PX * mark.unit:
            return False
    before = [f for f in chain if mark.t - 0.15 <= f.t <= mark.t]
    after = [f for f in chain if mark.t <= f.t <= mark.t + 0.15]
    return bool(before and after) and all(
        angle(f.way, mark.way) > SPEED * abs(f.t - mark.t) + 2 * SNAP_PX * mark.unit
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
        view = view_at(views, t)
        for box in boxes if view else []:
            assert view is not None
            centre = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
            find = _find(view, centre, box.conf - FLOOR_CONF)
            if find:
                finds.append(replace(find, t=t))
    marks: list[_Find] = []
    for anchor in sorted(anchors, key=lambda a: a.t):
        view = view_at(views, anchor.t)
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
            if abs(f.t - mark.t) <= 0.04 and angle(f.way, mark.way) <= SNAP_PX * mark.unit
        ]
        best = min(near, key=lambda f: (abs(f.t - mark.t), angle(f.way, mark.way)), default=mark)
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
        elif known[0].t < t < known[-1].t and (view := view_at(views, t)):
            i = bisect_left(known, t, key=lambda f: f.t)
            a, b = known[i - 1], known[i]
            way = a.way + (b.way - a.way) * (t - a.t) / (b.t - a.t)
            x, y, z = view.lens.position + 50 * way
            px = to_pixel(view, (float(x), float(y), float(z)))
            if math.isfinite(px[0]) and math.isfinite(px[1]):
                out.append((t, *px, False))
    return out
