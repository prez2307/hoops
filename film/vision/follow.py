"""Finding the court in a game's video and following it from frame to frame.

A few frames are read for court marks and solved by `camera.solve_marks`. Every other frame is
matched to those by its background, and the painted floor is compared with the drawn court.
"""

import math
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from film.domain.court import LANDMARKS, Court, landmarks, rim
from film.domain.types import Box
from film.vision.camera import (
    FULL_WIDTH,
    MAX_MISS,
    OK_FT,
    READ_ERROR,
    Floats,
    Lens,
    Marks,
    View,
    best_turn,
    clean_marks,
    floor_points,
    pixel_rays,
    project,
    px_scale,
    refine,
    solve_marks,
    to_pixel,
    turned,
    typical,
    unit,
    visible_floor,
)
from film.vision.video import Image, frames

Read = Callable[[Image], dict[str, tuple[float, float, bool]]]
People = Callable[[float], list[Box]]

READS, ROUNDS = 8, 3
SHARP_S = 0.5  # the sharpest frame within this long of an asked time is read

MATCH_WIDTH = 960  # pictures are shrunk to this before matching
FEATURES = 1500
MIN_AGREE = 40
AGREE_PX = 4.0
CHECK_S = 0.5  # how often painted lines are compared
CHECK_FT = 3.0  # how far around a line its paint is looked for
MATCH_S = 0.06  # matching every other frame of 30 a second is enough; the rest are smoothed in
GAP_S = 1.0
UNCHECKED_FT = 4.0  # least error claimed when no paint could be compared within 2 s
LOST_S = 5.0
LINE_LEVEL = 4.0  # grey levels a painted line stands out from the floor beside it
MIN_PAINT = 2.0  # with less than this on the marked frames, a floor's lines cannot be checked
SAME_PAINT = 0.7  # share of the marked frames' line strength that a right view still has
ARC_FT = 0.5  # paint this near to where the three-point line is drawn is taken to be it
ARC_SHARE = 0.6  # share of the three-point line that must be there, over the marked frames
MISREAD_FT = 0.9  # a mark this far from where the painted three-point line puts it was misread


# --- Painted lines


# (axis, at, start, end): axis 0 is a line across the court at x = at, axis 1 along it at y = at.
def _court_lines(court: Court) -> list[tuple[int, float, float, float]]:
    lane = (court.width - court.lane) / 2, (court.width + court.lane) / 2
    out = [(1, 0.0, 0.0, court.length), (1, court.width, 0.0, court.length)]
    out.append((0, court.length / 2, 0.0, court.width))
    for base, ft in ((0.0, court.ft_line), (court.length, court.length - court.ft_line)):
        out += [(0, base, 0.0, court.width), (0, ft, *lane)]
        out += [(1, y, min(base, ft), max(base, ft)) for y in lane]
    return out


_LINE_STEP = 0.05  # feet between the places a line is tried


@dataclass
class _Line:
    """One court line in one picture, tried at many places near where the view puts it."""

    axis: int
    at: float
    start: float  # the stretch of the line in the picture
    end: float
    offs: npt.NDArray[np.floating]  # feet, the places tried
    score: Floats  # grey levels it stands out by, for each place of its start and of its end
    clear: bool

    def best(self, along: float) -> float:
        """Feet from the view's line to the painted one, at a place along it."""
        a, b = np.unravel_index(self.score.argmax(), self.score.shape)
        share = (along - self.start) / (self.end - self.start)
        return float(self.offs[a] + share * (self.offs[b] - self.offs[a]))


def _lines_in(view: View, gray: Image, reach: float) -> list[_Line]:
    """The straight court lines in the picture that are thick enough to see."""
    lens = view.lens
    size = np.array([gray.shape[1], gray.shape[0]])
    shrink = size[0] / lens.size[0]
    tries = round(reach / _LINE_STEP)
    out = []
    for axis, at, start, end in _court_lines(lens.court):

        def pixels(offs: Any, along: Any, axis: int = axis, at: float = at) -> Any:
            spots = np.zeros((len(along), len(offs), 3))
            spots[..., axis], spots[..., 1 - axis] = at + offs, along[:, None]
            px = project(lens.position, lens.k1, lens.size, view.f, view.rot, spots) * shrink
            return np.nan_to_num(px, nan=-1e6)

        along = np.linspace(start, end, round((end - start) * 3))
        middle = pixels(np.array([0.0, 0.5]), along)
        inside = np.all((middle[:, 0] >= 2) & (middle[:, 0] < size - 2), axis=1)
        along, middle = along[inside], middle[inside]
        if len(along) < 12 or np.linalg.norm(middle[-1, 0] - middle[0, 0]) < 0.04 * size[0]:
            continue
        # A line stands out from the floor on both sides of it: 3 in away, or 1.5 pixels when
        # it is so far that 3 in is less.
        foot = 2 * np.median(np.linalg.norm(middle[:, 1] - middle[:, 0], axis=1))
        side = max(0.25, 1.5 / foot)
        if side > 1.0:
            continue
        beside = math.ceil(side / _LINE_STEP)
        offs = np.arange(-tries - beside, tries + beside + 1) * _LINE_STEP
        px = pixels(offs, along).astype(np.float32)
        light = cv2.remap(gray, px[..., 0], px[..., 1], cv2.INTER_LINEAR).astype(np.float64)
        here = light[:, beside:-beside]
        left, right = here - light[:, : -2 * beside], here - light[:, 2 * beside :]
        # Its two ends may be off by different amounts, and people may stand on part of it.
        share = (along - along[0]) / (along[-1] - along[0])
        ends = np.arange(0, 2 * tries + 1, 2)  # 0.1 ft apart
        a, b = np.meshgrid(ends, ends, indexing="ij")
        which = np.rint(a[..., None] * (1 - share) + b[..., None] * share).astype(int)
        scores = [
            np.clip(rise, 0, 25)[np.arange(len(along)), which].mean(-1)
            for rise in (np.minimum(left, right), np.minimum(-left, -right))  # light, dark paint
        ]
        score = max(scores, key=lambda one: float(one.max()))
        usual = float(np.median(score))
        clear = bool(score.max() > max(LINE_LEVEL, 2 * usual))
        places = (ends - tries) * _LINE_STEP
        out.append(_Line(axis, at, along[0], along[-1], places, score, clear))
    return out


def _to_crossings(marks: Marks, view: View, gray: Image) -> Marks:
    """Each floor mark moved to where two painted lines cross, if that is close to the reading.

    The whole length of both lines is used, so a player on the corner itself does not matter.
    """
    lines = [line for line in _lines_in(view, gray, 1.5) if line.clear]
    out, where = dict(marks), landmarks(view.lens.court)
    for name, spot in marks.items():
        x, y, z = where[name]
        across = [n for n in lines if n.axis == 0 and n.at == x and n.start - 5 <= y <= n.end + 5]
        down = [n for n in lines if n.axis == 1 and n.at == y and n.start - 5 <= x <= n.end + 5]
        if z == 0 and across and down:
            px = to_pixel(view, (x + across[0].best(y), y + down[0].best(x), 0.0))
            if math.dist(px, spot) <= 2 * MAX_MISS * px_scale(view.lens.size):
                out[name] = px
    return out


# Feet the lines of one axis are moved by, and how much more for each foot along them.
_SHIFTS, _LEANS = (
    one.ravel()
    for one in np.meshgrid(np.arange(-25, 26) / 10, np.linspace(-0.08, 0.08, 17), indexing="ij")
)


def _line_check(view: View, gray: Image) -> tuple[float, float] | None:
    """Feet the painted court is from the drawn one, and how strongly the paint says so.

    All lines of one axis move together, as one wrong line is easy to find in a crowd and a
    whole wrong court is not. None when no line should be visible.
    """
    lines = _lines_in(view, gray, CHECK_FT)
    px = visible_floor(view.lens, view.f, view.rot)
    if not lines or not len(px):
        return None
    floor = floor_points(view.lens, view.f, view.rot, px)
    square = strength = 0.0
    for axis in (0, 1):
        along = floor[:, 1 - axis]
        total = np.zeros(len(_SHIFTS))
        for line in (line for line in lines if line.axis == axis):
            stands_out = np.clip(line.score - 1.5 * np.median(line.score), 0, 10)
            start, end = (
                np.rint((_SHIFTS + _LEANS * (place - along.mean()) + CHECK_FT) * 10).astype(int)
                for place in (line.start, line.end)
            )
            inside = (np.minimum(start, end) >= 0) & (np.maximum(start, end) < len(line.offs))
            near = cv2.dilate(stands_out, np.ones((3, 3)))
            total[inside] += near[start[inside], end[inside]]
        off = _SHIFTS[:, None] + _LEANS[:, None] * (along - along.mean())
        off = (off**2).mean(1)
        # Of moves that fit about as well, the least: along a lone line nothing can be told.
        square += float(off[total >= 0.95 * total.max()].min())
        strength += float(total.max())
    return math.sqrt(square), strength / len(lines)


def _three_point_lines(court: Court) -> tuple[Floats, Floats]:
    """Points twice a foot along both three-point lines, and the way across the line at each."""
    angle = np.linspace(-math.pi / 2, math.pi / 2, round(2 * math.pi * court.three))
    across = np.stack([np.cos(angle), np.sin(angle)], 1)
    rim_in = rim("left")[0]
    spots = [[rim_in, court.width / 2] + court.three * across]
    ways = [across]
    for side in (-1.0, 1.0):  # beside the basket it runs straight to the baseline
        depth = np.arange(0, rim_in, 0.5)
        spots.append(
            np.stack([depth, np.full(len(depth), court.width / 2 + side * court.three)], 1)
        )
        ways.append(np.tile([0.0, side], (len(depth), 1)))
    spot, way = np.concatenate(spots), np.concatenate(ways)
    return (
        np.concatenate([spot, [court.length, 0] + spot * [-1, 1]]),
        np.concatenate([way, way * [-1, 1]]),
    )


def _arc_paint(view: View, gray: Image, people: list[Box]) -> tuple[float, Floats, Floats] | None:
    """The share of the three-point line that is painted where it should be, and its paint.

    The paint is the pixels it was seen at and the court points it stands for, up to a foot
    out. No mark but the line's top is ever read, so it tells a right court from one that merely
    fits its own marks. None when too little of it is in the picture and not behind people.
    """
    lens = view.lens
    size = np.array([gray.shape[1], gray.shape[0]])
    shrink = size[0] / lens.size[0]
    spots, ways = _three_point_lines(lens.court)

    def pixels(offs: Any) -> Any:
        flat = spots[:, None] + offs[..., None] * ways[:, None]
        xyz = np.concatenate([flat, np.zeros_like(flat[..., :1])], -1)
        px = project(lens.position, lens.k1, lens.size, view.f, view.rot, xyz) * shrink
        return np.nan_to_num(px, nan=-1e6)

    middle = pixels(np.tile([0.0, 0.5], (len(spots), 1)))
    foot = 2 * np.linalg.norm(middle[:, 1] - middle[:, 0], axis=1)
    beside = np.maximum(0.25, 1.5 / np.maximum(foot, 1e-6))[:, None]
    here = middle[:, 0]
    seen = np.all((here >= 2) & (here < size - 2), axis=1) & (beside[:, 0] <= 1)
    for box in people:
        low, high = np.array([box.x1, box.y1]) * shrink, np.array([box.x2, box.y2]) * shrink
        seen &= ~np.all((here >= low) & (here <= high), axis=1)
    if seen.sum() < 20:
        return None

    def light(offs: Any) -> Any:
        px = pixels(offs)[seen].astype(np.float32)
        return cv2.remap(gray, px[..., 0], px[..., 1], cv2.INTER_LINEAR).astype(np.float64)

    offs = np.tile(np.arange(-30, 31) / 10, (len(spots), 1))
    line = light(offs)
    left, right = line - light(offs - beside), line - light(offs + beside)
    best: tuple[float, Floats, Floats] = (0.0, np.zeros((0, 2)), np.zeros((0, 3)))
    near = np.abs(offs[0]) <= 1.0
    for rise in (np.minimum(left, right), np.minimum(-left, -right)):  # light, dark paint
        clear = rise > max(LINE_LEVEL, 2 * float(np.median(np.clip(rise, 0, None))))
        share = float((clear & (np.abs(offs[0]) <= ARC_FT)).any(1).mean())
        if share > best[0]:
            strongest = offs[0][near][rise[:, near].argmax(1)]
            every = np.zeros((len(spots), 1))
            every[seen, 0] = strongest
            px = pixels(every)[:, 0] / shrink
            there = clear[:, near].any(1)
            flat = np.concatenate([spots, np.zeros((len(spots), 1))], 1)
            best = (share, px[seen][there], flat[seen][there])
    return best


# --- Matching pictures by their background


@dataclass
class _Features:
    px: Floats
    looks: npt.NDArray[np.float32]


def _small(image: Image) -> Image:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if width > MATCH_WIDTH:
        size = (MATCH_WIDTH, round(height * MATCH_WIDTH / width))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return np.asarray(gray, np.uint8)


def _features(small: Image, width: int, people: list[Box]) -> _Features:
    """SIFT points outside the people, in pixels of the picture `width` wide."""
    shrink = small.shape[1] / width
    mask = np.full(small.shape, 255, np.uint8)
    for box in people:
        x1, y1, x2, y2 = (round(side * shrink) for side in (box.x1, box.y1, box.x2, box.y2))
        mask[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = 0
    points, looks = cv2.SIFT.create(FEATURES).detectAndCompute(small, mask)
    if looks is None:
        return _Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    return _Features(np.array([p.pt for p in points]) / shrink, np.asarray(looks, np.float32))


def _pairs(a: _Features, b: _Features) -> tuple[Floats, Floats]:
    """Pixels of points that look alike in both, clearly more than any other two."""
    if len(a.px) < 2 or len(b.px) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    near = cv2.BFMatcher().knnMatch(a.looks, b.looks, k=2)
    good = [one for one, two in near if one.distance < 0.75 * two.distance]
    return a.px[[m.queryIdx for m in good]], b.px[[m.trainIdx for m in good]]


def _warp(a: Floats, b: Floats, size: tuple[int, int]) -> tuple[Floats, npt.NDArray[np.bool_]]:
    """The homography from a to b and the pairs that agree with it."""
    nothing = np.eye(3), np.zeros(len(a), bool)
    if len(a) < MIN_AGREE:
        return nothing
    warp, agree = cv2.findHomography(a, b, cv2.RANSAC, AGREE_PX * px_scale(size), maxIters=1000)
    if warp is None:
        return nothing
    return np.asarray(warp, float), np.asarray(agree).ravel() > 0


# --- Finding marks

_COURT = Court()


@dataclass
class _Shot:
    size: tuple[int, int]
    gray: Image
    features: _Features
    marks: Marks


def _sharpest(video: Path, t: float) -> tuple[float, Image] | None:
    def edges(shot: tuple[float, Image]) -> float:
        return float(cv2.Laplacian(_small(shot[1]), cv2.CV_64F).var())

    return max(frames(video, t, t + SHARP_S), key=edges, default=None)


def _ask(image: Image, read: Read) -> Marks:
    """The reader's sure points. It gets at most 1920 wide, all it can use."""
    height, width = image.shape[:2]
    shrink = min(1.0, FULL_WIDTH / width)
    if shrink < 1:
        size = (FULL_WIDTH, round(height * shrink))
        image = np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), np.uint8)
    found = {n: (x / shrink, y / shrink) for n, (x, y, sure) in read(image).items() if sure}
    return clean_marks(found, (width, height))


_OTHER_END = {
    name: b + name.removeprefix(a)
    for a, b in (("left", "right"), ("right", "left"))
    for name in LANDMARKS
    if name.startswith(a)
}


def _carry(marks: Marks, warp: Floats, size: tuple[int, int]) -> Marks:
    if not marks:
        return {}
    px = cv2.perspectiveTransform(np.array([list(marks.values())]), warp)[0]
    return {
        name: (float(x), float(y))
        for name, (x, y) in zip(marks, px, strict=True)
        if 0 <= x < size[0] and 0 <= y < size[1]
    }


def _disagree(a: Marks, b: Marks, limit: float) -> bool | None:
    """Whether two readings of one picture differ; None when they share nothing to compare."""
    off = [math.dist(spot, b[name]) for name, spot in a.items() if name in b]
    # One frame calling the left basket the right one shares no names, only places.
    swapped = [
        math.dist(spot, b[other])
        for name, spot in a.items()
        if (other := _OTHER_END.get(name)) and other in b
    ]
    if any(miss <= limit for miss in swapped):
        return True
    return float(np.median(off)) > limit if off else None


def _agreeing(shots: dict[float, _Shot]) -> tuple[dict[float, Marks], set[float]]:
    """Every frame's marks joined with those carried from the frames that agree with it.

    Also the times of the frames that at least one other agrees with.
    """
    carried: dict[tuple[float, float], Marks] = {}
    verdict: dict[tuple[float, float], bool] = {}
    for a, one in shots.items():
        for b, two in shots.items():
            if a >= b:
                continue
            limit = MAX_MISS * px_scale(one.size)
            warp, agree = _warp(*_pairs(one.features, two.features), one.size)
            if agree.sum() < MIN_AGREE:
                continue
            there = _carry(one.marks, warp, two.size)
            differ = _disagree(there, two.marks, limit)
            if differ is not None:
                verdict[a, b] = verdict[b, a] = differ
                carried[a, b] = there
                carried[b, a] = _carry(two.marks, np.linalg.inv(warp), one.size)

    kept = set(shots)
    while True:
        votes_on = {t: [verdict[t, o] for o in kept if (t, o) in verdict] for t in kept}
        against = {t: 2 * sum(votes) - len(votes) for t, votes in votes_on.items() if any(votes)}
        if not against:
            break
        most = max(against.values())
        worst = [t for t, count in against.items() if count == most]
        # Frames that nothing backs all go: nothing says which of them is right. In a tie between
        # groups, as when the camera was moved halfway, one goes and the other group wins.
        alone = [t for t in worst if all(votes_on[t])]
        kept -= set(alone or worst[-1:])

    joined: dict[float, Marks] = {}
    for t in kept:
        limit = MAX_MISS * px_scale(shots[t].size)
        votes: dict[str, list[tuple[float, float]]] = {}
        for marks in [shots[t].marks, *(carried[o, t] for o in kept if (o, t) in carried)]:
            for name, spot in marks.items():
                votes.setdefault(name, []).append(spot)
        joined[t] = {}
        for name, spots in votes.items():
            middle = np.median(np.array(spots), axis=0)
            close = [spot for spot in spots if math.dist(spot, middle) <= limit]
            if 2 * len(close) > len(spots):
                x, y = np.mean(close, axis=0)
                joined[t][name] = (float(x), float(y))
    backed = {t for t in kept if any((t, o) in verdict for o in kept)}
    return joined, backed


def find_marks(
    video: Path, times: list[float], read: Read, court: Court = _COURT
) -> dict[float, Marks]:
    """Court marks in a few sharp frames, each agreeing with another; empty when none do.

    `times` are places to look, spread over the game: 24 or more, so that a first eight that miss
    one end can be followed by others. Each frame read is the sharpest just after its time.
    """
    left = sorted(set(times))
    shots: dict[float, _Shot] = {}
    joined: dict[float, Marks] = {}
    backed: set[float] = set()
    for _ in range(ROUNDS):
        picks = (
            [left[i] for i in np.unique(np.linspace(0, len(left) - 1, READS).round().astype(int))]
            if left
            else []
        )
        left = [t for t in left if t not in picks]
        for t in picks:
            sharp = _sharpest(video, t)
            if sharp is None or sharp[0] in shots:
                continue
            height, width = sharp[1].shape[:2]
            marks = _ask(sharp[1], read)
            if marks:
                gray = _small(sharp[1])
                features = _features(gray, width, [])
                shots[sharp[0]] = _Shot((width, height), gray, features, marks)
        joined, backed = _agreeing(shots)
        seen = [
            sum(any(n.startswith(e) for n in joined[t]) for t in backed) for e in ("left", "right")
        ]
        if min(seen) >= 2:
            break
    if not backed:
        return {}
    joined = {t: marks for t, marks in joined.items() if t in backed}
    # A first solve says which painted lines are where, and the lines are sharper than a reading.
    size = shots[next(iter(joined))].size
    _, views = solve_marks(joined, size, court)
    return {
        t: _to_crossings(marks, views[t], shots[t].gray) if math.isfinite(views[t].f) else marks
        for t, marks in sorted(joined.items())
    }


# --- Following the camera


@dataclass
class _Anchor:
    view: View
    features: _Features
    ways: Floats  # the court direction of each feature


def _anchor(view: View, features: _Features) -> _Anchor:
    ways = unit(pixel_rays(view.lens, view.f, features.px) @ view.rot)
    good = np.isfinite(ways).all(1)
    return _Anchor(view, _Features(features.px[good], features.looks[good]), ways[good])


@lru_cache(maxsize=64)
def _marked_frame(video: Path, t: float) -> tuple[Image, _Features] | None:
    """A marked frame, kept because every chunk of the game needs it."""
    for _, image in frames(video, t, t + 1):
        small = _small(image)
        return small, _features(small, image.shape[1], [])
    return None


def _aim(lens: Lens, f: float, ways: Floats, px: Floats) -> tuple[float, Floats]:
    """Focal length and turn that put court directions on pixels, from a guess at f."""
    soft = READ_ERROR * px_scale(lens.size)
    zooms = f * np.geomspace(0.6, 1.7, 15)
    rays = np.nan_to_num(unit(pixel_rays(lens, zooms, px[None])))
    turns = best_turn(rays, np.broadcast_to(ways, rays.shape))

    def off(f: Any, rot: Any) -> Any:
        return np.nan_to_num(project(np.zeros(3), lens.k1, lens.size, f, rot, ways) - px, nan=1e4)

    best = int(np.median(np.linalg.norm(off(zooms, turns), axis=-1), axis=-1).argmin())
    f, rot = float(zooms[best]), turns[best]
    step = 1e-6
    for _ in range(6):  # Gauss-Newton with soft-L1 weights
        here = off(f, rot)
        d = np.eye(4) * step
        slope = (off(f * np.exp(d[:, 0]), turned(d[:, 1:], rot)) - here) / step
        weight = (1 + (here**2).sum(1) / soft**2) ** -0.5
        lhs = np.einsum("ina,jna,n->ij", slope, slope, weight)
        move = np.linalg.solve(lhs, -np.einsum("ina,na,n->i", slope, here, weight))
        f, rot = f * math.exp(move[0]), turned(move[1:], rot)
        if np.abs(move).max() < 1e-6:
            break
    return f, rot


def _carried(view: View, rot: Floats) -> Floats | None:
    """The spread of a view as seen by the same camera turned to rot."""
    if view.spread is None:
        return None
    turn = np.eye(8)
    turn[5:, 5:] = rot @ view.rot.T
    return np.asarray(turn @ view.spread @ turn.T)


def _match(anchor: _Anchor, features: _Features, t: float) -> tuple[View, int] | None:
    """The view that turns the anchor's background into this one, and how many points agree."""
    lens = anchor.view.lens
    # _pairs keeps pixel pairs; the directions go along as the index of the anchor's point.
    index = _Features(np.arange(len(anchor.ways))[:, None].astype(float), anchor.features.looks)
    which, px = _pairs(index, features)
    if len(px) < MIN_AGREE:
        return None
    rows = which[:, 0].astype(int)
    ways = anchor.ways[rows]
    _, agree = _warp(anchor.features.px[rows], px, lens.size)
    f, rot = anchor.view.f, anchor.view.rot
    for _ in range(2):
        if agree.sum() < MIN_AGREE:
            return None
        # Only turning and zooming is allowed, which a moved camera cannot always imitate.
        f, rot = _aim(lens, f, ways[agree], px[agree])
        shown = project(np.zeros(3), lens.k1, lens.size, f, rot, ways)
        agree = np.linalg.norm(shown - px, axis=1) < AGREE_PX * px_scale(lens.size)
    count = int(agree.sum())
    if count < MIN_AGREE:
        return None
    # A scoreboard drawn on the picture never moves, and matches even when nothing else does.
    if math.sqrt(np.linalg.eigvalsh(np.cov(px[agree].T))[0]) < 0.03 * lens.size[0]:
        return None
    return View(t, lens, f, rot, True, anchor.view.err_ft, spread=_carried(anchor.view, rot)), count


AIM_NOISE = 3e-4  # radians, how steady one frame's match is
PAN_CHANGE = 0.01  # rad^2/s^3, how suddenly an operator changes the speed of a pan or zoom


def _smooth(times: Floats, values: Floats) -> tuple[Floats, Floats]:
    """Forward and backward Kalman pass at steady speed, filling nan rows.

    Returns the values and how uncertain each row is, which grows inside a gap.
    """
    count, wide = values.shape
    state, spread = np.zeros((count, 2, wide)), np.zeros((count, 2, 2))
    ahead, ahead_spread = state.copy(), spread.copy()
    state[0, 0], spread[0] = values[0], np.diag([AIM_NOISE**2, 1.0])
    steps = np.diff(times, prepend=times[0])
    go = np.tile(np.eye(2), (count, 1, 1))
    go[:, 0, 1] = steps
    for i in range(1, count):
        s = steps[i]
        ahead[i] = go[i] @ state[i - 1]
        drift = PAN_CHANGE * np.array([[s**3 / 3, s**2 / 2], [s**2 / 2, s]])
        ahead_spread[i] = go[i] @ spread[i - 1] @ go[i].T + drift
        state[i], spread[i] = ahead[i], ahead_spread[i]
        if not np.isnan(values[i, 0]):
            gain = ahead_spread[i][:, 0] / (ahead_spread[i][0, 0] + AIM_NOISE**2)
            state[i] = ahead[i] + np.outer(gain, values[i] - ahead[i][0])
            spread[i] = ahead_spread[i] - np.outer(gain, ahead_spread[i][0])
    for i in range(count - 2, -1, -1):
        back = spread[i] @ go[i + 1].T @ np.linalg.inv(ahead_spread[i + 1])
        state[i] += back @ (state[i + 1] - ahead[i + 1])
        spread[i] += back @ (spread[i + 1] - ahead_spread[i + 1]) @ back.T
    return state[:, 0], np.sqrt(np.maximum(spread[:, 0, 0], 0))


def _aim_error(view: View, angle: float) -> float:
    """Typical feet on the visible floor for a view turned or zoomed wrongly by `angle`."""
    px = visible_floor(view.lens, view.f, view.rot)
    if not len(px):
        return math.inf
    here = floor_points(view.lens, view.f, view.rot, px)
    total = 0.0
    for axis in range(4):
        d = np.zeros(4)
        d[axis] = angle
        moved = floor_points(view.lens, view.f * math.exp(d[0]), turned(d[1:], view.rot), px)
        total += float(np.nanmean(((moved - here) ** 2).sum(1)))
    return math.sqrt(total)


def _apart(a: View, b: View) -> float:
    """How differently two views look: the turn between them in picture widths, and the zoom."""
    turn = math.acos(min(1.0, max(-1.0, float(a.rot[2] @ b.rot[2]))))
    return turn * b.f / b.lens.size[0] + abs(math.log(a.f / b.f))


def _unlike_the_paint(views: list[View], paint: list[tuple[Floats, Floats]]) -> list[float]:
    """Feet each marked view's floor moves when its painted three-point line has a say too.

    Infinite when that shows a mark to be misread. There are only a few marks, so the solve bends
    to fit a wrong one; a hundred points of paint do not.
    """
    lens = views[0].lens
    where = landmarks(lens.court)
    start = np.zeros(4 + 4 * len(views))
    start[:4], start[4::4] = [*lens.position, lens.k1], [math.log(view.f) for view in views]
    fit = refine(
        [
            np.concatenate([list(v.marks.values()), px])
            for v, (px, _) in zip(views, paint, strict=True)
        ],
        [
            np.concatenate([[where[name] for name in v.marks], xyz])
            for v, (_, xyz) in zip(views, paint, strict=True)
        ],
        lens.size,
        start,
        np.array([view.rot for view in views]),
    )
    moves = []
    off: dict[str, list[Floats]] = {}  # each floor mark's miss, for each frame
    for view, f, rot in zip(views, fit.f, fit.rot, strict=True):
        px = visible_floor(lens, view.f, view.rot)
        before, after = floor_points(lens, view.f, view.rot, px), floor_points(fit.lens, f, rot, px)
        moves.append(typical(np.linalg.norm(after - before, axis=1)))
        for name, spot in view.marks.items():
            x, y, z = where[name]
            if z == 0:
                at = floor_points(fit.lens, f, rot, np.array([spot]))[0]
                off.setdefault(name, []).append(at - [x, y])
    # Averaged over the frames, unsteady reading cancels out and a wrong place does not.
    if any(np.linalg.norm(np.mean(each, axis=0)) > MISREAD_FT for each in off.values()):
        return [math.inf] * len(views)
    return moves


def _trusted(video: Path, marked: dict[float, View], people: People) -> tuple[list[_Anchor], float]:
    """The marked frames whose court the paint bears out, and how strong their lines are.

    A strength of 0 means the paint is too faint to check anything, and the marks' own word is
    taken. Marks can fit each other and still be wrong, so paint that disagrees always wins.
    """
    looked = []
    for t, view in marked.items():
        shot = _marked_frame(video, t) if math.isfinite(view.f) else None
        if shot:
            lines, arc = _line_check(view, shot[0]), _arc_paint(view, shot[0], people(t))
            looked.append((view, shot[1], lines, arc))
    # One solve placed them all, so they are right or wrong together, and a wrong court has
    # single frames that pass by luck.
    arcs = [(view, arc) for view, _, _, arc in looked if arc]
    drawn_right = bool(arcs) and float(np.mean([arc[0] for _, arc in arcs])) >= ARC_SHARE
    off = {view.t: 0.0 for view, _ in arcs}
    solved = [(view, arc) for view, arc in arcs if view.marks]
    if drawn_right and solved:
        moves = _unlike_the_paint([view for view, _ in solved], [arc[1:] for _, arc in solved])
        off |= {view.t: move for (view, _), move in zip(solved, moves, strict=True)}
    trusted, by_word, strengths, readable = [], [], [], False
    for view, features, lines, arc in looked:
        if lines and lines[1] >= MIN_PAINT:
            readable = True
            error = math.hypot(view.err_ft, off.get(view.t, math.inf))
            if drawn_right and max(lines[0], error) <= OK_FT:
                trusted.append(_anchor(replace(view, ok=True, err_ft=error), features))
                strengths.append(lines[1])
        elif view.ok:
            by_word.append(_anchor(view, features))
    if readable:
        return trusted, float(np.median(strengths)) if strengths else 0.0
    return by_word, 0.0


def follow(
    video: Path, marked: dict[float, View], people: People, start_s: float, end_s: float
) -> list[View]:
    """A view for every frame with start_s <= time < end_s, from the frames in `marked`.

    `people` gives the boxes at a frame's time, only for times in this stretch.
    """
    anchors, usual = _trusted(video, marked, people)
    times: list[float] = []
    found: list[View | None] = []
    checks: list[tuple[float, float]] = []  # time, feet the painted lines are off
    last: View | None = None
    tried = searched = checked = -math.inf
    court = next((view.lens.court for view in marked.values()), _COURT)
    lens = Lens(np.full(3, math.nan), 0.0, (0, 0), court)
    for t, image in frames(video, start_s, end_s):
        times.append(t)
        found.append(None)
        if not anchors:
            lens.size = (image.shape[1], image.shape[0])
            continue
        if t - tried < MATCH_S:
            continue
        tried = t
        small = _small(image)
        features = _features(small, image.shape[1], people(t))
        near = anchors
        if last:
            before = last
            near = sorted(anchors, key=lambda one: _apart(one.view, before))
        # Every anchor is tried only now and then: a camera that was moved stays lost for long.
        everything = t - searched >= CHECK_S
        got = None
        for i, anchor in enumerate(near):
            if i and not everything:
                break
            searched = t if i else searched
            got = _match(anchor, features, t)
            if got:
                break
        if not got:
            continue
        view, agree = got
        last = found[-1] = view
        if t - checked >= CHECK_S:
            checked = t
            paint = _line_check(view, small) if usual else None
            if paint:
                miss = paint[0] if paint[1] >= SAME_PAINT * usual else math.inf
                checks.append((t, miss))
                # Where no marked frame looks, a checked view serves as one more.
                fresh = _apart(anchor.view, view) > 0.3 and agree >= 1.5 * MIN_AGREE
                if fresh and miss < OK_FT / 2:
                    anchors.append(_anchor(view, features))
    if anchors:
        lens = anchors[0].view.lens
    return _settle(times, found, tried, checks, lens)


def _settle(
    times: list[float],
    found: list[View | None],
    tried: float,  # the last frame that was matched, or that failed to
    checks: list[tuple[float, float]],
    lens: Lens,
) -> list[View]:
    """Smooths matched views, fills short gaps, and says which views can be trusted."""
    out = [View(t, lens, math.nan, np.eye(3), False, math.inf) for t in times]
    known = [i for i, view in enumerate(found) if view]
    breaks = [n for n in range(1, len(known)) if times[known[n]] - times[known[n - 1]] > GAP_S]
    check_times = [t for t, _ in checks]
    for run in np.split(np.array(known, int), breaks):
        if not len(run):
            continue
        first, final = int(run[0]), int(run[-1])
        if times[final] == tried:
            final = len(times) - 1  # only frames that were never tried are left
        rows = range(first, final + 1)
        start = found[first]
        assert start is not None
        values = np.full((len(rows), 4), math.nan)
        for i in run:
            view = found[i]
            assert view is not None
            turn = cv2.Rodrigues(view.rot @ start.rot.T)[0].ravel()
            values[i - first] = [math.log(view.f), *turn]
        smooth, unsure = _smooth(np.array([times[i] for i in rows]), values)
        near = start
        for i, (zoom, *turn), angle in zip(rows, smooth, unsure, strict=True):
            rot = turned(np.array(turn), start.rot)
            view = View(times[i], start.lens, math.exp(zoom), rot, True, 0.0)
            own = found[i]
            near = own or near
            view.spread = _carried(near, rot)
            # The worse of the checks before and after: a move may be anywhere between them.
            after = bisect_left(check_times, times[i])
            beside = [m for t, m in checks[max(after - 1, 0) : after + 1] if abs(t - times[i]) <= 2]
            slack = 0.0 if own else _aim_error(view, float(angle))
            view.err_ft = math.hypot(near.err_ft, max(beside, default=0.0), slack)
            view.ok = view.err_ft <= OK_FT
            if not beside:
                view.err_ft = math.hypot(view.err_ft, UNCHECKED_FT)
            out[i] = view
    return out


def find_again(video: Path, views: list[View], read: Read, people: People) -> list[View]:
    """Tries to find the court afresh wherever it was lost for 5 s or more.

    The camera may have been moved, and more than once, so whatever is still lost is tried
    again for as long as each try finds something.
    """
    out = list(views)
    at = 0
    while at < len(out):
        end = at
        while end < len(out) and not out[end].ok:
            end += 1
        if end == at or out[end - 1].t - out[at].t < LOST_S:
            at = max(end, at + 1)
            continue
        start_s, last_s = out[at].t, out[end - 1].t
        spread = np.linspace(start_s, last_s, 2 * READS * ROUNDS + 1)[1::2]
        court = out[at].lens.court
        found = find_marks(video, list(spread), read, court)
        marks = {t: m for t, m in found.items() if t <= last_s}
        marked: dict[float, View] = {}
        if marks:
            _, marked = solve_marks(marks, out[at].lens.size, court)
        fixed = 0
        if any(math.isfinite(view.f) for view in marked.values()):
            new = {
                v.t: v
                for v in follow(video, marked, people, start_s, math.nextafter(last_s, math.inf))
            }
            for i in range(at, end):
                view = new.get(out[i].t)
                if view and view.ok:
                    out[i], fixed = view, fixed + 1
        if not fixed:
            at = end
    return out
