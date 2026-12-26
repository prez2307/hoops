"""Finding the court in a game's video and following it from frame to frame.

A few frames are read for court marks and solved by `camera.solve_marks`. Every other frame is
matched to those by its background, and the painted floor is compared with the drawn court.
"""

import math
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from film.domain.court import LANDMARKS, Court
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
    pixel_rays,
    project,
    px_scale,
    solve_marks,
    turned,
    unit,
)
from film.vision.paint import arc_agrees, line_check, to_crossings
from film.vision.video import Image, frames, peeks

Read = Callable[[Image], dict[str, tuple[float, float, bool]]]
People = Callable[[float], list[Box]]

READS, ROUNDS = 8, 3
SHARP_S = 0.5  # the sharpest frame within this long of an asked time is read

MATCH_WIDTH = 960  # pictures are shrunk to this before matching
FEATURES = 1500
MIN_AGREE = 40
AGREE_PX = 4.0
CHECK_S = 0.5  # how often painted lines are compared
MATCH_S = 0.06  # matching every other frame of 30 a second is enough; the rest are smoothed in
KEY_S = 0.5  # how often a frame is matched to the marked ones; between, its points are followed
CARRY_S = 5.0  # how long the court is carried from frame to frame with no marked frame in sight
CORNERS = 400
GAP_S = 1.0
STILL_PX = 1.5  # what is printed on the picture moves less than this from frame to frame
CELLS = 40  # squares across the picture, when looking for it
MOST_PRINTED = 0.25  # share of the picture
UNCHECKED_FT = 4.0  # least error claimed when no paint could be compared, or nothing else vouches
LOST_S = 5.0
MIN_PAINT = 2.0  # with less than this on the marked frames, a floor's lines cannot be checked
SAME_PAINT = 0.7  # share of the marked frames' line strength that a right view still has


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


def _background(small: Image, shrink: float, people: list[Box]) -> Image:
    """255 where nobody is."""
    mask = np.full(small.shape, 255, np.uint8)
    for box in people:
        x1, y1, x2, y2 = (round(side * shrink) for side in (box.x1, box.y1, box.x2, box.y2))
        mask[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = 0
    return mask


def _features(small: Image, width: int, people: list[Box]) -> _Features:
    """SIFT points outside the people, in pixels of the picture `width` wide."""
    shrink = small.shape[1] / width
    mask = _background(small, shrink, people)
    points, looks = cv2.SIFT.create(FEATURES).detectAndCompute(small, mask)
    if looks is None:
        return _Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    return _Features(np.array([p.pt for p in points]) / shrink, np.asarray(looks, np.float32))


def _without(features: _Features, boxes: list[Box]) -> _Features:
    """The points outside the boxes."""
    x, y = features.px.T
    out = np.ones(len(x), bool)
    for box in boxes:
        out &= ~((box.x1 <= x) & (x <= box.x2) & (box.y1 <= y) & (y <= box.y2))
    return _Features(features.px[out], features.looks[out])


def _printed(frames: list[_Features], size: tuple[int, int]) -> list[Box]:
    """Where something is printed on the picture, such as the score: what looks the same at the
    same place while the camera points elsewhere. It matches perfectly from every frame to every
    other, so left in it outvotes the gym whenever that is blurred or barely shared."""
    if len(frames) < 3:
        return []
    cell = size[0] / CELLS
    votes = np.zeros((math.ceil(size[1] / cell), CELLS), int)
    pairs = list(combinations(frames, 2))
    for one, two in pairs:
        a, b = _pairs(one, two)
        still = a[np.linalg.norm(a - b, axis=1) < STILL_PX * px_scale(size)]
        seen = np.zeros_like(votes)
        rows, columns = np.minimum(still // cell, [CELLS - 1, len(votes) - 1]).astype(int).T[::-1]
        seen[rows, columns] = 1
        votes += seen
    fixed = 2 * votes >= len(pairs)
    # When most of the picture stays, it is the camera that does.
    if fixed.mean() > MOST_PRINTED:
        return []
    return [
        Box((x - 0.5) * cell, (y - 0.5) * cell, (x + 1.5) * cell, (y + 1.5) * cell, 1.0, "printed")
        for y, x in np.argwhere(fixed).tolist()
    ]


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
    video: Path,
    times: list[float],
    read: Read,
    court: Court | None = None,
    both_ends: bool = True,
) -> dict[float, Marks]:
    """Court marks in a few sharp frames, each agreeing with another; empty when none do.

    `times` are places to look, spread over the game: 24 or more, so that a first eight that miss
    one end can be followed by others. Without `both_ends` two that agree are enough. Each frame read is the sharpest just after its time.
    """
    left = sorted(set(times))
    shots: dict[float, _Shot] = {}
    joined: dict[float, Marks] = {}
    backed: set[float] = set()
    size = (0, 0)
    for _ in range(ROUNDS):
        if not left:
            break
        at = np.linspace(0, len(left) - 1, READS).round().astype(int)
        picks = [left[i] for i in np.unique(at)]
        left = [t for t in left if t not in picks]
        for t in picks:
            sharp = _sharpest(video, t)
            if sharp is None or sharp[0] in shots:
                continue
            height, width = sharp[1].shape[:2]
            size = (width, height)
            marks = _ask(sharp[1], read)
            if marks:
                gray = _small(sharp[1])
                features = _features(gray, width, [])
                shots[sharp[0]] = _Shot(size, gray, features, marks)
        printed = _printed([shot.features for shot in shots.values()], size) if shots else []
        joined, backed = _agreeing(
            {t: replace(s, features=_without(s.features, printed)) for t, s in shots.items()}
        )
        if both_ends:
            enough = all(
                sum(any(n.startswith(end) for n in joined[t]) for t in backed) >= 2
                for end in ("left", "right")
            )
        else:
            enough = len(backed) >= 2
        if enough:
            break
    if not backed:
        return {}
    joined = {t: marks for t, marks in joined.items() if t in backed}
    # A first solve says which painted lines are where, and the lines are sharper than a reading.
    _, views = solve_marks(joined, size, court or Court())
    return {
        t: to_crossings(marks, views[t], shots[t].gray) if math.isfinite(views[t].f) else marks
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
    # _pairs keeps pixel pairs; the directions go along as the index of the anchor's point.
    index = _Features(np.arange(len(anchor.ways))[:, None].astype(float), anchor.features.looks)
    which, px = _pairs(index, features)
    if len(px) < MIN_AGREE:
        return None
    rows = which[:, 0].astype(int)
    return _turned_view(anchor.view, anchor.features.px[rows], anchor.ways[rows], px, t)


def _turned_view(
    base: View, was: Floats, ways: Floats, px: Floats, t: float
) -> tuple[View, int] | None:
    """The base view turned and zoomed so that court directions seen at `was` are seen at `px`,
    and how many of the points agree."""
    lens = base.lens
    _, agree = _warp(was, px, lens.size)
    f, rot = base.f, base.rot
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
    return View(t, lens, f, rot, True, base.err_ft, spread=_carried(base, rot)), count


@dataclass
class _Key:
    """A frame matched to the marked ones, and points of its background to follow from it."""

    view: View
    small: Image
    corners: npt.NDArray[np.float32]  # in the small picture
    px: Floats
    ways: Floats


def _key(view: View, small: Image, people: list[Box]) -> _Key | None:
    shrink = small.shape[1] / view.lens.size[0]
    mask = _background(small, shrink, people)
    corners = cv2.goodFeaturesToTrack(small, CORNERS, 0.01, 10, mask=mask)
    if corners is None:
        return None
    px = corners[:, 0].astype(float) / shrink
    ways = unit(pixel_rays(view.lens, view.f, px) @ view.rot)
    good = np.isfinite(ways).all(1)
    return _Key(view, small, np.asarray(corners[good], np.float32), px[good], ways[good])


def _glide(key: _Key, small: Image, t: float) -> View | None:
    """The view a moment after the key frame, from where its points went. Ten times cheaper than
    a match, and errors do not add up, since each frame is compared with the key frame."""
    if len(key.corners) < MIN_AGREE:
        return None
    new, there, _ = cv2.calcOpticalFlowPyrLK(key.small, small, key.corners, None, maxLevel=4)
    back, here, _ = cv2.calcOpticalFlowPyrLK(small, key.small, new, None, maxLevel=4)
    returned = np.linalg.norm(back - key.corners, axis=2).ravel() < 1
    good = returned & (there.ravel() > 0) & (here.ravel() > 0)
    px = new[good, 0].astype(float) * key.view.lens.size[0] / small.shape[1]
    got = _turned_view(key.view, key.px[good], key.ways[good], px, t)
    return got[0] if got else None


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
    turned_wrong = replace(view, spread=np.diag([0.0] * 4 + [angle**2] * 4))
    return turned_wrong.usual_error


def _apart(a: View, b: View) -> float:
    """How differently two views look: the turn between them in picture widths, and the zoom."""
    turn = math.acos(min(1.0, max(-1.0, float(a.rot[2] @ b.rot[2]))))
    return turn * b.f / b.lens.size[0] + abs(math.log(a.f / b.f))


def judge(video: Path, marked: dict[float, View]) -> dict[float, View]:
    """The views of one `solve_marks`, checked against the painted three-point line.

    Do this once for each solve and give the result to every `follow`. A view the marks prove
    keeps its error if the paint agrees, and claims at least 4 ft if not: the line may be hidden
    or another one. One they do not prove needs the paint to agree, and claims at least 4 ft: a
    misread mark bends the camera towards itself, and the line at one end says little about the
    other.
    """
    shots = {t: _marked_frame(video, t) for t, view in marked.items() if math.isfinite(view.f)}
    seen = {t: (marked[t], shot[0]) for t, shot in shots.items() if shot}
    agrees = arc_agrees(list(seen.values()))
    out = {t: replace(view, ok=False) for t, view in marked.items()}
    for t, (view, gray) in seen.items():
        if not (view.ok or agrees) or view.err_ft > OK_FT:
            continue
        lines = line_check(view, gray)
        sure = view.ok and agrees
        out[t] = replace(
            view,
            ok=True,
            err_ft=view.err_ft if sure else UNCHECKED_FT,
            paint=lines[1] if lines else 0.0,
        )
    return out


def follow(
    video: Path, marked: dict[float, View], people: People, start_s: float, end_s: float
) -> list[View]:
    """A view for every frame with start_s <= time < end_s, from the ok frames in `marked`.

    `marked` comes from `judge`; without it no view claims less than 4 ft.
    `people` gives the boxes at a frame's time, only for times in this stretch.
    """
    shots = {t: shot for t in marked if (shot := _marked_frame(video, t))}
    size = next((view.lens.size for view in marked.values()), (0, 0))
    printed = _printed([features for _, features in shots.values()], size)
    anchors = [
        _anchor(view, _without(shots[t][1], printed))
        for t, view in marked.items()
        if view.ok and t in shots
    ]
    usual = float(np.median([anchor.view.paint for anchor in anchors])) if anchors else 0.0
    times: list[float] = []
    found: list[View | None] = []
    checks: list[tuple[float, float]] = []  # time, feet the painted lines are off
    last: View | None = None
    key: _Key | None = None
    prior: tuple[View, Image] | None = None  # the last frame tried, if its view was found
    matched = -math.inf  # when a marked frame last fitted
    guessed: list[int] = []  # frames since the court was first carried, until a check proves them
    alone: list[int] = []  # carried frames that were never proven
    tried = searched = checked = -math.inf
    court = next((view.lens.court for view in marked.values()), Court())
    lens = Lens(np.full(3, math.nan), 0.0, (0, 0), court)
    for t, picture in peeks(video, start_s, end_s):
        times.append(t)
        found.append(None)
        if not anchors:
            if len(times) == 1:
                height, width = picture().shape[:2]
                lens.size = (width, height)
            continue
        if t - tried < MATCH_S:
            continue
        tried = t
        image = picture()
        small = _small(image)
        if key and t - key.view.t < KEY_S and (glided := _glide(key, small, t)):
            last = found[-1] = glided
            prior = glided, small
            if guessed:
                guessed.append(len(found) - 1)
            continue
        boxes = people(t) + printed
        features = _features(small, image.shape[1], boxes)
        key = None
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
            # In a fast swing past midcourt no marked frame shows the same wall, or all is blurred.
            # The frame just before still does.
            if prior and t - matched < CARRY_S:
                view, small_prior = prior
                key = _key(view, small_prior, people(view.t) + printed)
                carried = _glide(key, small, t) if key else None
                if carried:
                    prior = carried, small
                    last = found[-1] = carried
                    guessed.append(len(found) - 1)
                    continue
            prior = None
            alone += guessed
            guessed = []
            continue
        view, agree = got
        last = found[-1] = view
        prior, matched = (view, small), t
        if guessed:
            guessed.append(len(found) - 1)
        key = _key(view, small, boxes)
        if t - checked >= CHECK_S:
            checked = t
            paint = line_check(view, small) if usual >= MIN_PAINT else None
            if paint:
                miss = paint[0] if paint[1] >= SAME_PAINT * usual else math.inf
                checks.append((t, miss))
                if agree >= 1.5 * MIN_AGREE and miss < OK_FT / 2:
                    guessed = []
                    # Where no marked frame looks, a checked view serves as one more.
                    if _apart(anchor.view, view) > 0.3:
                        anchors.append(_anchor(view, features))
    # Until a marked frame clearly fits again the camera may have been moved on the way.
    for i in alone + guessed:
        guess = found[i]
        assert guess is not None
        guess.err_ft = max(guess.err_ft, UNCHECKED_FT)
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
            added = math.hypot(max(beside, default=0.0), slack)
            view.ok = added <= OK_FT
            view.err_ft = math.hypot(near.err_ft, added)
            if not beside:
                view.err_ft = max(view.err_ft, UNCHECKED_FT)
            out[i] = view
    return out


def find_again(video: Path, views: list[View], read: Read, people: People) -> list[View]:
    """Tries to find the court afresh wherever it was lost for 5 s or more.

    Only after the last view that is ok: where the old marks fit again later, the camera was not
    moved, and reading marks afresh would say nothing new. It may have been moved more than once,
    so whatever is still lost is tried again for as long as each try finds something.
    """
    out = list(views)
    at = next((i for i in range(len(out), 0, -1) if out[i - 1].ok), 0)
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
        found = find_marks(video, list(spread), read, court, both_ends=False)
        marks = {t: m for t, m in found.items() if t <= last_s}
        marked: dict[float, View] = {}
        if marks:
            marked = judge(video, solve_marks(marks, out[at].lens.size, court)[1])
        fixed = 0
        if any(view.ok for view in marked.values()):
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
