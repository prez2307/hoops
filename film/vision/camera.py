"""Where the camera stands and points, so pixels become court feet.

A tripod camera on the near sideline has one position for the whole game and only pans, tilts
and zooms. That position is solved from a few marked frames, then every other frame is matched
to the marked ones by its background. A court position needs a view with `ok`; without it
`to_floor` still answers but `floor_error` is infinite.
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
from scipy.optimize import least_squares

from film.domain.court import LANDMARKS, Court, landmarks
from film.domain.types import Box
from film.vision.video import Image, frames

Floats = npt.NDArray[np.float64]
Marks = dict[str, tuple[float, float]]
Read = Callable[[Image], dict[str, tuple[float, float, bool]]]
People = Callable[[float], list[Box]]

# Pixel limits are for a picture 1920 wide and shrink with it.
FULL_WIDTH = 1920
READ_ERROR = 2.0  # px, how well a mark is read; also the soft-L1 scale
MAX_MISS = 8.0  # px, more than this and two readings disagree
OK_FT = 1.5  # a view further off than this is not ok

# Where a camera on the near side can stand: feet past the ends, from the sideline, and up.
STAND_LOW, STAND_HIGH = np.array([-30.0, 51.0, 4.0]), np.array([114.0, 160.0, 50.0])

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
UNCHECKED_FT = 1.0  # taken as the error when no painted line was clear within 2 s
LOST_S = 5.0
LINE_LEVEL = 4.0  # grey levels a painted line stands out from the floor beside it
MIN_PAINT = 2.0  # with less than this on the marked frames, a floor's lines cannot be checked
SAME_PAINT = 0.7  # share of the marked frames' line strength that a right view still has


@dataclass(eq=False)
class Lens:
    position: Floats  # feet
    k1: float  # radial bend, on (x/z, y/z)
    size: tuple[int, int]  # picture width and height; the optical centre is its middle


@dataclass(eq=False)
class View:
    t: float
    lens: Lens
    f: float  # pixels
    rot: Floats  # court to camera (right, down, ahead). Mirrors, as court y runs towards us
    ok: bool
    err_ft: float  # typical floor error from the camera alone


# --- Pixels and court


def _project(position: Floats, k1: float, size: tuple[int, int], f: Any, rot: Any, xyz: Any) -> Any:
    """Pixels of court points; nan behind the camera or where the lens model folds over."""
    at = np.einsum("...ij,...nj->...ni", rot, xyz - position)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        flat = at[..., :2] / at[..., 2:]
        far = (flat**2).sum(-1, keepdims=True)
        px = np.asarray(f)[..., None, None] * (1 + k1 * far) * flat + np.array(size) / 2
        return np.where((at[..., 2:] > 0.1) & (1 + 3 * k1 * far > 0), px, np.nan)


def _rays(lens: Lens, f: Any, px: Any) -> Any:
    """Camera directions (x, y, 1) of pixels, the inverse of the lens; nan where it has none."""
    bent = (px - np.array(lens.size) / 2) / np.asarray(f)[..., None, None]
    radius = np.linalg.norm(bent, axis=-1, keepdims=True)
    true = radius
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(12 if lens.k1 else 0):
            slope = 1 + 3 * lens.k1 * true**2
            true = true - (true * (1 + lens.k1 * true**2) - radius) / slope
        good = np.abs(true * (1 + lens.k1 * true**2) - radius) < 1e-9
        good &= (1 + 3 * lens.k1 * true**2 > 0) & (true >= 0)
        flat = np.where(good, bent * np.where(radius > 0, true / radius, 1.0), np.nan)
    return np.concatenate([flat, np.ones_like(flat[..., :1])], -1)


def _floor(lens: Lens, f: Any, rot: Any, px: Any, z: float = 0.0) -> Any:
    """Where the pixels' rays meet height z; nan at or above the horizon."""
    ways = np.einsum("...ji,...nj->...ni", rot, _rays(lens, f, px))
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (z - lens.position[2]) / ways[..., 2:]
        return np.where(along > 0, lens.position[:2] + along * ways[..., :2], np.nan)


def to_pixel(view: View, xyz: tuple[float, float, float]) -> tuple[float, float]:
    """May be outside the picture. (nan, nan) for a point behind the camera."""
    lens = view.lens
    x, y = _project(lens.position, lens.k1, lens.size, view.f, view.rot, np.array([xyz]))[0]
    return float(x), float(y)


def to_floor(view: View, px: tuple[float, float], z: float = 0.0) -> tuple[float, float]:
    """The court point at height z seen at a pixel. (nan, nan) at or above the horizon."""
    x, y = _floor(view.lens, view.f, view.rot, np.array([px], float), z)[0]
    return float(x), float(y)


_ROUND = np.array([(math.cos(a), math.sin(a)) for a in np.arange(8) * math.pi / 4])


def floor_error(view: View, px: tuple[float, float], pixel_error: float = 2.0) -> float:
    """Feet the floor point may be off: the worst way to miss by pixel_error, and the camera.

    Infinite when the view is not ok or when missing by that much reaches the horizon.
    """
    if not view.ok:
        return math.inf
    spots = _floor(
        view.lens, view.f, view.rot, np.array(px) + np.vstack([[0, 0], _ROUND * pixel_error])
    )
    if np.isnan(spots).any():
        return math.inf
    return math.hypot(np.linalg.norm(spots[1:] - spots[0], axis=1).max(), view.err_ft)


# --- Solving the camera from marks


def _scale(size: tuple[int, int]) -> float:
    return size[0] / FULL_WIDTH


def _turned(by: Any, rot: Any) -> Any:
    """rot followed by small turns given as rotation vectors."""
    angle = np.linalg.norm(by, axis=-1)[..., None, None] + 1e-12
    x, y, z = np.moveaxis(by, -1, 0)
    o = np.zeros_like(x)
    k = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*by.shape[:-1], 3, 3) / angle
    return (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k) @ rot


def _best_turn(rays: Any, ways: Any) -> Any:
    """Kabsch: the mirroring turn that best carries court directions onto camera rays."""
    u, _, vt = np.linalg.svd(np.einsum("...ni,...nj->...ij", rays, ways))
    u[..., 2] *= -np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def _unit(v: Any) -> Any:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@dataclass
class _Fit:
    cost: float
    lens: Lens
    f: Floats
    rot: Floats
    miss: list[Floats]  # px per mark, per frame
    cov: Floats  # of position, k1, then log f and turn per frame


_STANDS = np.array(
    [
        (x, y, z)
        for x in np.linspace(-6, 90, 7)
        for y in (55.0, 66.0, 84.0, 110.0)
        for z in (8.0, 13.0, 20.0, 30.0)
    ]
)
_ZOOMS = np.geomspace(0.4, 8.0, 22)  # focal length as a share of the picture's width


def _fit(seen: list[Floats], world: list[Floats], size: tuple[int, int]) -> _Fit:
    """One position and k1 for all frames, focal length and turn for each."""
    soft = READ_ERROR * _scale(size)
    count = len(seen)
    who = np.repeat(np.arange(count), [len(px) for px in seen])  # the frame of each mark
    marks, places = np.concatenate(seen), np.concatenate(world)

    # From a fixed stand, each focal length has one best turn, so no local minimum is missed.
    start = Lens(_STANDS[0], 0.0, size)
    totals = np.zeros(len(_STANDS))
    zooms, turns = [], []
    f = _ZOOMS * size[0]
    for px, xyz in zip(seen, world, strict=True):
        rays = _unit(_rays(start, f, px))[None]
        ways = _unit(xyz - _STANDS[:, None])[:, None]
        rot = _best_turn(*np.broadcast_arrays(rays, ways))
        off = _project(_STANDS[:, None, None], 0.0, size, f, rot, xyz[None, None]) - px
        square = np.nan_to_num((off**2).sum(-1), nan=1e12) / soft**2
        # Capped, so that a wrong frame does not choose the stand for the others.
        cost = np.minimum(np.sqrt(1 + square) - 1, 100).mean(-1)
        best = cost.argmin(1)
        totals += cost.min(1)
        zooms.append(f[best])
        turns.append(rot[np.arange(len(_STANDS)), best])

    weak = 0.05  # k1 is rarely beyond this (2% at the edge of a wide picture); it stops a few marks from inventing a strong bend

    def misses(p: Floats, rot0: Floats) -> Floats:
        """Pixels each mark is off, then the hold on k1."""
        f, rot = np.exp(p[4::4]), _turned(p[4:].reshape(count, 4)[:, 1:], rot0)
        px = _project(p[:3], p[3], size, f[who], rot[who], places[:, None])[:, 0]
        return np.append(np.nan_to_num(px - marks, nan=1e4), p[3] / weak * soft)

    def slopes(p: Floats, rot0: Floats) -> Floats:
        # A frame's own four numbers move only its own marks, so all frames share one step.
        here, step, rows = misses(p, rot0), 1e-6, np.repeat(who, 2)
        out = np.zeros((len(here), len(p)))
        for i in range(8):
            d = np.zeros(len(p))
            d[i if i < 4 else slice(i, None, 4)] = step
            change = (misses(p + d, rot0) - here) / step
            if i < 4:
                out[:, i] = change
            else:
                out[np.arange(len(rows)), 4 * rows + i] = change[:-1]
        return out

    tried = []
    for stand in np.argsort(totals)[:4]:
        rot0 = np.array([turn[stand] for turn in turns])
        p0 = np.zeros(4 + 4 * count)
        p0[:3] = _STANDS[stand]
        p0[4::4] = np.log([zoom[stand] for zoom in zooms])
        low, high = np.full(len(p0), -np.inf), np.full(len(p0), np.inf)
        low[:3], high[:3] = STAND_LOW, STAND_HIGH
        low[3], high[3] = -0.4, 0.4

        got = least_squares(
            misses,
            p0,
            slopes,
            args=(rot0,),
            bounds=(low, high),
            loss="soft_l1",
            f_scale=soft,
            x_scale="jac",
            max_nfev=60,
        )
        tried.append((float(got.cost), got, rot0))
        if got.cost < 0.5 * soft**2 * len(marks):
            break  # as good as the reading itself, no better start to look for
    cost, got, rot0 = min(tried, key=lambda one: one[0])
    p = got.x
    each = np.linalg.norm(misses(p, rot0)[:-1].reshape(-1, 2), axis=1)
    spare = 2 * len(marks) + 1 - len(p)
    # Never better than half the reading error, however well a few marks happen to agree.
    noise = max(2 * cost / spare, (soft / 2) ** 2) if spare > 0 else math.inf
    try:
        cov = np.linalg.inv(got.jac.T @ got.jac) * noise
    except np.linalg.LinAlgError:
        cov = np.full((len(p), len(p)), math.inf)
    return _Fit(
        cost,
        Lens(p[:3], float(p[3]), size),
        np.exp(p[4::4]),
        _turned(p[4:].reshape(count, 4)[:, 1:], rot0),
        np.split(each, np.cumsum([len(px) for px in seen])[:-1]),
        cov,
    )


def _floor_grid() -> Floats:
    court = Court()
    x, y = np.meshgrid(np.linspace(2, court.length - 2, 15), np.linspace(2, court.width - 2, 9))
    return np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)


_GRID = _floor_grid()


def _visible_floor(lens: Lens, f: float, rot: Floats) -> Floats:
    """Pixels of the part of the court floor inside the picture."""
    px = _project(lens.position, lens.k1, lens.size, f, rot, _GRID)
    inside = np.all((px >= 0) & (px < lens.size), axis=1)
    return np.asarray(px[inside])


def _error_ft(fit: _Fit, frame: int) -> float:
    """Typical floor error over the court in the picture, from how well the marks fix the camera."""
    lens, f, rot = fit.lens, fit.f[frame], fit.rot[frame]
    px = _visible_floor(lens, f, rot)
    if not len(px):
        return math.inf
    here = _floor(lens, f, rot, px)
    moved = []
    step = 1e-5
    for i in range(8):
        d = np.zeros(8)
        d[i] = step
        other = Lens(lens.position + d[:3], lens.k1 + d[3], lens.size)
        moved.append((_floor(other, f * math.exp(d[4]), _turned(d[5:], rot), px) - here) / step)
    slope = np.stack(moved, -1)  # point, axis, parameter
    which = [0, 1, 2, 3, *range(4 + 4 * frame, 8 + 4 * frame)]
    spread = np.einsum("nai,ij,naj->n", slope, fit.cov[np.ix_(which, which)], slope)
    error = math.sqrt(np.nanmean(spread)) if np.isfinite(spread).any() else math.inf
    return error if math.isfinite(error) else math.inf


_SAME = {f"{end}_ft_circle_top": f"{end}_arc_top" for end in ("left", "right")}


def _clean(marks: Marks, size: tuple[int, int]) -> Marks:
    """Known names inside the picture, with the two names of one point made one."""
    spots: dict[str, list[tuple[float, float]]] = {}
    for name, (x, y) in marks.items():
        if name in LANDMARKS and 0 <= x <= size[0] and 0 <= y <= size[1]:  # False for nan
            spots.setdefault(_SAME.get(name, name), []).append((x, y))
    out: Marks = {}
    for name, both in spots.items():
        # Read twice and far apart, one of them is wrong and nothing says which.
        if math.dist(both[0], both[-1]) <= MAX_MISS * _scale(size):
            out[name] = (sum(p[0] for p in both) / len(both), sum(p[1] for p in both) / len(both))
    return out


def solve_marks(
    marks: dict[float, Marks], size: tuple[int, int], court: Court
) -> tuple[Lens, dict[float, View]]:
    """The camera's place, and a view for every marked frame (not ok for those left out)."""
    limit = MAX_MISS * _scale(size)
    nowhere = Lens(np.full(3, math.nan), 0.0, size)
    views = {t: View(t, nowhere, math.nan, np.eye(3), False, math.inf) for t in marks}
    use = {t: _clean(found, size) for t, found in marks.items()}
    # Both backboards the rules allow; which one a gym has shows in the fit.
    boards = [court, replace(court, board_bottom=9.0, board_height=4.0)]
    while use := {t: found for t, found in use.items() if len(found) >= 4}:
        times = list(use)
        if 2 * sum(map(len, use.values())) < 4 + 4 * len(use):
            break
        seen = [np.array(list(use[t].values())) for t in times]
        fit = min(
            (
                _fit(seen, [np.array([where[n] for n in use[t]]) for t in times], size)
                for where in map(landmarks, boards)
            ),
            key=lambda one: one.cost,
        )
        middle = [float(np.median(miss)) for miss in fit.miss]
        worst = int(np.argmax(middle))
        if middle[worst] > limit:
            del use[times[worst]]
            continue
        wild = [
            (t, name)
            for t, miss in zip(times, fit.miss, strict=True)
            for name, off in zip(use[t], miss, strict=True)
            if off > 2 * limit
        ]
        if wild:
            for t, name in wild:
                del use[t][name]
            continue
        for i, t in enumerate(times):
            error = _error_ft(fit, i)
            views[t] = View(t, fit.lens, float(fit.f[i]), fit.rot[i], error <= OK_FT, error)
        return fit.lens, {t: replace(view, lens=fit.lens) for t, view in views.items()}
    return nowhere, views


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


_LINES = _court_lines(Court())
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
    for axis, at, start, end in _LINES:

        def pixels(offs: Any, along: Any, axis: int = axis, at: float = at) -> Any:
            spots = np.zeros((len(along), len(offs), 3))
            spots[..., axis], spots[..., 1 - axis] = at + offs, along[:, None]
            px = _project(lens.position, lens.k1, lens.size, view.f, view.rot, spots) * shrink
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
    out = dict(marks)
    for name, spot in marks.items():
        x, y, z = LANDMARKS[name]
        across = [n for n in lines if n.axis == 0 and n.at == x and n.start - 5 <= y <= n.end + 5]
        down = [n for n in lines if n.axis == 1 and n.at == y and n.start - 5 <= x <= n.end + 5]
        if z == 0 and across and down:
            px = to_pixel(view, (x + across[0].best(y), y + down[0].best(x), 0.0))
            if math.dist(px, spot) <= 2 * MAX_MISS * _scale(view.lens.size):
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
    px = _visible_floor(view.lens, view.f, view.rot)
    if not lines or not len(px):
        return None
    floor = _floor(view.lens, view.f, view.rot, px)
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
    warp, agree = cv2.findHomography(a, b, cv2.RANSAC, AGREE_PX * _scale(size), maxIters=1000)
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
    return _clean(found, (width, height))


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
            limit = MAX_MISS * _scale(one.size)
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
        limit = MAX_MISS * _scale(shots[t].size)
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


def find_marks(video: Path, times: list[float], read: Read) -> dict[float, Marks]:
    """Court marks in a few sharp frames that agree with each other; empty when none do.

    `times` are places to look, spread over the game: 24 or more, so that a first eight that miss
    one end can be followed by others. Each frame read is the sharpest just after its time.
    """
    left = sorted(set(times))
    shots: dict[float, _Shot] = {}
    joined: dict[float, Marks] = {}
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
    if not joined:
        return {}
    # A first solve says which painted lines are where, and the lines are sharper than a reading.
    size = shots[next(iter(joined))].size
    _, views = solve_marks(joined, size, Court())
    return {
        t: _to_crossings(marks, views[t], shots[t].gray) if views[t].ok else marks
        for t, marks in sorted(joined.items())
    }


# --- Following the camera


@dataclass
class _Anchor:
    view: View
    features: _Features
    ways: Floats  # the court direction of each feature


def _anchor(view: View, features: _Features) -> _Anchor:
    ways = _unit(_rays(view.lens, view.f, features.px) @ view.rot)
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
    soft = READ_ERROR * _scale(lens.size)
    zooms = f * np.geomspace(0.6, 1.7, 15)
    rays = np.nan_to_num(_unit(_rays(lens, zooms, px[None])))
    turns = _best_turn(rays, np.broadcast_to(ways, rays.shape))

    def off(f: Any, rot: Any) -> Any:
        return np.nan_to_num(_project(np.zeros(3), lens.k1, lens.size, f, rot, ways) - px, nan=1e4)

    best = int(np.median(np.linalg.norm(off(zooms, turns), axis=-1), axis=-1).argmin())
    f, rot = float(zooms[best]), turns[best]
    step = 1e-6
    for _ in range(6):  # Gauss-Newton with soft-L1 weights
        here = off(f, rot)
        d = np.eye(4) * step
        slope = (off(f * np.exp(d[:, 0]), _turned(d[:, 1:], rot)) - here) / step
        weight = (1 + (here**2).sum(1) / soft**2) ** -0.5
        lhs = np.einsum("ina,jna,n->ij", slope, slope, weight)
        move = np.linalg.solve(lhs, -np.einsum("ina,na,n->i", slope, here, weight))
        f, rot = f * math.exp(move[0]), _turned(move[1:], rot)
        if np.abs(move).max() < 1e-6:
            break
    return f, rot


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
        shown = _project(np.zeros(3), lens.k1, lens.size, f, rot, ways)
        agree = np.linalg.norm(shown - px, axis=1) < AGREE_PX * _scale(lens.size)
    count = int(agree.sum())
    if count < MIN_AGREE:
        return None
    # A scoreboard drawn on the picture never moves, and matches even when nothing else does.
    if math.sqrt(np.linalg.eigvalsh(np.cov(px[agree].T))[0]) < 0.03 * lens.size[0]:
        return None
    return View(t, lens, f, rot, True, anchor.view.err_ft), count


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
    px = _visible_floor(view.lens, view.f, view.rot)
    if not len(px):
        return math.inf
    here = _floor(view.lens, view.f, view.rot, px)
    total = 0.0
    for axis in range(4):
        d = np.zeros(4)
        d[axis] = angle
        moved = _floor(view.lens, view.f * math.exp(d[0]), _turned(d[1:], view.rot), px)
        total += float(np.nanmean(((moved - here) ** 2).sum(1)))
    return math.sqrt(total)


def _apart(a: View, b: View) -> float:
    """How differently two views look: the turn between them in picture widths, and the zoom."""
    turn = math.acos(min(1.0, max(-1.0, float(a.rot[2] @ b.rot[2]))))
    return turn * b.f / b.lens.size[0] + abs(math.log(a.f / b.f))


def follow(
    video: Path, marked: dict[float, View], people: People, start_s: float, end_s: float
) -> list[View]:
    """A view for every frame with start_s <= time < end_s, from the frames in `marked`.

    `people` gives the boxes at a frame's time, only for times in this stretch.
    """
    anchors: list[_Anchor] = []
    strengths = []
    for t, view in marked.items():
        shot = _marked_frame(video, t) if view.ok else None
        if shot:
            anchors.append(_anchor(view, shot[1]))
            paint = _line_check(view, shot[0])
            strengths.append(paint[1] if paint else 0.0)
    # How clearly this gym's lines show when the court is right.
    usual = float(np.median(strengths)) if strengths else 0.0
    times: list[float] = []
    found: list[View | None] = []
    checks: list[tuple[float, float]] = []  # time, feet the painted lines are off
    last: View | None = None
    tried = searched = checked = -math.inf
    lens = Lens(np.full(3, math.nan), 0.0, (0, 0))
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
            paint = _line_check(view, small) if usual >= MIN_PAINT else None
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
        reading = start.err_ft
        for i, (zoom, *turn), angle in zip(rows, smooth, unsure, strict=True):
            rot = _turned(np.array(turn), start.rot)
            view = View(times[i], start.lens, math.exp(zoom), rot, True, 0.0)
            own = found[i]
            reading = own.err_ft if own else reading
            # The worse of the checks before and after: a move may be anywhere between them.
            after = bisect_left(check_times, times[i])
            beside = [m for t, m in checks[max(after - 1, 0) : after + 1] if abs(t - times[i]) <= 2]
            slack = 0.0 if own else _aim_error(view, float(angle))
            view.err_ft = math.hypot(reading, max(beside, default=UNCHECKED_FT), slack)
            view.ok = view.err_ft <= OK_FT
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
        marks = {t: m for t, m in find_marks(video, list(spread), read).items() if t <= last_s}
        marked: dict[float, View] = {}
        if marks:
            _, marked = solve_marks(marks, out[at].lens.size, Court())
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
