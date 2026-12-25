"""Where the camera stands and points, so pixels become court feet.

A tripod camera on the near sideline has one position for the whole game and only pans, tilts
and zooms. That position is solved from a few marked frames, then every other frame is matched
to the marked ones by its background (`follow.py`). Without `ok` a view gives no court position:
`to_floor` is (nan, nan) and `floor_error` is infinite.
"""

import math
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from film.domain.court import LANDMARKS, Court, landmarks

Floats = npt.NDArray[np.float64]
Marks = dict[str, tuple[float, float]]

# Pixel limits are for a picture 1920 wide and shrink with it.
FULL_WIDTH = 1920
READ_ERROR = 2.0  # px, how well a mark is read; also the soft-L1 scale
MAX_MISS = 8.0  # px, more than this and two readings disagree
OK_FT = 1.5  # a view further off than this is not ok

# Where a camera on the near side can stand: feet past the ends, from the sideline, and up.
STAND_LOW, STAND_HIGH = np.array([-30.0, 51.0, 4.0]), np.array([114.0, 160.0, 50.0])


@dataclass(eq=False)
class Lens:
    position: Floats  # feet
    k1: float  # radial bend, on (x/z, y/z)
    size: tuple[int, int]  # picture width and height; the optical centre is its middle
    court: Court = field(default_factory=Court)  # as solved: its board is 3.5 or 4 ft high


@dataclass(eq=False)
class View:
    """One frame's camera.

    `ok` promises that spare marks or the painted three-point line support this view, and that
    no paint speaks against it. `err_ft` is the typical floor error over the picture, about one
    standard deviation; the far corners are worse, which `floor_error` works out per pixel. An
    `err_ft` of 4 ft or more says only one of the two supports it, or that the floor could not
    be compared: treat positions from it as guesses.
    """

    t: float
    lens: Lens
    f: float  # pixels
    rot: Floats  # court to camera (right, down, ahead). Mirrors, as court y runs towards us
    ok: bool
    err_ft: float
    # How position, k1, log f and turn may be wrong together. Only its shape counts, as err_ft
    # has the size.
    spread: Floats | None = None
    paint: float = 0.0  # how strongly the painted lines stood out, for a judged marked frame

    @cached_property
    def usual_error(self) -> float:
        """Typical feet on the visible floor for errors as in `spread`, worked out once."""
        return typical(_error_at(self, visible_floor(self.lens, self.f, self.rot)))


# --- Pixels and court


def project(position: Floats, k1: float, size: tuple[int, int], f: Any, rot: Any, xyz: Any) -> Any:
    """Pixels of court points; nan behind the camera or where the lens model folds over."""
    at = np.einsum("...ij,...nj->...ni", rot, xyz - position)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        flat = at[..., :2] / at[..., 2:]
        far = (flat**2).sum(-1, keepdims=True)
        px = np.asarray(f)[..., None, None] * (1 + k1 * far) * flat + np.array(size) / 2
        return np.where((at[..., 2:] > 0.1) & (1 + 3 * k1 * far > 0), px, np.nan)


def pixel_rays(lens: Lens, f: Any, px: Any) -> Any:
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


def floor_points(lens: Lens, f: Any, rot: Any, px: Any, z: float = 0.0) -> Any:
    """Where the pixels' rays meet height z; nan at or above the horizon."""
    ways = np.einsum("...ji,...nj->...ni", rot, pixel_rays(lens, f, px))
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (z - lens.position[2]) / ways[..., 2:]
        return np.where(along > 0, lens.position[:2] + along * ways[..., :2], np.nan)


def to_pixel(view: View, xyz: tuple[float, float, float]) -> tuple[float, float]:
    """May be outside the picture. (nan, nan) for a point behind the camera."""
    lens = view.lens
    x, y = project(lens.position, lens.k1, lens.size, view.f, view.rot, np.array([xyz]))[0]
    return float(x), float(y)


def to_floor(view: View, px: tuple[float, float], z: float = 0.0) -> tuple[float, float]:
    """The court point at height z seen at a pixel.

    (nan, nan) at or above the horizon, and for a view that is not ok.
    """
    if not view.ok:
        return math.nan, math.nan
    x, y = floor_points(view.lens, view.f, view.rot, np.array([px], float), z)[0]
    return float(x), float(y)


_ROUND = np.array([(math.cos(a), math.sin(a)) for a in np.arange(8) * math.pi / 4])


def floor_error(view: View, px: tuple[float, float], pixel_error: float = 2.0) -> float:
    """Feet the floor point at a pixel may be off, about two standard deviations of the camera's.

    Joins the worst way to miss by pixel_error with the camera's own error at that pixel, which
    is larger than `err_ft` far away and near the picture's edges. Infinite when the view is not
    ok or when missing by that much reaches the horizon.
    """
    if not view.ok:
        return math.inf
    around = np.array(px) + np.vstack([[0, 0], _ROUND * pixel_error])
    spots = floor_points(view.lens, view.f, view.rot, around)
    if np.isnan(spots).any():
        return math.inf
    camera = view.err_ft
    if view.spread is not None:
        here = _error_at(view, np.array([px], float))[0]
        if 0 < view.usual_error < math.inf:
            camera *= here / view.usual_error
    return math.hypot(np.linalg.norm(spots[1:] - spots[0], axis=1).max(), 2 * camera)


def typical(errors: Floats) -> float:
    """Root mean square of what is known; infinite when nothing is."""
    known = errors[np.isfinite(errors)]
    return math.sqrt(float((known**2).mean())) if len(known) else math.inf


def _error_at(view: View, px: Floats) -> Floats:
    """Feet each pixel's floor point moves by for errors as in view.spread, which must be set."""
    assert view.spread is not None
    lens, f, rot = view.lens, view.f, view.rot
    here = floor_points(lens, f, rot, px)
    step = 1e-5
    bent = floor_points(replace(lens, k1=lens.k1 + step), f, rot, px)
    zoomed = floor_points(lens, f * math.exp(step), rot, px)
    turns = floor_points(lens, f, turned(np.eye(3) * step, rot), px)
    slope = np.zeros((len(px), 2, 8))  # pixel, axis, parameter
    slope[:, 0, 0] = slope[:, 1, 1] = 1.0  # a camera moved sideways moves the floor as much
    slope[..., 2] = (here - lens.position[:2]) / lens.position[2]
    slope[..., 3:] = np.stack([(one - here) / step for one in (bent, zoomed, *turns)], -1)
    return np.asarray(np.sqrt(np.einsum("nai,ij,naj->n", slope, view.spread, slope)))


# --- Solving the camera from marks


def px_scale(size: tuple[int, int]) -> float:
    return size[0] / FULL_WIDTH


def turned(by: Any, rot: Any) -> Any:
    """rot followed by small turns given as rotation vectors."""
    angle = np.linalg.norm(by, axis=-1)[..., None, None] + 1e-12
    x, y, z = np.moveaxis(by, -1, 0)
    o = np.zeros_like(x)
    k = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*by.shape[:-1], 3, 3) / angle
    return (np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k) @ rot


def best_turn(rays: Any, ways: Any) -> Any:
    """Kabsch: the mirroring turn that best carries court directions onto camera rays."""
    u, _, vt = np.linalg.svd(np.einsum("...ni,...nj->...ij", rays, ways))
    u[..., 2] *= -np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def unit(v: Any) -> Any:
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
    soft = READ_ERROR * px_scale(size)

    # From a fixed stand, each focal length has one best turn, so no local minimum is missed.
    start = Lens(_STANDS[0], 0.0, size)
    totals = np.zeros(len(_STANDS))
    zooms, turns = [], []
    f = _ZOOMS * size[0]
    for px, xyz in zip(seen, world, strict=True):
        rays = unit(pixel_rays(start, f, px))[None]
        ways = unit(xyz - _STANDS[:, None])[:, None]
        rot = best_turn(*np.broadcast_arrays(rays, ways))
        off = project(_STANDS[:, None, None], 0.0, size, f, rot, xyz[None, None]) - px
        square = np.nan_to_num((off**2).sum(-1), nan=1e12) / soft**2
        # Capped, so that a wrong frame does not choose the stand for the others.
        cost = np.minimum(np.sqrt(1 + square) - 1, 100).mean(-1)
        best = cost.argmin(1)
        totals += cost.min(1)
        zooms.append(f[best])
        turns.append(rot[np.arange(len(_STANDS)), best])

    tried = []
    for stand in np.argsort(totals)[:4]:
        p0 = np.zeros(4 + 4 * len(seen))
        p0[:3] = _STANDS[stand]
        p0[4::4] = np.log([zoom[stand] for zoom in zooms])
        tried.append(_refine(seen, world, size, p0, np.array([turn[stand] for turn in turns])))
        if tried[-1].cost < 0.5 * soft**2 * sum(map(len, seen)):
            break  # as good as the reading itself, no better start to look for
    return min(tried, key=lambda one: one.cost)


def _refine(
    seen: list[Floats], world: list[Floats], size: tuple[int, int], p0: Floats, rot0: Floats
) -> _Fit:
    """The best fit near a start: position, k1, then log f and a turn away from rot0 per frame."""
    soft = READ_ERROR * px_scale(size)
    count = len(seen)
    who = np.repeat(np.arange(count), [len(px) for px in seen])  # the frame of each mark
    marks, places = np.concatenate(seen), np.concatenate(world)
    # k1 is rarely beyond this (2% at the edge of a wide picture); it stops a few marks from
    # inventing a strong bend.
    weak = 0.05

    def misses(p: Floats) -> Floats:
        """Pixels each mark is off, then the hold on k1."""
        f, rot = np.exp(p[4::4]), turned(p[4:].reshape(count, 4)[:, 1:], rot0)
        px = project(p[:3], p[3], size, f[who], rot[who], places[:, None])[:, 0]
        return np.append(np.nan_to_num(px - marks, nan=1e4), p[3] / weak * soft)

    def slopes(p: Floats) -> Floats:
        # A frame's own four numbers move only its own marks, so all frames share one step.
        here, step, rows = misses(p), 1e-6, np.repeat(who, 2)
        out = np.zeros((len(here), len(p)))
        for i in range(8):
            d = np.zeros(len(p))
            d[i if i < 4 else slice(i, None, 4)] = step
            change = (misses(p + d) - here) / step
            if i < 4:
                out[:, i] = change
            else:
                out[np.arange(len(rows)), 4 * rows + i] = change[:-1]
        return out

    low, high = np.full(len(p0), -np.inf), np.full(len(p0), np.inf)
    low[:3], high[:3] = STAND_LOW, STAND_HIGH
    low[3], high[3] = -0.4, 0.4
    got = least_squares(
        misses,
        np.clip(p0, low + 1e-6, high - 1e-6),
        slopes,
        bounds=(low, high),
        loss="soft_l1",
        f_scale=soft,
        x_scale="jac",
        max_nfev=60,
    )
    p, cost = got.x, float(got.cost)
    each = np.linalg.norm(misses(p)[:-1].reshape(-1, 2), axis=1)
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
        turned(p[4:].reshape(count, 4)[:, 1:], rot0),
        np.split(each, np.cumsum([len(px) for px in seen])[:-1]),
        cov,
    )


def visible_floor(lens: Lens, f: float, rot: Floats) -> Floats:
    """Pixels of the part of the court floor inside the picture."""
    x, y = np.meshgrid(
        np.linspace(2, lens.court.length - 2, 15), np.linspace(2, lens.court.width - 2, 9)
    )
    grid = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    px = project(lens.position, lens.k1, lens.size, f, rot, grid)
    inside = np.all((px >= 0) & (px < lens.size), axis=1)
    return np.asarray(px[inside])


_SAME = {f"{end}_ft_circle_top": f"{end}_arc_top" for end in ("left", "right")}


def clean_marks(marks: Marks, size: tuple[int, int]) -> Marks:
    """Known names inside the picture, with the two names of one point made one."""
    spots: dict[str, list[tuple[float, float]]] = {}
    for name, (x, y) in marks.items():
        if name in LANDMARKS and 0 <= x <= size[0] and 0 <= y <= size[1]:  # False for nan
            spots.setdefault(_SAME.get(name, name), []).append((x, y))
    out: Marks = {}
    for name, both in spots.items():
        # Read twice and far apart, one of them is wrong and nothing says which.
        if math.dist(both[0], both[-1]) <= MAX_MISS * px_scale(size):
            out[name] = (sum(p[0] for p in both) / len(both), sum(p[1] for p in both) / len(both))
    return out


def _left_out(names: set[str]) -> list[set[str]]:
    """Every mark, and every set of floor marks on one painted line."""
    lines: dict[tuple[int, float], set[str]] = {}
    for name in names:
        if LANDMARKS[name][2] == 0:
            for axis in (0, 1):
                lines.setdefault((axis, LANDMARKS[name][axis]), set()).add(name)
    return [{name} for name in sorted(names)] + [line for line in lines.values() if len(line) > 1]


def _reliance(fit: _Fit, use: list[Marks]) -> Floats:
    """For each frame, how far its floor moves, in feet, without the mark or line it needs most.

    Marks that all have to be right for the court to be right cannot vouch for each other: a
    volleyball line read as the free-throw line fits perfectly.
    """
    where, size = landmarks(fit.lens.court), fit.lens.size
    worst = np.zeros(len(use))
    floors = [visible_floor(fit.lens, f, rot) for f, rot in zip(fit.f, fit.rot, strict=True)]
    for group in _left_out({name for marks in use for name in marks}):
        rest = [{n: px for n, px in marks.items() if n not in group} for marks in use]
        kept = [i for i, marks in enumerate(rest) if len(marks) >= 3]
        for i in set(range(len(use))) - set(kept):
            worst[i] = math.inf
        if 2 * sum(len(rest[i]) for i in kept) < 4 + 4 * len(kept):
            return np.full(len(use), math.inf)
        start = np.zeros(4 + 4 * len(kept))
        start[:4], start[4::4] = [*fit.lens.position, fit.lens.k1], np.log(fit.f[kept])
        other = _refine(
            [np.array(list(rest[i].values())) for i in kept],
            [np.array([where[n] for n in rest[i]]) for i in kept],
            size,
            start,
            fit.rot[kept],
        )
        for k, i in enumerate(kept):
            before = floor_points(fit.lens, fit.f[i], fit.rot[i], floors[i])
            after = floor_points(other.lens, other.f[k], other.rot[k], floors[i])
            worst[i] = max(worst[i], typical(np.linalg.norm(after - before, axis=1)))
    return worst


def solve_marks(
    marks: dict[float, Marks], size: tuple[int, int], court: Court
) -> tuple[Lens, dict[float, View]]:
    """The camera's place, and a view for every marked frame.

    A view is ok when the marks alone prove it: hoop and floor both read, and no single mark or
    painted line that everything rests on. A solved view that is not ok still has its focal
    length, and `judge` accepts it as a guess if the paint agrees. Frames left out have nan.
    """
    limit = MAX_MISS * px_scale(size)
    nowhere = Lens(np.full(3, math.nan), 0.0, size, court)
    views = {t: View(t, nowhere, math.nan, np.eye(3), False, math.inf) for t in marks}
    use = {t: clean_marks(found, size) for t, found in marks.items()}
    # Both backboards the rules allow; which one a gym has shows in the fit.
    boards = [court, replace(court, board_bottom=9.0, board_height=4.0)]
    while use := {t: found for t, found in use.items() if len(found) >= 4}:
        times = list(use)
        if 2 * sum(map(len, use.values())) < 4 + 4 * len(use):
            break
        # The hoop says little about the floor's far end, and a solve that has thrown out most
        # of its floor marks as wrong has nothing left to stand on.
        if sum(LANDMARKS[name][2] == 0 for name in set().union(*use.values())) < 3:
            break
        seen = [np.array(list(use[t].values())) for t in times]
        fits = []
        for board in boards:
            where = landmarks(board)
            fits.append(_fit(seen, [np.array([where[n] for n in use[t]]) for t in times], size))
            fits[-1].lens.court = board
        fit = min(fits, key=lambda one: one.cost)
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
        names = {name for found in use.values() for name in found}
        hoop = any(LANDMARKS[name][2] > 0 for name in names)
        needs = _reliance(fit, list(use.values()))
        for i, t in enumerate(times):
            which = [0, 1, 2, 3, *range(4 + 4 * i, 8 + 4 * i)]
            view = replace(views[t], f=float(fit.f[i]), rot=fit.rot[i], lens=fit.lens)
            view.spread = fit.cov[np.ix_(which, which)]
            view.err_ft = view.usual_error if np.isfinite(fit.cov).all() else math.inf
            view.ok = hoop and max(view.err_ft, float(needs[i])) <= OK_FT
            views[t] = view
        return fit.lens, {t: replace(view, lens=fit.lens) for t, view in views.items()}
    return nowhere, views
