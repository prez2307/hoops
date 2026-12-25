"""The painted court: whether the lines on the floor are where a view draws them."""

import math
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from film.domain.court import Court, landmarks, rim
from film.vision.camera import (
    MAX_MISS,
    Floats,
    Marks,
    View,
    floor_points,
    project,
    px_scale,
    to_pixel,
    visible_floor,
)
from film.vision.video import Image

CHECK_FT = 3.0  # how far around a line its paint is looked for
LINE_LEVEL = 4.0  # grey levels a painted line stands out from the floor beside it
ARC_FT = 0.5  # paint this near to where the three-point line is drawn is taken to be it
ARC_SHARE = 0.6  # share of the three-point line that must be there, over the marked frames
COLLEGE_THREE = 22.15  # feet


# (axis, at, start, end): axis 0 is a line across the court at x = at, axis 1 along it at y = at.
def _court_lines(court: Court) -> list[tuple[int, float, float, float]]:
    lane = (court.width - court.lane) / 2, (court.width + court.lane) / 2
    out = [(1, 0.0, 0.0, court.length), (1, court.width, 0.0, court.length)]
    out.append((0, court.length / 2, 0.0, court.width))
    for base, ft in ((0.0, court.ft_line), (court.length, court.length - court.ft_line)):
        out += [(0, base, 0.0, court.width), (0, ft, *lane)]
        out += [(1, y, min(base, ft), max(base, ft)) for y in lane]
    return out


def _rises(
    view: View, gray: Image, spots: Floats, ways: Floats, offs: Floats
) -> tuple[npt.NDArray[np.bool_], Any, list[Floats]]:
    """How far light and dark paint stand out at some offsets across a line on the floor.

    `spots` are floor points on the line and `ways` the direction across it at each. Returns
    which spots can be judged, their pixels, and the grey levels for those spots only.
    """
    lens = view.lens
    size = np.array([gray.shape[1], gray.shape[0]])
    shrink = size[0] / lens.size[0]

    def pixels(at: Any) -> Any:
        flat = spots[:, None] + at[..., None] * ways[:, None]
        xyz = np.concatenate([flat, np.zeros_like(flat[..., :1])], -1)
        px = project(lens.position, lens.k1, lens.size, view.f, view.rot, xyz) * shrink
        return np.nan_to_num(px, nan=-1e6)

    middle = pixels(np.tile([0.0, 0.5], (len(spots), 1)))
    # Paint stands out from the floor on both sides of it: 3 in away, or 1.5 pixels when it is
    # so far that 3 in is less.
    foot = 2 * np.linalg.norm(middle[:, 1] - middle[:, 0], axis=1)
    beside = np.maximum(0.25, 1.5 / np.maximum(foot, 1e-6))[:, None]
    here = middle[:, 0]
    seen = np.all((here >= 2) & (here < size - 2), axis=1) & (beside[:, 0] <= 1)
    if not seen.any():
        return seen, here[seen], []

    def light(at: Any) -> Any:
        px = pixels(at)[seen].astype(np.float32)
        return cv2.remap(gray, px[..., 0], px[..., 1], cv2.INTER_LINEAR).astype(np.float64)

    at = np.tile(offs, (len(spots), 1))
    line = light(at)
    left, right = line - light(at - beside), line - light(at + beside)
    return seen, here[seen], [np.minimum(left, right), np.minimum(-left, -right)]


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
    tries = round(reach / _LINE_STEP)
    out = []
    for axis, at, start, end in _court_lines(view.lens.court):
        along = np.linspace(start, end, round((end - start) * 3))
        spots, ways = np.zeros((len(along), 2)), np.zeros((len(along), 2))
        spots[:, axis], spots[:, 1 - axis], ways[:, axis] = at, along, 1.0
        offs = np.arange(-tries, tries + 1.0) * _LINE_STEP
        seen, px, rises = _rises(view, gray, spots, ways, offs)
        along = along[seen]
        if len(along) < 12 or np.linalg.norm(px[-1] - px[0]) < 0.04 * gray.shape[1]:
            continue
        # Its two ends may be off by different amounts, and people may stand on part of it.
        share = (along - along[0]) / (along[-1] - along[0])
        ends = np.arange(0, 2 * tries + 1, 2)  # 0.1 ft apart
        a, b = np.meshgrid(ends, ends, indexing="ij")
        which = np.rint(a[..., None] * (1 - share) + b[..., None] * share).astype(int)
        scores = [np.clip(rise, 0, 25)[np.arange(len(along)), which].mean(-1) for rise in rises]
        score = max(scores, key=lambda one: float(one.max()))
        usual = float(np.median(score))
        clear = bool(score.max() > max(LINE_LEVEL, 2 * usual))
        out.append(_Line(axis, at, along[0], along[-1], offs[ends], score, clear))
    return out


def to_crossings(marks: Marks, view: View, gray: Image) -> Marks:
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


def line_check(view: View, gray: Image) -> tuple[float, float] | None:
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


def _arc_share(view: View, gray: Image, reach: float) -> float | None:
    """The share of the three-point line with paint within reach; None if too little is in view."""
    offs = np.arange(-round(CHECK_FT * 10), round(CHECK_FT * 10) + 1) / 10
    seen, _, rises = _rises(view, gray, *_three_point_lines(view.lens.court), offs)
    if seen.sum() < 20:
        return None
    shares = []
    for rise in rises:
        clear = rise > max(LINE_LEVEL, 2 * float(np.median(np.clip(rise, 0, None))))
        shares.append(float(clear[:, np.abs(offs) <= reach].any(1).mean()))
    return max(shares)


def arc_agrees(seen: list[tuple[View, Image]]) -> bool | None:
    """Whether the painted three-point line is where one solve draws it, over all its frames.

    No mark but its top is ever read, so it is a second opinion. A wrong court has single frames
    that pass by luck, so they are judged together. None when no line is found, which includes a
    floor with only a college line.
    """

    def there(reach: float, three: float | None = None) -> bool:
        shares = []
        for view, gray in seen:
            if three:
                court = replace(view.lens.court, three=three)
                view = replace(view, lens=replace(view.lens, court=court))
            shares.append(_arc_share(view, gray, reach))
        known = [share for share in shares if share is not None]
        return bool(known) and float(np.mean(known)) >= ARC_SHARE

    if there(ARC_FT):
        return True
    return False if there(CHECK_FT) and not there(ARC_FT, COLLEGE_THREE) else None
