"""Which team each track is on, from how light its shirts are. For the quick drawings, which are
made before Astra has looked at anybody.

Nobody is guessed at: a track that is not clearly one or the other is left out.
"""

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import median
from typing import cast

import cv2
import numpy as np

from film.domain.court import Court
from film.domain.types import Box, Position, Side
from film.vision.looks import SIDES
from film.vision.video import Image, peeks

EVERY_S = 0.33  # between the frames that are looked at
# The shirt, as shares of a player's box from its top left corner: below the head, above the
# shorts, and inside the arms.
LEFT, RIGHT, TOP, BOTTOM = 0.3, 0.7, 0.2, 0.45
# Grey levels between a typical light and a typical dark shirt. With less, it is not known which
# is which. Tune it on real footage.
APART = 50.0
CLEAR = 0.3  # share of that difference a track may be off its own team's typical shirt
AGREE = 0.75  # share of a track's looks that must say the same: less, and it may be two people
LOOKS = 2  # fewer say nothing
FOOT_PX = 1.0  # a track's foot is the bottom of the box it came from, but for rounding


def shirt_sides(
    video: Path,
    spans: Iterable[tuple[float, float]],
    boxes: Mapping[float, list[Box]],
    people: Mapping[int, list[Position]],
) -> dict[int, Side]:
    """home for light shirts and away for dark. Tracks that are not in it are a referee, stand off
    the court, or cannot be told."""
    feet = {i: {p.t: p.img for p in path if p.img} for i, path in people.items() if _on_court(path)}
    shades: dict[int, list[float]] = defaultdict(list)
    whistles: dict[int, int] = defaultdict(int)
    for a, b in spans:
        wanted = _spread(sorted(t for t in boxes if a <= t < b))
        for t, picture in peeks(video, a, b):
            if t not in wanted:
                continue
            image = picture()
            for i, path in feet.items():
                box = _box(boxes[t], path[t]) if t in path else None
                if box is None:
                    continue
                whistles[i] += box.kind == "referee"
                shade = _shade(image, box)
                if shade is not None:
                    shades[i].append(shade)
    return _teams({i: s for i, s in shades.items() if 2 * whistles[i] < len(s)})


def _spread(times: list[float]) -> set[float]:
    """Some of the times, about EVERY_S apart."""
    out: set[float] = set()
    at = 0
    while at < len(times):
        out.add(times[at])
        at = bisect_left(times, times[at] + EVERY_S, at + 1)
    return out


def _on_court(path: list[Position]) -> bool:
    court = Court()
    inside = sum(0 <= p.x <= court.length and 0 <= p.y <= court.width for p in path)
    return 2 * inside > len(path)


def _box(boxes: list[Box], foot: tuple[float, float]) -> Box | None:
    """The box this foot is the bottom of."""

    def off(box: Box) -> float:
        return math.dist(((box.x1 + box.x2) / 2, box.y2), foot)

    near = min((b for b in boxes if b.kind in ("player", "referee")), key=off, default=None)
    return near if near and off(near) <= FOOT_PX else None


def _shade(image: Image, box: Box) -> float | None:
    """How light the shirt is, 0 to 255. The median, so a number on it does not count."""
    wide, tall = box.x2 - box.x1, box.y2 - box.y1
    x1, x2 = (max(0, round(box.x1 + share * wide)) for share in (LEFT, RIGHT))
    y1, y2 = (max(0, round(box.y1 + share * tall)) for share in (TOP, BOTTOM))
    shirt = image[y1:y2, x1:x2]
    return float(np.median(cv2.cvtColor(shirt, cv2.COLOR_BGR2GRAY))) if shirt.size else None


def _teams(shades: Mapping[int, list[float]]) -> dict[int, Side]:
    typical = {i: median(looks) for i, looks in shades.items() if len(looks) >= LOOKS}
    # Each look counts, so that a person seen for a moment does not decide what a team looks like.
    every = np.sort([typical[i] for i in typical for _ in shades[i]])
    if len(every) < 2 or every[0] == every[-1]:
        return {}
    # The cut that leaves the least spread on both sides of it.
    cuts = [k for k in range(1, len(every)) if every[k] > every[k - 1]]
    cut = min(cuts, key=lambda k: every[:k].var() * k + every[k:].var() * (len(every) - k))
    dark, light = float(np.median(every[:cut])), float(np.median(every[cut:]))
    if light - dark < APART:
        return {}
    middle = (dark + light) / 2
    out: dict[int, Side] = {}
    for i, shade in typical.items():
        is_light = shade > middle
        near = abs(shade - (light if is_light else dark)) <= CLEAR * (light - dark)
        beyond = shade > light or shade < dark
        same = sum((look > middle) == is_light for look in shades[i])
        if (near or beyond) and same >= AGREE * len(shades[i]):
            out[i] = cast(Side, SIDES["light" if is_light else "dark"])
    return out
