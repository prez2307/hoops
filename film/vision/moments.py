"""When to ask Astra who is who.

A player keeps his name for as long as his path is followed, so what matters is not how often
Astra looks but that every path is looked at while the player stands free of the others. The
moments that show the most such paths come first; one that would add little is not worth asking.
"""

import math
from collections.abc import Mapping, Sequence

from film.domain.types import Position
from film.vision.identity import foot_at

GROUP = 8  # frames in one request
EVERY_S = 0.25  # how far apart the moments to choose from are
READS = 2  # looks a path should get, as one can be a misread
APART_S = 0.5  # two looks at a path nearer than this see the same
SHORT_S = 1.0  # a shorter path is not worth a look
LONG_S = 8.0  # the longest part of a path that these looks are enough for
WORTH_S = 6.0  # seconds of paths a look must add. From about 9 on, players lose their names
FREE = 45 / 1920  # of the picture's width: nobody else's feet this near


def look_times(
    paths: Mapping[int, Sequence[Position]], start_s: float, end_s: float, width: int
) -> list[float]:
    """The moments to ask about, start_s <= time < end_s."""
    count = math.ceil((end_s - start_s) / EVERY_S - 1e-6)
    return choose(paths, [round(start_s + i * EVERY_S, 3) for i in range(count)], width)


def choose(
    paths: Mapping[int, Sequence[Position]], times: Sequence[float], width: int
) -> list[float]:
    if not times:
        return []
    inside = {
        i: [p for p in path if times[0] <= p.t <= times[-1] + EVERY_S] for i, path in paths.items()
    }
    parts = {i: _parts(path) for i, path in inside.items()}
    worth = {(i, n): b - a for i, spans in parts.items() for n, (a, b) in enumerate(spans)}
    shows = {
        t: {
            (i, n)
            for i in _free(inside, t, width)
            for n, (a, b) in enumerate(parts[i])
            if a <= t < b
        }
        for t in times
    }
    looks: dict[tuple[int, int], list[float]] = {part: [] for part in worth}

    def adds(t: float) -> tuple[float, float]:
        new = [
            worth[part]
            for part in shows[t]
            if len(looks[part]) < READS and all(abs(t - u) >= APART_S for u in looks[part])
        ]
        # Of moments that add as much, the one farthest from the looks there are.
        return sum(new), min((abs(t - u) for u in out), default=0.0)

    out: list[float] = []
    while len(out) < len(times):
        best = max((t for t in times if t not in out), key=adds)
        if out and adds(best)[0] < WORTH_S:
            break
        out.append(best)
        for part in shows[best]:
            looks[part].append(best)
    return sorted(out)


def _parts(path: list[Position]) -> list[tuple[float, float]]:
    """A long path in even parts, which each need their looks: it may pass to somebody else."""
    length = path[-1].t - path[0].t if path else 0.0
    if length < SHORT_S:
        return []
    count = math.ceil(length / LONG_S)
    return [
        (path[0].t + length * n / count, path[0].t + length * (n + 1) / count) for n in range(count)
    ]


def _free(paths: Mapping[int, list[Position]], t: float, width: int) -> set[int]:
    feet = {i: foot for i, path in paths.items() if (foot := foot_at(path, t))}
    return {
        i
        for i, foot in feet.items()
        if all(i == j or math.dist(foot, other) > FREE * width for j, other in feet.items())
    }


def grouped(times: Sequence[float]) -> list[list[float]]:
    """Requests of up to GROUP moments. Each begins with the last moment of the one before, which
    says who is who from one to the next."""
    if len(times) < 2:
        return [list(times)] if times else []
    return [list(times[i : i + GROUP]) for i in range(0, len(times) - 1, GROUP - 1)]
