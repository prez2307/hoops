"""Who is who. Astra's looks decide it; the local tracks only connect one look to the next.

The order: `chain` the requests, `pull` the tracks onto the players, take `sides` and `numbers`
from the same looks, `join` the players who left the picture and came back, then
`track.smooth` each finished path.

The rules for believing a number are ported from ClutchMetrics
(https://github.com/raghav1210gupta/ClutchMetrics, model/jersey_numbers.py, decide_numbers, MIT,
see THIRD_PARTY.md). Its split_swapped_tracks became the cutting in `pull`, by player id
instead of by number.
"""

import math
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from film.domain.types import Anchor, AnchorPoint, Position
from film.vision.camera import View
from film.vision.track import FILL_S, TOP_SPEED, Views, fill, floor_spot

GROUP = 4  # frames in one request
STEP_S = 1.5
CROWDED_STEP_S = 0.3
SAME_S = 0.02  # two looks this close in time are at one frame

# Shares of the picture's width. Astra's marks are off by about 11 px at 1708.
MARK = 11 / 1708
SAME_PLACE = 0.035

UNSURE = 0.5
MISSED = 0.5  # a tracked person Astra did not mark: weaker than a mark, as it can miss one
SWITCH = 0.75  # one sure look is enough to cut a track where a swap could happen, an unsure
# one is not
CLOSE_FT = 6.0  # tracks can only swap this near each other
BREAK_S = 0.15  # or where a track missed frames
SEVERAL = 3  # looks without a mark that make somebody not a player

FRAME_S = 1 / 15  # how often a player nobody tracks gets a position
LOST_FT = 4.0  # an unnamed piece this near a player's missing path is that player

SIDES = {"light": "home", "dark": "away"}
READS = 3  # agreeing reads needed without a roster
ROSTER_READS = 2
MARGIN = 2.0  # times the votes of the runner-up
SHARE = 0.4  # of all reads, so that a few lucky ones do not beat many off the roster


def anchor_times(
    start_s: float, end_s: float, crowded: list[tuple[float, float]]
) -> list[list[float]]:
    """When to ask Astra, start_s <= time < end_s. Each group begins with the last time of the
    one before."""
    times = []
    t = start_s
    while t < end_s:
        times.append(round(t, 3))
        if any(a <= t < b for a, b in crowded):
            t += CROWDED_STEP_S
        else:
            soon = min((a for a, _ in crowded if a > t), default=math.inf)
            t = max(t + CROWDED_STEP_S, min(t + STEP_S, soon))
    if len(times) < 2:
        return [times] if times else []
    return [times[i : i + GROUP] for i in range(0, len(times) - 1, GROUP - 1)]


# --- One set of ids


def _same_player(a: AnchorPoint, b: AnchorPoint, gate: float) -> float:
    """How unlike two marks on one picture are, in pixels; infinite when too far apart."""
    apart = math.dist(a.px, b.px)
    if apart > gate:
        return math.inf
    numbers = a.number and b.number and a.number != b.number
    return apart + gate / 2 * ((a.side != b.side) + bool(numbers))


def _pairs(cost: list[list[float]]) -> list[tuple[int, int]]:
    """The cheapest pairing, without the infinite ones."""
    if not cost or not cost[0]:
        return []
    table = np.array(cost)
    rows, columns = linear_sum_assignment(np.where(np.isinf(table), 1e6, table))
    return [
        (int(i), int(j)) for i, j in zip(rows, columns, strict=True) if np.isfinite(table[i, j])
    ]


def _agreed(a: Anchor, b: Anchor) -> Anchor:
    """Two readings of one picture, with the ids already the same. It stays one look."""
    other = {p.id: p for p in b.players}
    players = [
        replace(p, number=p.number or other[p.id].number) if p.id in other else p for p in a.players
    ]
    known = {p.id for p in a.players}
    holders = {h for h in (a.holder, b.holder) if h}
    return Anchor(
        a.t,
        players + [p for p in b.players if p.id not in known],
        a.ball or b.ball,
        holders.pop() if len(holders) == 1 else None,
    )


def chain(groups: list[list[Anchor]], width: int = 1920) -> list[Anchor]:
    """One set of ids across requests, matched on the frame each shares with the one before.

    `width` is the picture's, in the pixels of the marks. A player who is not found on the
    shared frame gets a new id; `pull` and `join` may still connect him.
    """
    out: list[Anchor] = []
    for n, group in enumerate(groups):
        looks = [
            # Were an id used twice in one frame, only one of the two can be right.
            replace(a, players=list({p.id: p for p in reversed(a.players)}.values())[::-1])
            for a in sorted(group, key=lambda a: a.t)
        ]
        names: dict[str, str] = {}
        shared = [(a, b) for a in out for b in looks if abs(a.t - b.t) <= SAME_S]
        for a, b in shared:
            gate = SAME_PLACE * width
            cost = [[_same_player(p, q, gate) for q in b.players] for p in a.players]
            for i, j in _pairs(cost):
                if a.players[i].id not in names.values():
                    names.setdefault(b.players[j].id, a.players[i].id)

        def name(raw: str, n: int = n, names: dict[str, str] = names) -> str:
            return names.get(raw, f"{n}:{raw}" if n else raw)

        for look in looks:
            renamed = replace(
                look,
                players=[replace(p, id=name(p.id)) for p in look.players],
                holder=name(look.holder) if look.holder else None,
            )
            same = next((i for i, a in enumerate(out) if abs(a.t - look.t) <= SAME_S), None)
            if same is None:
                out.append(renamed)
            else:
                out[same] = _agreed(out[same], renamed)
        out.sort(key=lambda a: a.t)
    return out


# --- Tracks onto players


@dataclass
class _Read:
    """What one look says about one track. name is None when Astra marked others, not him."""

    look: int
    t: float
    name: str | None
    weight: float


@dataclass
class _Piece:
    """The part of a track that is one person."""

    name: str | None
    points: list[Position]
    reads: list[_Read] = field(default_factory=list)


def _foot_at(points: list[Position], t: float) -> tuple[float, float] | None:
    """Where the track's feet are in the picture at t; None when it is not followed then."""
    after = bisect_left(points, t, key=lambda p: p.t)
    if after < len(points) and points[after].t == t:
        return points[after].img
    if not 0 < after < len(points):
        return None
    a, b = points[after - 1], points[after]
    if b.t - a.t > 2 * BREAK_S or not a.img or not b.img:
        return None
    share = (t - a.t) / (b.t - a.t)
    return a.img[0] + share * (b.img[0] - a.img[0]), a.img[1] + share * (b.img[1] - a.img[1])


def _read_looks(
    tracks: Mapping[int, list[Position]], looks: list[Anchor], width: int
) -> tuple[dict[int, list[_Read]], dict[tuple[int, str], int]]:
    """Every look's say on every track, and which track each mark fell on."""
    reads: dict[int, list[_Read]] = {track: [] for track in tracks}
    marked: dict[tuple[int, str], int] = {}
    for n, look in enumerate(looks):
        feet = {i: foot for i, points in tracks.items() if (foot := _foot_at(points, look.t))}
        here = list(feet)
        cost = [[math.dist(p.px, feet[i]) for i in here] for p in look.players]
        gate = SAME_PLACE * width
        found = _pairs([[c if c <= gate else math.inf for c in row] for row in cost])
        names = {}
        for i, j in found:
            point = look.players[i]
            others = [c for k, c in enumerate(cost[i]) if k != j]
            # Where two people stand closer than Astra can point, a mark says less.
            clear = min(others, default=math.inf) - cost[i][j] > MARK * width
            names[here[j]] = (point.id, 1.0 if point.sure and clear else UNSURE)
            marked[n, point.id] = here[j]
        for track in here:
            name, weight = names.get(track, (None, MISSED))
            reads[track].append(_Read(n, look.t, name, weight))
    return reads, marked


class _Swaps:
    """Where a track may have moved onto another person: close to another track, or at a gap."""

    def __init__(self, tracks: Mapping[int, list[Position]]) -> None:
        self.paths = {
            i: np.array([(p.t, p.x, p.y) for p in points]) for i, points in tracks.items()
        }

    def moment(
        self, track: int, start: float, end: float, first: Sequence[int] = ()
    ) -> float | None:
        """The likeliest time, trying the tracks in `first` before the others."""
        path = self.paths[track]
        path = path[(path[:, 0] >= start) & (path[:, 0] <= end)]
        if len(path) < 2:
            return (start + end) / 2
        for others in (first, [i for i in self.paths if i != track]):
            best = (CLOSE_FT, math.nan)
            for i in others:
                other = self.paths[i]
                t = path[(path[:, 0] >= other[0, 0]) & (path[:, 0] <= other[-1, 0])]
                if len(t):
                    x, y = (np.interp(t[:, 0], other[:, 0], other[:, k]) for k in (1, 2))
                    apart = np.hypot(t[:, 1] - x, t[:, 2] - y)
                    nearest = int(apart.argmin())
                    best = min(best, (float(apart[nearest]), float(t[nearest, 0])))
            if best[0] < CLOSE_FT:
                return best[1]
        gaps = np.diff(path[:, 0])
        widest = int(gaps.argmax())
        if gaps[widest] > BREAK_S:
            return float(path[widest, 0] + gaps[widest] / 2)
        return None


def _settle(track: int, reads: list[_Read], swaps: _Swaps) -> list[str | None]:
    """The cheapest story of who the track is at each look: going against a look costs its
    weight, changing person costs SWITCH, and only where a swap could happen."""
    names = list(dict.fromkeys(read.name for read in reads))
    if len(names) < 2:
        return [read.name for read in reads]
    cost = np.zeros(len(names))
    came = []
    for before, read in zip([None, *reads], reads):
        change = np.full((len(names), len(names)), math.inf)
        if before and swaps.moment(track, before.t, read.t) is not None:
            change[:] = SWITCH
        np.fill_diagonal(change, 0)
        paths = cost[:, None] + change
        came.append(paths.argmin(0))
        cost = paths.min(0) + [0 if name == read.name else read.weight for name in names]
    at = int(cost.argmin())
    story = []
    for back in reversed(came):
        story.append(names[at])
        at = int(back[at])
    return story[::-1]


def _stories(reads: dict[int, list[_Read]], swaps: _Swaps) -> dict[int, list[str | None]]:
    stories = {track: _settle(track, rs, swaps) for track, rs in reads.items()}
    # Astra can swap two ids where no swap was possible on the floor. When a longer track shows
    # that, the other player of that look takes the id that is left over.
    by_look = {(r.look, r.name): (track, r) for track, rs in reads.items() for r in rs if r.name}
    changed = set()
    for track, story in stories.items():
        for read, name in zip(reads[track], story, strict=True):
            other = by_look.get((read.look, name)) if name else None
            if not other or not read.name or read.name == name:
                continue
            if len(reads[other[0]]) < len(story):
                other[1].name = read.name
                changed.add(other[0])
    return stories | {track: _settle(track, reads[track], swaps) for track in changed}


def _cut(
    points: list[Position],
    reads: list[_Read],
    story: list[str | None],
    cuts: list[float],
) -> list[_Piece]:
    """The track in pieces of one person each. `cuts` has a time for every change."""
    names = [story[0], *(b for a, b in pairwise(story) if a != b)] if story else [None]
    edges = [-math.inf, *cuts, math.inf]
    pieces = []
    for name, (start, end) in zip(names, pairwise(edges), strict=True):
        mine = [p for p in points if start <= p.t < end]
        if mine:
            pieces.append(_Piece(name, mine, [r for r in reads if start <= r.t < end]))
    return pieces


def _merged(pieces: list[_Piece]) -> list[Position]:
    """One position at a time. Where two pieces claim a player, the one a look last put or
    next puts him on wins."""
    best: dict[float, tuple[float, Position]] = {}
    for piece in pieces:
        times = [r.t for r in piece.reads if r.name == piece.name]
        for point in piece.points:
            away = min((abs(point.t - t) for t in times), default=math.inf)
            if point.t not in best or away < best[point.t][0]:
                best[point.t] = (away, point)
    return [best[t][1] for t in sorted(best)]


def _marks(
    name: str,
    looks: list[Anchor],
    path: list[Position],
    owner: Mapping[int, str | None],
    views: Views,
) -> list[Position]:
    """Astra's own marks of a player at the looks where no track of his is there. `owner` has
    who the track under his mark turned out to be, by look."""
    out = []
    for n, look in enumerate(looks):
        after = bisect_left(path, look.t, key=lambda p: p.t)
        near = path[max(after - 1, 0) : after + 1]
        if any(abs(p.t - look.t) <= BREAK_S for p in near) or owner.get(n):
            continue
        for point in look.players:
            spot = floor_spot(views.at(look.t), point.px, MARK) if point.id == name else None
            if spot:
                (x, y), err = spot
                err = err if point.sure else 2 * err
                out.append(Position(look.t, 0, x, y, err, True, point.sure, point.px))
    return out


def _off(path: list[Position], piece: list[Position]) -> float:
    """Feet between a piece and the straight line across the gap of the path it falls in;
    infinite when it does not fit in one."""
    after = bisect_left(path, piece[0].t, key=lambda p: p.t)
    if not 0 < after < len(path) or path[after].t <= piece[-1].t:
        return math.inf
    a, b = path[after - 1], path[after]
    if a.t >= piece[0].t or b.t - a.t > FILL_S:
        return math.inf
    worst = 0.0
    for p in (piece[0], piece[-1]):
        share = (p.t - a.t) / (b.t - a.t)
        worst = max(worst, math.dist((p.x, p.y), _between(a, b, share)))
    return worst


def _between(a: Position, b: Position, share: float) -> tuple[float, float]:
    return a.x + share * (b.x - a.x), a.y + share * (b.y - a.y)


def _clock(tracks: Mapping[int, list[Position]], views: Sequence[View]) -> list[float]:
    """Times for guesses: those of the tracks, and frames of the video where there are none."""
    tracked = sorted({p.t for points in tracks.values() for p in points})
    out = list(tracked)
    last = -math.inf
    for view in views:
        after = bisect_left(tracked, view.t)
        near = tracked[max(after - 1, 0) : after + 1]
        # A hair early is fine, since frame times are rounded.
        if view.t - last > 0.9 * FRAME_S and all(abs(view.t - t) > 0.9 * FRAME_S for t in near):
            out.append(view.t)
            last = view.t
    return sorted(out)


def pull(
    tracks: Mapping[int, list[Position]], anchors: list[Anchor], views: Sequence[View]
) -> tuple[dict[int, list[Position]], dict[int, str]]:
    """One track per player Astra named, and who each one is.

    Tracks are cut where two people swapped and pieces of one player are put together. Where
    the detector missed a player, Astra's marks stand, with guesses between them. People Astra
    saw and did not mark at several looks are not players and are left out. Tracks that no
    look covers stay, without a name.
    """
    looks = sorted((a for a in anchors if a.players), key=lambda a: a.t)
    width = views[0].lens.size[0] if views else 0
    look_at = Views(views)
    tracks = {i: points for i, points in tracks.items() if points}
    swaps = _Swaps(tracks)
    reads, marked = _read_looks(tracks, looks, width)
    said = {(r.look, i): r.name for i, rs in reads.items() for r in rs}
    stories = _stories(reads, swaps)

    named: dict[str, list[_Piece]] = defaultdict(list)
    unnamed: list[_Piece] = []
    finally_: dict[tuple[int, int], str | None] = {}
    for track, points in tracks.items():
        story = stories[track]
        cuts = []
        for (a, old), (b, new) in pairwise(zip(reads[track], story, strict=True)):
            if old != new:
                # Best is the track that Astra had on the new person before or the old one after.
                first = [
                    i
                    for i in tracks
                    if i != track
                    and (
                        new and said.get((a.look, i)) == new or old and said.get((b.look, i)) == old
                    )
                ]
                moment = swaps.moment(track, a.t, b.t, first)
                # After the first look, so that each look stays with the person it was of.
                cuts.append(max(moment or (a.t + b.t) / 2, math.nextafter(a.t, math.inf)))
        for read, name in zip(reads[track], story, strict=True):
            finally_[read.look, track] = name
        for piece in _cut(points, reads[track], story, cuts):
            if piece.name:
                named[piece.name].append(piece)
            elif len(piece.reads) < SEVERAL:
                unnamed.append(piece)

    paths = {name: _merged(pieces) for name, pieces in named.items()}
    for name in dict.fromkeys(p.id for look in looks for p in look.players):
        path = paths.get(name, [])
        owner = {n: finally_[n, i] for (n, who), i in marked.items() if who == name}
        path = path + _marks(name, looks, path, owner, look_at)
        if path:
            paths[name] = sorted(path, key=lambda p: p.t)
    left = []
    for piece in sorted(unnamed, key=lambda piece: piece.points[0].t):
        fits = [name for name, path in paths.items() if _off(path, piece.points) <= LOST_FT]
        if len(fits) == 1 and not piece.reads:
            paths[fits[0]] = sorted(paths[fits[0]] + piece.points, key=lambda p: p.t)
        else:
            left.append(piece.points)

    clock = _clock(tracks, views)
    out: dict[int, list[Position]] = {}
    who: dict[int, str] = {}
    fresh = max(tracks, default=0) + 1
    for owner_name, path in [*paths.items(), *((None, points) for points in left)]:
        # A piece keeps the id of its track unless another piece already has it.
        old_id = next((p.track for p in path if p.track and p.track not in out), 0)
        track = old_id or fresh
        fresh += not old_id
        path = [replace(p, track=track) for p in path]
        out[track] = fill(path, clock, look_at)
        if owner_name:
            who[track] = owner_name
    return out, who


# --- Sides, numbers, and players who come back


def sides(anchors: list[Anchor]) -> dict[str, str]:
    """home for the lighter shirts and away for the darker; other when the looks are split."""
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for look in anchors:
        for p in look.players:
            side = SIDES.get(p.side, "other")
            votes[p.id][side] += 1 if p.sure else UNSURE  # type: ignore[assignment]
    out = {}
    for name, count in votes.items():
        (top, most), *rest = count.most_common()
        out[name] = top if not rest or most > rest[0][1] else "other"
    return out


def numbers(
    anchors: list[Anchor],
    sides: Mapping[str, str],
    roster: Mapping[str, set[str]] | None,
) -> dict[str, str | None]:
    """The jersey number of each player, None when the looks do not settle it.

    `roster` has the numbers of each side. A side that is not in it is read as if there were
    no roster.
    """
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for look in anchors:
        for p in look.players:
            count = votes[p.id]
            if p.number and p.number.isdecimal():
                count[p.number] += 1 if p.sure else UNSURE  # type: ignore[assignment]
    won: dict[str, tuple[str, float]] = {}
    for name, count in votes.items():
        listed = (roster or {}).get(sides.get(name, "other"))
        top = [(n, c) for n, c in count.most_common() if not listed or n in listed]
        if not top:
            continue
        number, most = top[0]
        second = top[1][1] if len(top) > 1 else 0
        enough = most >= (ROSTER_READS if listed else READS)
        if enough and most >= MARGIN * second and most >= SHARE * count.total():
            won[name] = (number, most)
    # Two players of one side in one picture cannot share a number: the one read more keeps it.
    beaten = set()
    for look in anchors:
        here = [p.id for p in look.players if p.id in won]
        for a in here:
            for b in here:
                same = won[a][0] == won[b][0] and sides.get(a) == sides.get(b)
                if a != b and same and won[a][1] <= won[b][1]:
                    beaten.add(a)
    return {name: won[name][0] if name in won and name not in beaten else None for name in votes}


def join(
    tracks: Mapping[int, list[Position]],
    sides: Mapping[int, str],
    numbers: Mapping[int, str | None],
) -> dict[int, int]:
    """Every track's id to the id of the player's first track. Sides and numbers are by track.

    Tracks are one player when side and number are known and the same, they are never there at
    the same time, and nobody had to run faster than TOP_SPEED. When more than one earlier
    player fits, they stay apart.
    """
    out = {track: track for track in tracks}
    ends: dict[tuple[str, str], dict[int, Position]] = defaultdict(dict)
    for track, points in sorted(tracks.items(), key=lambda item: item[1][0].t if item[1] else 0):
        side, number = sides.get(track), numbers.get(track)
        if not points or side not in ("home", "away") or not number:
            continue
        start = points[0]
        known = ends[side, number]
        fits = [first for first, end in known.items() if _reachable(end, start)]
        out[track] = fits[0] if len(fits) == 1 else track
        known[out[track]] = points[-1]
    return out


def _reachable(end: Position, start: Position) -> bool:
    apart = math.dist((end.x, end.y), (start.x, start.y)) - end.err_ft - start.err_ft
    return start.t > end.t and apart <= TOP_SPEED * (start.t - end.t)
