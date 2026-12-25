"""Who is who. Astra's looks decide it; the local tracks only connect one look to the next.

The order: `chain` the requests, `pull` the tracks onto the players, take `sides` and `numbers`
from the looks that `pull` returns, `join` the players who left the picture and came back, then
`track.smooth` each finished path.

Two things say that somebody is still the same person after he passed close to others: the local
track, and Astra's id. Either can move to the wrong person there. A number Astra reads counts for
more than its id, and where nothing settles it the player gets a new id: a missing name is better
than a wrong one, and `join` can still put the pieces together by number.

The rules for believing a number are ported from ClutchMetrics
(https://github.com/raghav1210gupta/ClutchMetrics, model/jersey_numbers.py, decide_numbers, MIT,
see THIRD_PARTY.md). Its split_swapped_tracks became the cutting in `pull`.
"""

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain as flat
from itertools import combinations, pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from film.domain.types import Anchor, AnchorPoint, Position
from film.vision.camera import View
from film.vision.track import TOP_SPEED, Floats, Point, Views, fill, floor_spot

GROUP = 4  # frames in one request
STEP_S = 1.5
CROWDED_STEP_S = 0.3
SAME_S = 0.02  # two looks this close in time are at one frame

# Shares of the picture's width. Astra's marks are off by about 11 px at 1708.
MARK = 11 / 1708
SAME_PLACE = 0.035

# How unlikely things are when two marks on one picture are compared, as log odds.
NEW_PLAYER = 9.0
OTHER_SIDE = 6.0
OTHER_NUMBER = 3.0  # for each read, up to two
CLEARLY = 5.0

UNSURE = 0.5
CLOSE_FT = 6.0  # tracks and ids can only change person this near somebody else
BREAK_S = 0.15  # or a track where it missed frames
OVERLAP_S = 0.3  # two tracks of one person may overlap this long
BLIP_S = 3.0
SETTLED = 2.0  # what must speak for two stretches being one person: track, id, number reads
SEVERAL, SEVERAL_S = 3, 3.0  # looks, and their spread, without a mark that make him no player

FRAME_S = 1 / 15  # how often a player nobody tracks gets a position

SIDES = {"light": "home", "dark": "away"}
READS = 5  # agreeing reads needed without a roster, since Astra repeats a misread
ROSTER_READS = 3
MARGIN = 2.0  # times the votes of the runner-up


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


# --- Votes


def _votes(points: Iterable[AnchorPoint], what: str) -> dict[str, float]:
    """Astra's reads of a side or a number; an unsure one counts half."""
    votes: dict[str, float] = defaultdict(float)
    for p in points:
        value = getattr(p, what)
        if value and (what == "side" or value.isdecimal()):
            votes[value] += 1 if p.sure else UNSURE
    return votes


def _winner(votes: Mapping[str, float]) -> tuple[str, float] | None:
    """What was read MARGIN times as often as anything else, and how often."""
    ranked = sorted(votes.items(), key=lambda item: -item[1])
    if not ranked or (len(ranked) > 1 and ranked[0][1] < MARGIN * ranked[1][1]):
        return None
    return ranked[0]


# --- One set of ids


def _pairs(cost: list[list[float]]) -> list[tuple[int, int]]:
    """The cheapest pairing, without the infinite ones."""
    if not cost or not cost[0]:
        return []
    table = np.array(cost)
    rows, columns = linear_sum_assignment(np.where(np.isinf(table), 1e6, table))
    return [
        (int(i), int(j)) for i, j in zip(rows, columns, strict=True) if np.isfinite(table[i, j])
    ]


def _clear_pairs(cost: list[list[float]]) -> list[tuple[int, int]]:
    """The likeliest pairing of two readings of one picture, only where every pairing without
    that pair is clearly less likely. Anybody may also be new."""
    if not cost or not cost[0]:
        return []
    a, b = len(cost), len(cost[0])
    table = np.full((a + b, a + b), 1e6)
    table[:a, :b] = cost
    table[range(a), range(b, a + b)] = NEW_PLAYER / 2
    table[range(a, a + b), range(b)] = NEW_PLAYER / 2
    table[a:, b:] = 0
    rows, columns = linear_sum_assignment(table)
    best = table[rows, columns].sum()
    out = []
    for i, j in zip(rows, columns, strict=True):
        if i < a and j < b:
            without = table.copy()
            without[i, j] = 1e6
            if without[linear_sum_assignment(without)].sum() - best >= CLEARLY:
                out.append((int(i), int(j)))
    return out


def _same_ids(before: list[Anchor], group: list[Anchor], width: int) -> dict[str, str]:
    """The ids of `group` that are clearly somebody of `before`, by the frames they share."""

    def reads(looks: list[Anchor], name: str, what: str) -> tuple[str, float] | None:
        return _winner(_votes((p for a in looks for p in a.players if p.id == name), what))

    def unlike(p: AnchorPoint, q: AnchorPoint) -> float:
        # Both marks are off, each by MARK.
        cost = (math.dist(p.px, q.px) / (MARK * width)) ** 2 / 2
        one, two = reads(before, p.id, "side"), reads(group, q.id, "side")
        if one and two and one[0] != two[0]:
            cost += OTHER_SIDE
        one, two = reads(before, p.id, "number"), reads(group, q.id, "number")
        if one and two:
            weight = OTHER_NUMBER * min(one[1], two[1], 2)
            cost += -weight if one[0] == two[0] else weight
        return cost

    names: dict[str, str] = {}
    for a in before:
        for b in group:
            if abs(a.t - b.t) <= SAME_S:
                cost = [[unlike(p, q) for q in b.players] for p in a.players]
                for i, j in _clear_pairs(cost):
                    if a.players[i].id not in names.values():
                        names.setdefault(b.players[j].id, a.players[i].id)
    return names


def _agreed(a: Anchor, b: Anchor, width: int) -> Anchor:
    """Two readings of one picture, with the ids already the same. It stays one look."""
    other = {p.id: p for p in b.players}
    players = [
        replace(p, number=p.number or other[p.id].number) if p.id in other else p for p in a.players
    ]
    known = {p.id for p in a.players}
    # Somebody new who stands where a player was already marked is most likely that player.
    apart = SAME_PLACE * width
    players += [
        p
        for p in b.players
        if p.id not in known
        and all(q.id in other or math.dist(p.px, q.px) > apart for q in a.players)
    ]
    here = {p.id for p in players}
    holders = {h for h in (a.holder, b.holder) if h in here}
    holder = holders.pop() if len(holders) == 1 and b.holder in (None, *here) else None
    return Anchor(a.t, players, a.ball or b.ball, holder)


def chain(groups: list[list[Anchor]], width: int = 1920) -> list[Anchor]:
    """One set of ids across requests, matched on the frame each shares with the one before.

    `width` is the picture's, in the pixels of the marks. Who is not clearly the same player
    gets a new id: `pull` and `join` can still connect him, but nothing undoes a wrong match.
    """
    out: list[Anchor] = []
    for n, group in enumerate(groups):
        looks = [
            # Were an id used twice in one frame, only one of the two can be right.
            replace(a, players=list({p.id: p for p in reversed(a.players)}.values())[::-1])
            for a in sorted(group, key=lambda a: a.t)
        ]
        same = _same_ids(out, looks, width)
        ids = {p.id for a in looks for p in a.players} | {a.holder for a in looks if a.holder}
        names = {i: same.get(i, f"{n}:{i}" if n else i) for i in ids}
        for look in looks:
            renamed = replace(
                look,
                players=[replace(p, id=names[p.id]) for p in look.players],
                holder=names[look.holder] if look.holder else None,
            )
            old = next((i for i, a in enumerate(out) if abs(a.t - look.t) <= SAME_S), None)
            if old is None:
                out.append(renamed)
            else:
                out[old] = _agreed(out[old], renamed, width)
        out.sort(key=lambda a: a.t)
    return out


# --- Tracks onto players


@dataclass(eq=False)
class _Mark:
    """One player in one look."""

    look: int
    t: float
    point: AnchorPoint
    spot: Point | None  # on the court
    near: set[int]  # tracks that may be his
    track: int | None = None  # the likeliest of them
    clear: bool = False  # whether it can be no other


@dataclass(eq=False)
class _Span:
    """A stretch of a track in which it cannot have changed person. From look to look, or to
    the end of the track."""

    track: int
    start: float
    end: float
    marks: list[_Mark] = field(default_factory=list)


@dataclass(eq=False)
class _Person:
    spans: list[_Span]
    marks: list[_Mark]

    def read(self, what: str) -> tuple[str, float] | None:
        return _winner(_votes((mark.point for mark in self.marks), what))


@dataclass(frozen=True)
class _Link:
    """Something that says two marks are of one person."""

    first: _Mark
    second: _Mark
    kind: str  # track or id
    weight: float


def _foot_at(points: list[Position], t: float) -> Point | None:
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


def _place_marks(
    look: int, anchor: Anchor, feet: Mapping[int, Point], views: Views, width: int
) -> list[_Mark]:
    """The marks of one look, each with the track it is on."""
    here = list(feet)
    gate = SAME_PLACE * width
    far = [[math.dist(p.px, feet[i]) for i in here] for p in anchor.players]
    marks = []
    for p, row in zip(anchor.players, far, strict=True):
        spot = floor_spot(views.at(anchor.t), p.px, MARK)
        near = {i for i, d in zip(here, row, strict=True) if d <= gate}
        marks.append(_Mark(look, anchor.t, p, spot[0] if spot else None, near))
    for i, j in _pairs([[d if d <= gate else math.inf for d in row] for row in far]):
        others = [d for k, d in enumerate(far[i]) if k != j]
        others += [row[j] for k, row in enumerate(far) if k != i]
        mark = marks[i]
        mark.track = here[j]
        mark.clear = (
            far[i][j] < 3 * MARK * width
            and min(others, default=math.inf) - far[i][j] > 2 * MARK * width
        )
        # Where people stand closer than Astra can point, what it says may be of the other one.
        mark.point = replace(mark.point, sure=mark.point.sure and mark.clear)
    return marks


class _Tracks:
    """Where a track may have moved onto another person: close to another track, or at a gap."""

    def __init__(self, tracks: Mapping[int, list[Position]]) -> None:
        self.points = tracks
        self.paths = {
            i: np.array([(p.t, p.x, p.y, p.err_ft) for p in points]) for i, points in tracks.items()
        }

    def moment(
        self, track: int, start: float, end: float, first: Collection[int] = ()
    ) -> float | None:
        """The likeliest time, trying the tracks in `first` before the others."""
        path = self.paths[track]
        path = path[(path[:, 0] >= start) & (path[:, 0] <= end)]
        if len(path) < 2:
            return (start + end) / 2
        for others in (first, self.paths):
            best = (CLOSE_FT, math.nan)
            for i in others:
                if i != track:
                    apart = self.apart(path, i)
                    nearest = int(apart.argmin())
                    best = min(best, (float(apart[nearest]), float(path[nearest, 0])))
            if best[0] < CLOSE_FT:
                return best[1]
        gaps = np.diff(path[:, 0])
        widest = int(gaps.argmax())
        if gaps[widest] > BREAK_S:
            return float(path[widest, 0] + gaps[widest] / 2)
        # With the camera lost nobody knows who was near.
        lost = int(path[:, 3].argmax())
        return float(path[lost, 0]) if path[lost, 3] > CLOSE_FT else None

    def apart(self, path: Floats, other: int) -> Floats:
        """Feet from each point of a path to another track; infinite when that is not there."""
        o = self.paths[other]
        x, y = (np.interp(path[:, 0], o[:, 0], o[:, k], math.inf, math.inf) for k in (1, 2))
        return np.asarray(np.hypot(path[:, 1] - x, path[:, 2] - y), float)


def _spans(tracks: _Tracks, marks: list[list[_Mark]], times: list[float]) -> list[_Span]:
    out = []
    on = {(m.look, m.track): m for look in marks for m in look if m.track is not None}
    for track, points in tracks.points.items():
        seen = [n for n, t in enumerate(times) if _foot_at(points, t)]
        spans = [_Span(track, points[0].t, points[-1].t)]
        for before, look in zip([None, *seen], seen, strict=False):
            if before is not None and tracks.moment(track, times[before], times[look]) is not None:
                spans[-1].end = times[before]
                spans.append(_Span(track, times[look], points[-1].t))
            if (look, track) in on:
                spans[-1].marks.append(on[look, track])
        out += spans
    return out


def _may_swap(a: _Mark, b: _Mark, marks: list[list[_Mark]], tracks: _Tracks) -> bool:
    """Whether Astra may have given the id to somebody else between two looks: he passed close
    to a player of his side, or had to run too fast."""
    if a.spot is None or b.spot is None:
        return True
    if math.dist(a.spot, b.spot) > TOP_SPEED * (b.t - a.t):
        return True
    for mark in (a, b):
        if mark.track is not None:
            path = tracks.paths[mark.track]
            inside = path[(path[:, 0] >= a.t) & (path[:, 0] <= b.t)]
            if len(inside) > 1 and tracks.moment(mark.track, a.t, b.t) is not None:
                return True
    along = np.linspace(0, 1, 9)[:, None]
    way = np.array(a.spot) + along * (np.array(b.spot) - a.spot)
    then, now = ({m.point.id: m for m in marks[n]} for n in (a.look, b.look))
    for name in (then.keys() | now.keys()) - {a.point.id}:
        one, two = then.get(name) or now[name], now.get(name) or then[name]
        if one.point.side != a.point.side and two.point.side != a.point.side:
            continue
        if one.spot is None or two.spot is None:
            return True
        other = np.array(one.spot) + along * (np.array(two.spot) - one.spot)
        if np.linalg.norm(way - other, axis=1).min() < CLOSE_FT:
            return True
    return False


def _two_people(p: _Person, q: _Person) -> bool:
    """Whether the two are in different places at one time."""
    for a in p.spans:
        for b in q.spans:
            if a.track != b.track and min(a.end, b.end) - max(a.start, b.start) > OVERLAP_S:
                return True
    if {m.look for m in p.marks} & {m.look for m in q.marks}:
        return True
    for one, two in ((p, q), (q, p)):
        for m in one.marks:
            for s in two.spans:
                mine = s.track == m.track if m.clear else s.track in m.near
                if s.start <= m.t <= s.end and not mine:
                    return True
    return False


class _People:
    """Stretches of tracks and of ids, put together into persons."""

    def __init__(self, spans: list[_Span], runs: Iterable[list[_Mark]]) -> None:
        self.of_span = {span: _Person([span], []) for span in spans}
        self.of_mark = {
            mark: person for run in runs for person in [_Person([], list(run))] for mark in run
        }
        # First what is certain: a mark on a track is of the person on it. The best supported
        # come first, since a mark can also fall on somebody who stands beside the player.
        shared: dict[tuple[_Span, _Person], int] = defaultdict(int)
        for span in spans:
            for mark in span.marks:
                shared[span, self.of_mark[mark]] += mark.clear
        for (span, person), count in sorted(shared.items(), key=lambda item: -item[1]):
            one, two = self.of_span[span], self.of_mark[person.marks[0]]
            if count and one is not two and not _two_people(one, two):
                self.merge(one, two)
        for span in spans:
            person = self.of_span[span]
            for mark in span.marks:
                if self.of_mark[mark] is not person:
                    self.of_mark[mark].marks.remove(mark)
                    person.marks.append(mark)
                    self.of_mark[mark] = person

    def merge(self, one: _Person, two: _Person) -> None:
        one.spans += two.spans
        one.marks += two.marks
        self.of_span |= dict.fromkeys(two.spans, one)
        self.of_mark |= dict.fromkeys(two.marks, one)

    def connect(self, links: list[_Link]) -> None:
        """Merges persons as long as the evidence settles another pair."""
        while pair := self._settled(links):
            self.merge(*pair)

    def _settled(self, links: list[_Link]) -> tuple[_Person, _Person] | None:
        found: dict[tuple[_Person, _Person], dict[str, float]] = defaultdict(dict)
        for link in links:
            one, two = self.of_mark[link.first], self.of_mark[link.second]
            if one is not two:
                pair = (two, one) if (two, one) in found else (one, two)
                found[pair][link.kind] = max(found[pair].get(link.kind, 0), link.weight)
        read = {p: (p.read("side"), p.read("number")) for p in set(self.of_mark.values())}
        # A number nobody clearly wears is a misread, not evidence.
        worn = {number[0] for _, number in read.values() if number and number[1] >= 2}

        def speaks_for(one: _Person, two: _Person, kinds: Mapping[str, float]) -> float:
            (side, a), (other, b) = read[one], read[two]
            if (side and other and side[0] != other[0]) or _two_people(one, two):
                return -math.inf
            weight = sum(kinds.values())
            if a and b and a[0] == b[0]:
                weight += min(a[1], b[1])
            elif a and b and {a[0], b[0]} <= worn:
                weight -= min(a[1], b[1])
            return weight

        score = {pair: speaks_for(*pair, kinds) for pair, kinds in found.items()}
        for pair, points in sorted(score.items(), key=lambda item: -item[1]):
            rivals = [
                other
                for (p, q), other in score.items()
                if (p, q) != pair and other > 0
                for mine, theirs in ((pair[0], pair[1]), (pair[1], pair[0]))
                if (p is mine and _two_people(q, theirs)) or (q is mine and _two_people(p, theirs))
            ]
            rival = max(rivals, default=0.0)
            # The track alone will do when Astra has nothing sure to say against it: no other id
            # and no other player's number.
            doubt = rival > UNSURE or points < sum(found[pair].values())
            enough = SETTLED if doubt or "track" not in found[pair] else 1.0
            if points >= enough and points - rival >= UNSURE:
                return pair
        return None


def _links(spans: list[_Span], ids: Iterable[list[list[_Mark]]]) -> list[_Link]:
    out = []
    tracks: dict[int, list[_Span]] = defaultdict(list)
    for span in spans:
        if span.marks:
            tracks[span.track].append(span)
    for mine in tracks.values():
        for a, b in pairwise(mine):
            out.append(_Link(a.marks[-1], b.marks[0], "track", 1.0))
        for n, a in enumerate(mine):
            for b in mine[n + 2 :]:
                # Track and id agree again after a short disagreement.
                one, two = a.marks[-1], b.marks[0]
                if two.t - one.t <= BLIP_S and one.point.id == two.point.id:
                    out += [_Link(one, two, "track", 1.0), _Link(one, two, "id", _weight(one, two))]
    for runs in ids:
        for before, after in combinations(runs, 2):
            one, two = before[-1], after[0]
            out.append(_Link(one, two, "id", _weight(one, two)))
    return out


def _weight(a: _Mark, b: _Mark) -> float:
    return 1.0 if a.point.sure and b.point.sure else UNSURE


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


def _confirmed(spans: list[_Span], owners: Mapping[_Span, _Person]) -> list[float]:
    """When a look had an id on the track that is the person's own."""
    out = []
    for span in spans:
        marks = owners[span].marks
        ids = {m.point.id for m in marks if m.clear} or {m.point.id for m in marks[:1]}
        out += [m.t for m in span.marks if m.point.id in ids]
    return out


def _cut(
    spans: list[_Span], owners: Mapping[_Span, _Person], tracks: _Tracks, times: list[float]
) -> dict[_Person, list[Position]]:
    """The points of one track by person. `times` are those of its looks. Where it changes
    person, and where a look next to it did not confirm who he is, a point near somebody else
    may be of either, and says so."""
    points = tracks.points[spans[0].track]
    path = tracks.paths[spans[0].track]
    others = [tracks.apart(path, i) for i in tracks.paths if i != spans[0].track]
    nearest = np.min(others, axis=0) if others else np.full(len(path), math.inf)
    sure = [-math.inf, *_confirmed(spans, owners), math.inf]
    unsure = [
        (a, b) for a, b in pairwise(sure) if math.isinf(b - a) or any(a < t < b for t in times)
    ]
    cuts = []
    for a, b in pairwise(spans):
        old, new = owners[a], owners[b]
        if old is not new:
            first = {span.track for person in (old, new) for span in person.spans}
            cut = tracks.moment(a.track, a.end, b.start, first) or (a.end + b.start) / 2
            cuts.append((max(cut, math.nextafter(a.end, math.inf)), new))
            unsure.append((a.end, b.start))
    out: dict[_Person, list[Position]] = defaultdict(list)
    for p, far in zip(points, nearest, strict=True):
        owner = next((new for cut, new in reversed(cuts) if p.t >= cut), owners[spans[0]])
        if far < CLOSE_FT and any(start < p.t < end for start, end in unsure):
            p = replace(p, err_ft=max(p.err_ft, float(far)), seen=False)
        out[owner].append(p)
    return out


def _path(
    person: _Person, pieces: list[list[Position]], tracks: _Tracks, clock: list[float], views: Views
) -> list[Position]:
    """Everything known of a person: his stretches of tracks, Astra's marks where nobody
    tracked him, and guesses between them."""
    path = sorted({p.t: p for piece in pieces for p in piece}.values(), key=lambda p: p.t)
    for mark in person.marks:
        after = bisect_left(path, mark.t, key=lambda p: p.t)
        beside = path[max(after - 1, 0) : after + 1]
        spot = floor_spot(views.at(mark.t), mark.point.px, MARK)
        # Beside a track that may be his, a mark of nobody known is most likely that track.
        if any(abs(p.t - mark.t) <= BREAK_S for p in beside) or not spot:
            continue
        if person.spans or not mark.near:
            sure = mark.point.sure
            err = spot[1] if sure else 2 * spot[1]
            path.insert(after, Position(mark.t, 0, *spot[0], err, True, sure, mark.point.px))
    out = path[:1]
    mine = {p.t for p in path}
    theirs = sorted({p.t for s in person.spans for p in tracks.points[s.track]} - mine)
    for a, b in pairwise(path):
        # No guess while a stretch of his own track goes under another name.
        after = bisect_left(theirs, a.t)
        cut = after < len(theirs) and theirs[after] < b.t
        out += [b] if cut else fill([a, b], clock, views)[1:]
    return out


def pull(
    tracks: Mapping[int, list[Position]], anchors: list[Anchor], views: Sequence[View]
) -> tuple[dict[int, list[Position]], dict[int, str], list[Anchor]]:
    """One track per person, the id of each one Astra marked, and the looks with those ids.

    The looks come back with every mark under the id of the person it is on, so `sides` and
    `numbers` must read those and not the ones given. After a close crossing where track and id
    disagree and no number settles it, a player goes on under a new id. Where the detector
    missed a player, Astra's marks stand, with guesses between them. People Astra saw at several
    looks and never marked are not players and are left out. Tracks that no look covers stay,
    without an id.
    """
    looks = sorted(anchors, key=lambda a: a.t)
    seen = [a for a in looks if a.players]
    times = [a.t for a in seen]
    width = views[0].lens.size[0] if views else 0
    look_at = Views(views)
    paths = _Tracks({i: points for i, points in tracks.items() if points})
    marks = []
    for n, look in enumerate(seen):
        feet = {i: foot for i, points in paths.points.items() if (foot := _foot_at(points, look.t))}
        marks.append(_place_marks(n, look, feet, look_at, width))
    ids: dict[str, list[_Mark]] = defaultdict(list)
    for mark in (mark for look in marks for mark in look):
        ids[mark.point.id].append(mark)
    runs = []
    for mine in ids.values():
        runs.append([[mine[0]]])
        for a, b in pairwise(mine):
            if _may_swap(a, b, marks, paths):
                runs[-1].append([])
            runs[-1][-1].append(b)
    spans = _spans(paths, marks, times)
    people = _People(spans, flat.from_iterable(runs))
    people.connect(_links(spans, runs))

    pieces: dict[_Person, list[list[Position]]] = defaultdict(list)
    for track, points in paths.points.items():
        stretches = [span for span in spans if span.track == track]
        at = [t for t in times if _foot_at(points, t)]
        marked = any(track in m.near for look in marks for m in look)
        if not marked and len(at) >= SEVERAL and at[-1] - at[0] >= SEVERAL_S:
            continue
        _name_unmarked(stretches, people)
        for person, piece in _cut(stretches, people.of_span, paths, at).items():
            pieces[person].append(piece)

    clock = _clock(tracks, views)
    out: dict[int, list[Position]] = {}
    names: dict[_Person, str] = {}
    who: dict[int, str] = {}
    fresh = max(tracks, default=0) + 1
    everybody = dict.fromkeys([*people.of_mark.values(), *pieces])
    for person in everybody:
        if person.marks:
            name = base = min(person.marks, key=lambda m: m.t).point.id
            count = 1
            while name in names.values():
                count += 1
                name = f"{base}~{count}"
            names[person] = name
        path = _path(person, pieces[person], paths, clock, look_at)
        if not path:
            continue
        # A person keeps the id of his first track unless another one already has it.
        track = next((p.track for p in path if p.track and p.track not in out), 0)
        if not track:
            track, fresh = fresh, fresh + 1
        out[track] = [replace(p, track=track) for p in path]
        if person in names:
            who[track] = names[person]
    return out, who, _renamed(looks, marks, {m: names[p] for m, p in people.of_mark.items()})


def _name_unmarked(spans: list[_Span], people: _People) -> None:
    """Gives the stretches of a track without a mark to the person beside them, and otherwise,
    between two persons, makes each row of them one unnamed person."""
    at = 0
    while at < len(spans):
        end = at
        while end < len(spans) and not spans[end].marks:
            end += 1
        if end > at:
            person = _Person(spans[at:end], [])
            beside = {people.of_span[span] for span in (*spans[:at][-1:], *spans[end : end + 1])}
            if len(beside) == 1 and not _two_people(person, *beside):
                (known,) = beside
                known.spans += person.spans
                person = known
            people.of_span |= dict.fromkeys(spans[at:end], person)
        at = end + 1


def _renamed(
    looks: list[Anchor], marks: list[list[_Mark]], names: Mapping[_Mark, str]
) -> list[Anchor]:
    out = []
    rows = iter(marks)
    for look in looks:
        row = next(rows) if look.players else []
        new = {m.point.id: names[m] for m in row}
        out.append(
            replace(
                look,
                players=[replace(m.point, id=names[m]) for m in row],
                holder=new.get(look.holder, look.holder) if look.holder else None,
            )
        )
    return out


# --- Sides, numbers, and players who come back


def _by_id(anchors: list[Anchor]) -> dict[str, list[AnchorPoint]]:
    out: dict[str, list[AnchorPoint]] = defaultdict(list)
    for look in anchors:
        for p in look.players:
            out[p.id].append(p)
    return out


def sides(anchors: list[Anchor]) -> dict[str, str]:
    """home for the lighter shirts and away for the darker; other when the looks are split."""
    out = {}
    for name, points in _by_id(anchors).items():
        votes = _votes(points, "side")
        light, dark = votes.get("light", 0), votes.get("dark", 0)
        out[name] = "other" if light == dark else SIDES["light" if light > dark else "dark"]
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
    players = _by_id(anchors)
    won: dict[str, tuple[str, float]] = {}
    for name, points in players.items():
        listed = (roster or {}).get(sides.get(name, "other"))
        best = _winner(_votes(points, "number"))
        enough = best and best[1] >= (ROSTER_READS if listed else READS)
        if best and enough and (not listed or best[0] in listed):
            won[name] = best
    # Two players of one side in one picture cannot share a number.
    beaten = set()
    for look in anchors:
        here = [p.id for p in look.players if p.id in won]
        for a in here:
            for b in here:
                same = won[a][0] == won[b][0] and sides.get(a) == sides.get(b)
                if a != b and same and won[a][1] < MARGIN * won[b][1]:
                    beaten.add(a)
    return {name: won[name][0] if name in won and name not in beaten else None for name in players}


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
