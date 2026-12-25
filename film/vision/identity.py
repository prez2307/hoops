"""Who is who. Astra's looks decide it; the local tracks only connect one look to the next.

The order: `identify` puts the tracks onto the players and reads their sides and numbers, `join`
the players who left the picture and came back, then `track.smooth` each finished path.

Two things say that somebody is still the same person after he passed close to others: the local
track, and Astra's id. Either can move to the wrong person there. A number Astra reads counts for
more than its id, and where nothing settles it the player gets a new id: a missing name is better
than a wrong one, and `join` can still put the pieces together by number.

The cutting in `pull` took the place of split_swapped_tracks from ClutchMetrics
(https://github.com/raghav1210gupta/ClutchMetrics, MIT, see THIRD_PARTY.md).
"""

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain as flat
from itertools import combinations, pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from film.domain.types import Anchor, AnchorPoint, Position
from film.vision.camera import View
from film.vision.looks import MARK, SAME_PLACE, UNSURE, chain, numbers, sides, votes_for, winner
from film.vision.track import TOP_SPEED, Floats, Point, Views, fill, floor_spot

CLOSE_FT = 6.0  # tracks and ids can only change person this near somebody else
BREAK_S = 0.15  # or a track where it missed frames
OVERLAP_S = 0.3  # two tracks of one person may overlap this long
SETTLED = 2.0  # what must speak for two stretches being one person: track, id, number reads
SEVERAL, SEVERAL_S = 3, 3.0  # looks, and their spread, without a mark that make him no player

FRAME_S = 1 / 15  # how often a player nobody tracks gets a position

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
        return winner(votes_for((mark.point for mark in self.marks), what))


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


def _pairs(cost: list[list[float]]) -> list[tuple[int, int]]:
    """The cheapest pairing, without the infinite ones."""
    if not cost or not cost[0]:
        return []
    table = np.array(cost)
    rows, columns = linear_sum_assignment(np.where(np.isinf(table), 1e6, table))
    return [
        (int(i), int(j)) for i, j in zip(rows, columns, strict=True) if np.isfinite(table[i, j])
    ]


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

    def moment(self, track: int, start: float, end: float) -> float | None:
        """The likeliest time."""
        path = self.paths[track]
        path = path[(path[:, 0] >= start) & (path[:, 0] <= end)]
        if len(path) < 2:
            return (start + end) / 2
        best = (CLOSE_FT, math.nan)
        for i in self.paths:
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
    """The points of one track by person. `times` are those of its looks. From where the track
    may have moved to somebody else until a look confirms who he is, the points are guesses."""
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
            cut = tracks.moment(a.track, a.end, b.start) or (a.end + b.start) / 2
            cuts.append((max(cut, math.nextafter(a.end, math.inf)), new))
            unsure.append((a.end, b.start))
    gaps = np.flatnonzero(np.diff(path[:, 0]) > BREAK_S)
    weak = [
        *path[(nearest < CLOSE_FT) | (path[:, 3] > CLOSE_FT), 0],
        *(path[gaps, 0] + path[gaps + 1, 0]) / 2,
    ]
    guesses = []
    for start, end in unsure:
        if inside := [t for t in weak if start < t < end]:
            # Without a look before or after, all of that side is in doubt.
            first = min(inside) if start > -math.inf else start
            last = max(inside) if end < math.inf else end
            guesses.append((first, last))
    out: dict[_Person, list[Position]] = defaultdict(list)
    for p, far in zip(points, nearest, strict=True):
        owner = next((new for cut, new in reversed(cuts) if p.t >= cut), owners[spans[0]])
        if any(start <= p.t <= end for start, end in guesses):
            if far < CLOSE_FT:
                p = replace(p, err_ft=max(p.err_ft, float(far)), seen=False)
            elif owner.marks:  # somebody nobody named cannot be under a wrong name
                p = replace(p, seen=False)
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


# --- Everything together, and players who come back


def identify(
    tracks: Mapping[int, list[Position]],
    groups: list[list[Anchor]],
    views: Sequence[View],
    roster: Mapping[str, set[str]] | None,
) -> tuple[
    dict[int, list[Position]], dict[int, str], dict[int, str | None], list[Anchor], dict[int, str]
]:
    """One track per person, the side and the number of each track, the looks with every mark and
    holder under the id of the person it is on, and that id for each track Astra marked.

    `groups` are the looks of each request as Astra gave them, not chained yet. Without a camera
    nothing can be matched: the tracks come back unnamed, and no looks.

    In the looks returned, `sure` is lowered on marks near two people, because what Astra says
    there may be of the other one. A track without a mark is side "other" and has no number.
    """
    looks = chain(groups, views[0].lens.size[0]) if views else []
    people, who, looks = pull(tracks, looks, views)
    side = sides(looks)
    number = numbers(looks, side, roster)
    names = {track: who.get(track, "") for track in people}
    return (
        people,
        {track: side.get(name, "other") for track, name in names.items()},
        {track: number.get(name) for track, name in names.items()},
        looks,
        who,
    )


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
