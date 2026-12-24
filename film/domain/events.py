"""Who did what, from court positions and the ball path, in feet.

The holder, pass, steal, shot and made rules are ported from ClutchMetrics
(https://github.com/raghav1210gupta/ClutchMetrics, model/match_events.py, MIT, see
THIRD_PARTY.md), with its pixel and metre distances turned into feet.

A wrong answer is worse than "not sure": anything resting on weak evidence gets a confidence
under SURE, and `doubtful` sends it for a second look.
"""

import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal

from film.domain.court import Court, End, shot_value
from film.domain.types import BallPoint, Event, EventResult, EventType, Position, Side, Track

SURE = 0.6  # confidence below this is doubtful
_GOOD, _WEAK, _AGREED = 0.8, 0.4, 0.15
_REACH = 3.5  # a player this close to the ball can be holding it
_HOLD_S = 0.2  # a shorter touch is a brush
_SOLID_S = 0.4  # shooter or stealer
_MERGE_S = 0.5
_REF_S = 0.33  # a referee holding this long means a dead ball
_PASS_MAX_S = 3.0
_PASS_MIN_FT = 6.0
_KEEP_S = 2.0
_SHOOTER_S = 3.0  # how long before a flight the shooter may have let go
_REBOUND_S = 6.0
_SHOT_ZONE = 2.4  # sideways from the rim centre that counts as reaching it
_RIM_Z = 10.0
_MAKE_R = 0.9
_LINE_FT = 3.0
_UNSEEN_S = 0.5
_MATCH_S = 1.5
_BREAK_S = 300.0  # a gap this long is half-time: teams may have swapped ends
_NEIGHBOURS = 6
_COURT = Court()
_TEAMS = ("home", "away")

Rims = Mapping[str, tuple[float, float, float]]


@dataclass(frozen=True)
class ShotAnswer:
    """The second look's answer. `shooter` is the letter drawn on the player."""

    shooter: str | None
    made: bool | None
    value: Literal[1, 2, 3] | None
    passer: str | None
    sure: bool


@dataclass(frozen=True)
class _Spot:
    x: float
    y: float
    err: float
    seen: bool


@dataclass
class _Hold:
    track: int
    side: Side
    first: int  # ball sample indexes
    last: int
    start: float
    end: float
    seconds: float
    sure: bool


def _time(row: Position | BallPoint) -> float:
    return row.t


def _at(rows: list[Position], t: float) -> _Spot | None:
    """Where a player was at this moment; rows are in time order."""
    i = bisect_right(rows, t, key=_time)
    j = bisect_left(rows, t, key=_time)
    before = rows[i - 1] if i else None
    after = rows[j] if j < len(rows) else None
    if before and after and after.t - before.t <= 1.0:
        f = (t - before.t) / (after.t - before.t) if after.t > before.t else 0.0
        return _Spot(
            before.x + (after.x - before.x) * f,
            before.y + (after.y - before.y) * f,
            max(before.err_ft, after.err_ft),
            before.seen and after.seen,
        )
    near = min((p for p in (before, after) if p), key=lambda p: abs(p.t - t), default=None)
    if near is None or abs(near.t - t) > 0.5:
        return None
    return _Spot(near.x, near.y, near.err_ft, near.seen)


def _dist(a: _Spot | BallPoint, x: float, y: float) -> float:
    return math.hypot(a.x - x, a.y - y)


class _Play:
    def __init__(
        self,
        people: Mapping[int, list[Position]],
        ball: list[BallPoint],
        tracks: list[Track],
        rims: Rims,
    ) -> None:
        self.people = {i: sorted(rows, key=_time) for i, rows in people.items()}
        self.ball = sorted(ball, key=lambda b: b.t)
        self.side: dict[int, Side] = {t.id: t.side for t in tracks}
        self.rims = rims
        self.ends: dict[float, str] = {}  # release time of each shot: the rim it headed for
        gaps = sorted(b.t - a.t for a, b in pairwise(self.ball))
        self.step = gaps[len(gaps) // 2] if gaps else 0.1

    # Holder

    def _spots(self, t: float) -> dict[int, _Spot]:
        found = {i: _at(rows, t) for i, rows in self.people.items()}
        return {i: s for i, s in found.items() if s and self.side.get(i) in (*_TEAMS, "ref")}

    def _holder(self, b: BallPoint, spots: dict[int, _Spot], previous: int | None) -> int | None:
        if b.state in ("shot", "pass"):
            return None
        if b.holder is not None:
            return b.holder if self.side.get(b.holder) in (*_TEAMS, "ref") else None
        if b.state == "loose" or (b.z is not None and b.z > 8.0):
            return None
        near = {i: _dist(s, b.x, b.y) for i, s in spots.items()}
        near = {i: d for i, d in near.items() if d <= _REACH}
        # Keep the current holder while in reach, or two team-mates side by side swap the ball.
        if previous in near:
            return previous
        return min(near, key=lambda i: near[i], default=None)

    def _clear(self, b: BallPoint, spots: dict[int, _Spot], track: int) -> bool:
        """Is this player the holder even allowing for the errors?"""
        mine = spots.get(track)
        if mine is None or not mine.seen:
            return False
        worst = _dist(mine, b.x, b.y) + mine.err + b.err_ft
        return worst <= _REACH and all(
            _dist(s, b.x, b.y) - s.err > worst for i, s in spots.items() if i != track
        )

    def holds(self) -> list[_Hold]:
        runs: list[tuple[int, list[int], list[bool]]] = []
        previous: int | None = None
        for n, b in enumerate(self.ball):
            spots = self._spots(b.t)
            previous = self._holder(b, spots, previous)
            if previous is None:
                continue
            clear = self._clear(b, spots, previous)
            if runs and runs[-1][0] == previous and runs[-1][1][-1] == n - 1:
                runs[-1][1].append(n)
                runs[-1][2].append(clear)
            else:
                runs.append((previous, [n], [clear]))

        out: list[_Hold] = []
        for track, at, clear_at in runs:
            start, end = self.ball[at[0]].t, self.ball[at[-1]].t
            seconds = end - start + self.step
            if seconds < _HOLD_S - 1e-6:
                continue
            sure = sum(clear_at) * 2 > len(clear_at)
            last = out[-1] if out else None
            if (
                last
                and last.track == track
                and start - last.end <= _MERGE_S
                and not any(
                    b.state == "shot" or (b.z is not None and b.z >= _RIM_Z - 0.5)
                    for b in self.ball[last.last + 1 : at[0]]
                )
            ):
                last.last, last.end, last.sure = at[-1], end, last.sure and sure
                last.seconds = end - last.start + self.step
            else:
                side = self.side[track]
                out.append(_Hold(track, side, at[0], at[-1], start, end, seconds, sure))
        return out

    def unseen(self, t: float) -> bool:
        """Was the ball out of sight for over half a second around this moment?"""
        low = bisect_left(self.ball, t - 1.0, key=_time)
        near = self.ball[low : bisect_right(self.ball, t + 1.0, key=_time)]
        if not near:
            return True
        since: float | None = None
        for a, b in zip([near[0], *near], near):
            if b.t - a.t > _UNSEEN_S:
                return True
            if b.seen:
                since = None
                continue
            since = b.t if since is None else since
            if b.t - since + self.step > _UNSEEN_S + 1e-6:
                return True
        return False

    # Shots

    def rim_of(self, flight: list[BallPoint]) -> tuple[str, float]:
        """The rim the ball heads for, and how close it came."""
        closest = {end: min(_dist(b, r[0], r[1]) for b in flight) for end, r in self.rims.items()}
        end = min(closest, key=lambda e: closest[e])
        if closest[end] > _SHOT_ZONE:
            # Cut off before it got there: go by which rim it was closing on.
            def gained(e: str) -> float:
                r = self.rims[e]
                return _dist(flight[0], r[0], r[1]) - _dist(flight[-1], r[0], r[1])

            end = max(self.rims, key=gained)
        return end, closest[end]

    def shot_start(self, flight: list[BallPoint]) -> int | None:
        for n, b in enumerate(flight):
            if b.state == "shot":
                return n
        for b in flight:
            high = b.z is not None and b.z >= _RIM_Z - 0.5
            if high and any(_dist(b, r[0], r[1]) <= _SHOT_ZONE for r in self.rims.values()):
                return 0
        return None

    def result(self, flight: list[BallPoint], end: str) -> EventResult | None:
        rx, ry, rz = self.rims[end]
        crossings: list[tuple[float, float]] = []  # sideways distance and error at rim height
        for a, b in pairwise(flight):
            if a.z is None or b.z is None or b.t - a.t > 0.5 or not a.z >= rz > b.z:
                continue
            f = (a.z - rz) / (a.z - b.z)
            x, y = a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f
            crossings.append((math.hypot(x - rx, y - ry), max(a.err_ft, b.err_ft)))
        if any(d + err <= _MAKE_R for d, err in crossings):
            return "make"
        # A height we do not have could be the moment it went in.
        if any(b.z is None for b in flight):
            return None
        if crossings:
            return "miss" if all(d - err > _MAKE_R for d, err in crossings) else None
        heights = [b.z for b in flight if b.z is not None]
        return "miss" if max(heights) < rz else None  # never got up to the rim

    def free_throw(self, track: int, t: float, end: str) -> tuple[bool, bool]:
        """(looks like it could be one, is clearly one)."""

        def depth(s: _Spot) -> float:
            return s.x if end == "left" else _COURT.length - s.x

        def across(s: _Spot) -> float:
            return abs(s.y - _COURT.width / 2)

        def still(i: int, now: _Spot) -> bool:
            then = _at(self.people[i], t - 1.0)
            return then is not None and _dist(then, now.x, now.y) <= 1.5

        spots = self._spots(t)
        me = spots.get(track)
        if me is None or abs(depth(me) - _COURT.ft_line) > 2.0 or across(me) > 3.0:
            return False, False
        others = {i: s for i, s in spots.items() if i != track and self.side[i] in _TEAMS}
        if not still(track, me) or any(_dist(s, me.x, me.y) < 6.0 for s in others.values()):
            return False, False
        half_lane = _COURT.lane / 2
        along = [
            i
            for i, s in others.items()
            if half_lane - 1 <= across(s) <= half_lane + 4
            and depth(s) <= _COURT.ft_line
            and still(i, s)
        ]
        return True, len(along) >= 3 and me.seen and me.err <= 1.5

    def shot(self, flight: list[BallPoint], shooter: _Hold | None, clear: bool) -> Event:
        """`flight` starts at the release."""
        t = flight[0].t
        end, closest = self.rim_of(flight)
        self.ends[t] = end
        result = self.result(flight, end)
        sure = (
            clear
            and result is not None
            and closest <= _SHOT_ZONE + max(b.err_ft for b in flight)
            and not self.unseen(t)
        )
        value = x = y = None
        spot = _at(self.people[shooter.track], shooter.end) if shooter else None
        if shooter and spot:
            x, y = spot.x, spot.y
            side_of: End = "left" if end == "left" else "right"
            value, margin = shot_value(x, y, side_of)
            maybe_ft, is_ft = self.free_throw(shooter.track, shooter.end, end)
            if is_ft:
                value = 1
            else:
                sure = sure and not maybe_ft and abs(margin) > max(_LINE_FT, spot.err)
        else:
            sure = False
        return Event(
            0,
            t,
            "shot",
            shooter.side if shooter else "other",
            shooter.track if shooter else None,
            result,
            value,
            x,
            y,
            None,
            _GOOD if sure else _WEAK,
            "auto",
        )

    # Everything

    def handover(self, kind: EventType, a: _Hold, b: _Hold, clear: bool) -> Event | None:
        here = _at(self.people[a.track], a.end)
        there = _at(self.people[b.track], b.start)
        sure = clear and a.sure and b.sure and not self.unseen(a.end) and not self.unseen(b.start)
        if here and there:
            travelled = _dist(here, there.x, there.y)
            if travelled < _PASS_MIN_FT:
                return None
            sure = sure and travelled - here.err - there.err >= _PASS_MIN_FT
        else:
            sure = False
        conf = _GOOD if sure else _WEAK
        if kind == "pass":
            x, y = (here.x, here.y) if here else (None, None)
            return Event(0, b.start, kind, a.side, a.track, None, None, x, y, b.track, conf, "auto")
        x, y = (there.x, there.y) if there else (None, None)
        return Event(0, b.start, kind, b.side, b.track, None, None, x, y, None, conf, "auto")

    def events(self) -> list[Event]:
        if not self.ball:
            return []
        every = self.holds()
        holds = [h for h in every if h.side in _TEAMS]
        dead = [h.start for h in every if h.side == "ref" and h.seconds >= _REF_S]

        # One flight after each hold, plus whatever flew before the first.
        out: list[Event] = []
        shots: list[tuple[Event, int]] = []  # with the ball index it left from
        for n, held in enumerate([None, *holds]):
            first = held.last + 1 if held else 0
            free = self.ball[first : holds[n].first if n < len(holds) else None]
            start = self.shot_start(free)
            if start is None:
                continue
            shooter, clear = self._shooter(holds[:n], free[start].t)
            # One sample past the flight: the catch shows where the ball came down.
            flight = self.ball[first + start : first + len(free) + 1]
            shots.append((self.shot(flight, shooter, clear), first + start))
        out = [shot for shot, _ in shots]

        def between(a: float, b: float) -> bool:
            return any(a < s.t <= b for s, _ in shots) or any(a < d < b for d in dead)

        def kept(n: int) -> bool:
            taken = holds[n]
            for later in holds[n + 1 :]:
                if later.start - taken.start > _KEEP_S or between(taken.start, later.start):
                    break
                if later.side != taken.side:
                    return False
            return True

        previous: _Hold | None = None
        clean = True  # no unexplained touch since `previous`
        for n, h in enumerate(holds):
            if (
                previous
                and previous.track != h.track
                and h.start - previous.end <= _PASS_MAX_S
                and not between(previous.end, h.start)
            ):
                if h.side == previous.side:
                    event = self.handover("pass", previous, h, clean)
                elif h.seconds >= _SOLID_S and kept(n):
                    event = self.handover("steal", previous, h, clean)
                else:
                    clean = False  # tipped or grabbed and lost: not a change of hands
                    continue
                if event:
                    out.append(event)
            previous, clean = h, True

        for shot, left in shots:
            if shot.result == "make":
                continue
            catch = next((h for h in holds if h.first > left), None)
            if catch is None or catch.start - shot.t > _REBOUND_S or between(shot.t, catch.start):
                continue
            spot = _at(self.people[catch.track], catch.start)
            sure = shot.result == "miss" and catch.sure and not self.unseen(catch.start)
            out.append(
                Event(
                    0,
                    catch.start,
                    "rebound",
                    catch.side,
                    catch.track,
                    None,
                    None,
                    spot.x if spot else None,
                    spot.y if spot else None,
                    None,
                    _GOOD if sure else _WEAK,
                    "auto",
                )
            )

        out = self._check_ends(out)
        return [replace(e, id=i) for i, e in enumerate(sorted(out, key=lambda e: e.t), 1)]

    def _shooter(self, before: list[_Hold], t: float) -> tuple[_Hold | None, bool]:
        """The last player who really held it, not a defender who touched it on release."""
        recent = [h for h in before if t - h.end <= _SHOOTER_S]
        if not recent:
            return None, False
        solid = [h for h in recent if h.seconds >= _SOLID_S]
        shooter = solid[-1] if solid else recent[-1]
        # A later, shorter touch may have been the real release (catch and shoot).
        return shooter, bool(solid) and shooter is recent[-1] and shooter.sure

    def _check_ends(self, events: list[Event]) -> list[Event]:
        """A shot at the basket the team does not attack is probably the wrong shooter.

        The end each team attacks comes from the shots around it, either side counting, within
        the same half. A tie means it cannot be told.
        """
        half, halves = 0, {}
        for a, b in zip([self.ball[0], *self.ball], self.ball):
            half += b.t - a.t >= _BREAK_S
            halves[b.t] = half

        shots = {
            e.t: (halves[e.t], e.side, self.ends[e.t])
            for e in events
            if e.type == "shot" and e.side in _TEAMS
        }
        wrong: set[float] = set()
        for t, (h, side, end) in shots.items():
            others = sorted(
                (abs(u - t), (s == side) == (f == end))
                for u, (g, s, f) in shots.items()
                if u != t and g == h
            )[:_NEIGHBOURS]
            agree = sum(same for _, same in others)
            if others and agree * 2 <= len(others):
                wrong.add(t)
        return [
            replace(e, confidence=_WEAK) if e.type == "shot" and e.t in wrong else e for e in events
        ]


def find_events(
    people: Mapping[int, list[Position]],
    ball: list[BallPoint],
    tracks: list[Track],
    rims: Rims,
) -> list[Event]:
    return _Play(people, ball, tracks, rims).events()


def _fits(a: Event, b: Event) -> bool:
    # "other" is a side the rules (or Astra) could not tell.
    return a.type == b.type and (a.side == b.side or "other" in (a.side, b.side))


def _merge(rule: Event, logged: Event) -> Event:
    if "fixed" in (rule.status, logged.status):
        return rule if rule.status == "fixed" else logged
    differ = any(
        a is not None and b is not None and a != b
        for a, b in (
            (rule.track, logged.track),
            (rule.result, logged.result),
            (rule.value, logged.value),
        )
    )
    # Something only Astra could say has one source, not two.
    one_sided = any(
        a is None and b is not None
        for a, b in ((rule.track, logged.track), (rule.result, logged.result))
    )
    confidence = min(1.0, rule.confidence + _AGREED)
    return replace(
        rule,
        side=logged.side if rule.side == "other" else rule.side,
        track=logged.track if rule.track is None else rule.track,
        to_track=logged.to_track if rule.to_track is None else rule.to_track,
        result=logged.result if rule.result is None else rule.result,
        value=logged.value if rule.value is None else rule.value,
        confidence=_WEAK if differ or one_sided else confidence,
    )


def reconcile(rules: list[Event], logged: list[Event]) -> list[Event]:
    """Join the two logs one to one, nearest in time first. The rules keep time and place."""
    pairs = sorted(
        (abs(r.t - g.t), i, j)
        for i, r in enumerate(rules)
        for j, g in enumerate(logged)
        if _fits(r, g) and abs(r.t - g.t) <= _MATCH_S
    )
    match: dict[int, int] = {}
    for _, i, j in pairs:
        if i not in match and j not in match.values():
            match[i] = j

    def alone(e: Event) -> Event:
        return e if e.status == "fixed" else replace(e, confidence=min(e.confidence, _WEAK))

    out = [_merge(r, logged[match[i]]) if i in match else alone(r) for i, r in enumerate(rules)]
    free = max((e.id for e in rules), default=0)
    for j, g in enumerate(logged):
        if j not in match.values():
            free += 1
            out.append(replace(alone(g), id=free))
    return sorted(out, key=lambda e: e.t)


_QUESTIONS: dict[EventType, str] = {
    "pass": "Who passed to whom?",
    "steal": "Was it a steal, and by whom?",
    "shot": "Who shot, did it go in, and who passed?",
    "rebound": "Who got the rebound?",
    "turnover": "Was it a turnover, and by whom?",
    "whistle": "What was the whistle for?",
}


def doubtful(event: Event) -> str | None:
    """The question for a second look, or None. Each event gets one look."""
    if event.status != "auto":
        return None
    if event.type == "shot":
        if event.track is None:
            return "Who shot the ball?"
        if event.result is None:
            return "Did the shot go in?"
        if event.value != 1 and event.x is not None and event.y is not None:
            # The event does not say which basket; the nearer one, short of a heave.
            end: End = "left" if event.x < _COURT.length / 2 else "right"
            if abs(shot_value(event.x, event.y, end)[1]) <= _LINE_FT:
                return "Was it a two or a three?"
    return _QUESTIONS[event.type] if event.confidence < SURE else None


def apply_check(
    event: Event, answer: ShotAnswer, letters: Mapping[str, Track] | None = None
) -> Event:
    """Take the second look's answer. `letters` says which track each drawn letter is on."""
    if event.status == "fixed":
        return event
    unsure = replace(event, status="needs_review")
    named = (letters or {}).get(answer.shooter or "")
    missing = named is None and (event.type != "whistle" or answer.shooter is not None)
    if event.type == "shot":
        missing = missing or answer.made is None or answer.value is None
    if not answer.sure or missing:
        return unsure
    after = replace(event, status="rewatched", confidence=0.9)
    if named:
        after = replace(after, track=named.id, side=named.side)
    if event.type != "shot":
        return after
    result: EventResult = "make" if answer.made else "miss"
    return replace(after, result=result, value=answer.value)
