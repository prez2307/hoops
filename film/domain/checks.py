"""Joins the two event logs, picks what needs a second look, and applies its answer."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from film.domain.court import Court, End, shot_value
from film.domain.events import WEAK
from film.domain.types import Event, EventResult, EventType, Side, Track

SURE = 0.6  # confidence below this is doubtful
_AGREED = 0.15
_MATCH_S = 1.5
_LINE_FT = 3.0
_STOP_S = 30.0  # the longest a whistle keeps the rules quiet, should Astra miss the restart
_AGAIN_S = 3.0  # within this, a pass back would have been noticed
_COURT = Court()


@dataclass(frozen=True)
class ShotAnswer:
    """The second look's answer. `shooter` is the letter drawn on the player."""

    shooter: str | None
    made: bool | None
    value: Literal[1, 2, 3] | None
    passer: str | None
    sure: bool


def _other_team(a: Side, b: Side) -> bool:
    return {a, b} == {"home", "away"}


def _fits(a: Event, b: Event) -> bool:
    # "other" is a side the rules (or Astra) could not tell. The teams shoot at opposite ends, so
    # two shots this close in time are one, whoever each log says took it.
    return a.type == b.type and (
        a.type == "shot" or a.side == b.side or "other" in (a.side, b.side)
    )


def _merge(rule: Event, logged: Event) -> Event:
    if rule.status == "fixed":
        return rule
    if logged.status == "fixed":
        return replace(logged, id=rule.id)
    if _other_team(rule.side, logged.side):
        # Astra saw the shirt; the rules only know a track, which may be on the wrong player. The
        # rules stay when Astra was not sure either. Both ways it is worth a second look.
        if logged.confidence <= WEAK:
            return replace(rule, confidence=WEAK)
        rule = replace(rule, side=logged.side, track=logged.track, x=None, y=None)
        return replace(
            rule,
            result=rule.result or logged.result,
            value=logged.value or rule.value,
            confidence=WEAK,
        )
    differ = any(
        a is not None and b is not None and a != b
        for a, b in (
            (rule.track, logged.track),
            (rule.result, logged.result),
            (rule.value, logged.value),
            (rule.to_track, logged.to_track),
        )
    )
    # Something only Astra could say has one source, not two.
    one_sided = any(
        a is None and b is not None
        for a, b in (
            (rule.track, logged.track),
            (rule.result, logged.result),
            (rule.to_track, logged.to_track),
        )
    )
    confidence = min(1.0, rule.confidence + _AGREED)
    return replace(
        rule,
        side=logged.side if rule.side == "other" else rule.side,
        track=logged.track if rule.track is None else rule.track,
        to_track=logged.to_track if rule.to_track is None else rule.to_track,
        result=logged.result if rule.result is None else rule.result,
        value=logged.value if rule.value is None else rule.value,
        confidence=WEAK if differ or one_sided else confidence,
    )


def _stops(logged: list[Event]) -> list[tuple[float, float]]:
    """From each clear whistle to the next thing Astra saw. The referee carries the ball then, and
    to the rules that looks like shots, rebounds and steals of whoever stands beside him."""
    rows = sorted(logged, key=lambda e: e.t)
    return [
        (e.t, min([e.t + _STOP_S, *(n.t for n in rows[i + 1 :] if n.type != "whistle")]))
        for i, e in enumerate(rows)
        if e.type == "whistle" and e.confidence >= SURE
    ]


def reconcile(rules: list[Event], logged: list[Event]) -> list[Event]:
    """Join the two logs one to one, the same team first, then nearest in time. The rules keep time and place."""
    pairs = sorted(
        (_other_team(r.side, g.side), abs(r.t - g.t), i, j)
        for i, r in enumerate(rules)
        for j, g in enumerate(logged)
        if _fits(r, g) and abs(r.t - g.t) <= _MATCH_S
    )
    match: dict[int, int] = {}
    for _, _, i, j in pairs:
        if i not in match and j not in match.values():
            match[i] = j

    def alone(e: Event) -> Event:
        return e if e.status == "fixed" else replace(e, confidence=min(e.confidence, WEAK))

    stops = _stops(logged)
    out = [
        _merge(r, logged[match[i]]) if i in match else alone(r)
        for i, r in enumerate(rules)
        if i in match or r.status == "fixed" or not any(a < r.t < b for a, b in stops)
    ]
    free = max((e.id for e in rules), default=0)
    for j, g in enumerate(logged):
        if j not in match.values():
            free += 1
            out.append(replace(alone(g), id=free))
    return sorted(out, key=lambda e: e.t)


_QUESTIONS: dict[EventType, str] = {
    "pass": "Who passed to whom?",
    "steal": "Was it a steal, and by whom?",
    "shot": "Who shot, and did it go in?",  # assists come from the pass before a make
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
    drawn = letters or {}
    shooter = drawn.get(answer.shooter or "")
    if not answer.sure or (answer.shooter is not None and shooter is None):
        return unsure
    after = replace(event, status="rewatched", confidence=0.9)
    if event.type == "pass":
        # Here the "shooter" is the receiver.
        passer = drawn.get(answer.passer or "")
        if not passer or not shooter or passer.id == shooter.id or passer.side != shooter.side:
            return unsure
        after = replace(after, track=passer.id, side=passer.side, to_track=shooter.id)
    elif shooter:
        after = replace(after, track=shooter.id, side=shooter.side)
    elif event.type != "whistle":
        return unsure
    if after.track != event.track:
        after = replace(after, x=None, y=None)  # that was where the other player stood
    if event.type != "shot":
        # `passer` is unused: assists are worked out later from the pass before a make.
        return after
    if answer.made is None or answer.value is None:
        return unsure
    result: EventResult = "make" if answer.made else "miss"
    if _other_team(event.side, after.side):
        # The look points at a player's letter, and which team that player is on was worked out
        # elsewhere. A basket is not given to the other team on that alone.
        return replace(unsure, result=result, value=answer.value)
    return replace(after, result=result, value=answer.value)


def once(events: list[Event]) -> list[Event]:
    """Second looks can turn two events into the same pass. Nobody passes to a teammate twice
    without getting the ball back, so of two such passes in a row the better known one stays."""
    known = ("needs_review", "auto", "rewatched", "fixed")
    out: list[Event] = []
    for event in sorted(events, key=lambda e: e.t):
        last = out[-1] if out else None
        if (
            last
            and event.type == last.type == "pass"
            and None not in (event.track, event.to_track)
            and (event.track, event.to_track) == (last.track, last.to_track)
            and event.t - last.t <= _AGAIN_S
            and not event.status == last.status == "fixed"  # the owner's word
        ):
            if known.index(event.status) > known.index(last.status):
                out[-1] = event
            continue
        out.append(event)
    return out
