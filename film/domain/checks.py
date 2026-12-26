"""Picks what of Astra's log needs a second look, and applies its answer."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from film.domain.types import Event, EventResult, EventType, Side, Track

SURE = 0.6  # confidence below this is doubtful
_AGAIN_S = 3.0  # within this, a pass back would have been noticed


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


_QUESTIONS: dict[EventType, str] = {
    "pass": "Who passed to whom?",
    "steal": "Was it a steal, and by whom?",
    "shot": "Who shot, and did it go in?",  # assists come from the pass before a make
    "rebound": "Who got the rebound?",
    "turnover": "Was it a turnover, and by whom?",
    "whistle": "What was the whistle for?",
}


def doubtful(event: Event) -> str | None:
    """The question for a second look, or None. Each event gets one look, and only where Astra was
    not sure or left something out: of what it was sure of, a second look spoils more than it
    mends."""
    if event.status != "auto":
        return None
    missing = (
        (event.type != "whistle" and event.number is None)
        or (event.type == "pass" and event.to_number is None)
        or (event.type == "shot" and None in (event.result, event.value))
    )
    return _QUESTIONS[event.type] if missing or event.confidence < SURE else None


def _shirt(now: Track, side: Side, track: int | None, number: str | None) -> str | None:
    """The number of the player a second look points at. When nobody could read it on his circle,
    the one Astra wrote down stays, unless it belongs to somebody else who was there."""
    return now.number or (number if now.side == side and track in (None, now.id) else None)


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
        after = replace(
            after,
            side=passer.side,
            track=passer.id,
            number=_shirt(passer, event.side, event.track, event.number),
            to_track=shooter.id,
            to_number=_shirt(shooter, event.side, event.to_track, event.to_number),
        )
    elif shooter:
        after = replace(
            after,
            side=shooter.side,
            track=shooter.id,
            number=_shirt(shooter, event.side, event.track, event.number),
        )
    elif event.type != "whistle":
        return unsure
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
