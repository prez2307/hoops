"""What the browser needs to draw one possession, and the files the pipeline leaves for it.

Imports only the domain, so the pipeline's last step can use it without pulling in the web app.
"""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from film.domain.types import (
    BallPoint,
    BallState,
    Event,
    EventResult,
    EventStatus,
    EventType,
    Position,
    Possession,
    Side,
    Track,
)

# "none" is the owner's answer "nothing happened here". It is saved on the event, because a
# deleted event would come back the next time the events step runs.
FixedType = EventType | Literal["none"]


def browser_key(game_id: int) -> str:
    """The H.264 copy that plays in the app. Write it elsewhere and rename: here means finished."""
    return f"games/{game_id}/browser.mp4"


def replay_key(game_id: int, possession_id: int) -> str:
    """One possession's to_replay(...).model_dump_json()."""
    return f"games/{game_id}/replays/{possession_id}.json"


class ReplayPlayer(BaseModel):
    track: int
    number: str | None
    side: Side
    # t, x, y, error in feet, seen, image x, image y (null when out of the picture)
    path: list[tuple[float, float, float, float, bool, float | None, float | None]]


class ReplayEvent(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    t: float
    type: FixedType
    side: Side | None
    track: int | None
    result: EventResult | None
    value: int | None
    x: float | None
    y: float | None
    to_track: int | None
    confidence: float | None
    status: EventStatus


class Replay(BaseModel):
    start: float
    end: float
    offense: Side | None
    size: tuple[int, int]  # width and height of the picture the image positions were measured in
    players: list[ReplayPlayer]
    # t, x, y, height (null when unknown), state, track holding it, seen
    ball: list[tuple[float, float, float, float | None, BallState, int | None, bool]]
    events: list[ReplayEvent]


def _within[T](
    points: Sequence[T], time: Callable[[T], float], start: float, end: float
) -> list[T]:
    """Points from start to end, plus one on each side so the edges can be drawn between them."""
    lo = max(0, bisect_right(points, start, key=time) - 1)
    hi = bisect_left(points, end, key=time) + 1
    return list(points[lo:hi])


def to_replay(
    possession: Possession,
    people: dict[int, list[Position]],
    ball: list[BallPoint],
    tracks: list[Track],
    events: list[Event],
    size: tuple[int, int],
) -> Replay:
    """size is the original video's width and height, as displayed. Points must be in time order."""
    start, end = possession.start, possession.end
    players = []
    for track in tracks:
        if track.side not in ("home", "away"):
            continue
        path = _within(people.get(track.id, []), lambda p: p.t, start, end)
        if any(start <= p.t <= end for p in path):
            rows = [
                (
                    round(p.t, 4),
                    round(p.x, 2),
                    round(p.y, 2),
                    round(p.err_ft, 2),
                    p.seen,
                    None if p.img is None else round(p.img[0], 1),
                    None if p.img is None else round(p.img[1], 1),
                )
                for p in path
            ]
            players.append(
                ReplayPlayer(track=track.id, number=track.number, side=track.side, path=rows)
            )
    return Replay(
        start=start,
        end=end,
        offense=possession.offense,
        size=size,
        players=players,
        ball=[
            (
                round(b.t, 4),
                round(b.x, 2),
                round(b.y, 2),
                None if b.z is None else round(b.z, 2),
                b.state,
                b.holder,
                b.seen,
            )
            for b in _within(ball, lambda b: b.t, start, end)
        ],
        events=[
            ReplayEvent.model_validate(e)
            for e in sorted(events, key=lambda e: e.t)
            if e.id in possession.event_ids
        ],
    )
