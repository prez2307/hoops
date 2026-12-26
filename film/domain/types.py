"""Shared records. Times are seconds, court positions and errors are feet, img is pixels."""

from dataclasses import dataclass
from typing import Literal

Side = Literal["home", "away", "ref", "other"]
BoxKind = Literal["player", "referee", "ball", "number", "rim", "printed"]
BallState = Literal["held", "dribble", "pass", "shot", "loose", "unknown"]
EventType = Literal["pass", "steal", "shot", "rebound", "turnover", "whistle"]
EventResult = Literal["make", "miss"]
EventStatus = Literal["auto", "rewatched", "needs_review", "fixed"]


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    kind: BoxKind


@dataclass(frozen=True)
class Position:
    t: float
    track: int
    x: float
    y: float
    err_ft: float
    on_floor: bool
    seen: bool
    img: tuple[float, float] | None  # None when the player is not in the picture


@dataclass(frozen=True)
class BallPoint:
    t: float
    x: float
    y: float
    z: float | None
    err_ft: float
    state: BallState
    holder: int | None  # track id
    seen: bool


@dataclass(frozen=True)
class Track:
    id: int
    side: Side
    number: str | None
    player_id: int | None


@dataclass(frozen=True)
class Event:
    id: int
    t: float
    type: EventType
    side: Side
    track: int | None  # whose circle it is, when that is known
    result: EventResult | None
    value: int | None
    x: float | None
    y: float | None
    to_track: int | None
    confidence: float
    status: EventStatus
    # The shirts Astra read. They say who it was even when no circle carries that number.
    number: str | None = None
    to_number: str | None = None


@dataclass(frozen=True)
class Possession:
    id: int
    start: float
    end: float
    offense: Side
    defense: Side
    event_ids: list[int]
    result: str | None


@dataclass(frozen=True)
class AnchorPoint:
    id: str
    side: str
    number: str | None
    px: tuple[float, float]
    sure: bool


@dataclass(frozen=True)
class Anchor:
    t: float
    players: list[AnchorPoint]
    ball: tuple[float, float] | None
    holder: str | None = None  # id of the player with the ball; None when loose or unclear
