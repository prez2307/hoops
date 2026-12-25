"""High school court in feet: x 0..84 along it, y 0 (far sideline) to 50 (near), z up."""

import math
from dataclasses import dataclass
from typing import Literal

End = Literal["left", "right"]
Zone = Literal["rim", "paint", "midrange", "corner3", "arc3"]
Point = tuple[float, float, float]


@dataclass(frozen=True)
class Court:
    length: float = 84.0
    width: float = 50.0
    three: float = 19.75
    lane: float = 12.0
    ft_line: float = 19.0
    board_bottom: float = 9.5
    board_height: float = 3.5


_COURT = Court()
_MID = _COURT.width / 2
_RIM_IN = 5.25  # rim centre from the baseline
_RIM_HEIGHT = 10.0
_BOARD_IN = 4.0  # backboard face from the baseline
_BOARD_WIDTH = 6.0
_FT_CIRCLE = 6.0
_RIM_ZONE = 4.0


def _from_baseline(x: float, end: End, length: float = _COURT.length) -> float:
    """Distance from an end's baseline; its own inverse, so it also places points."""
    return x if end == "left" else length - x


def rim(end: End) -> Point:
    return (_from_baseline(_RIM_IN, end), _MID, _RIM_HEIGHT)


def _end_marks(end: End, court: Court) -> dict[str, Point]:
    mid = court.width / 2

    def at(depth: float, y: float, z: float = 0.0) -> Point:
        return (_from_baseline(depth, end, court.length), y, z)

    lane_far, lane_near = mid - court.lane / 2, mid + court.lane / 2
    marks = {
        "lane_far": at(0.0, lane_far),
        "lane_near": at(0.0, lane_near),
        "ft_far": at(court.ft_line, lane_far),
        "ft_near": at(court.ft_line, lane_near),
        "corner_far": at(0.0, 0.0),
        "corner_near": at(0.0, court.width),
        "arc_top": at(_RIM_IN + court.three, mid),
        "ft_circle_top": at(court.ft_line + _FT_CIRCLE, mid),
        "rim": at(_RIM_IN, mid, _RIM_HEIGHT),
    }
    top = court.board_bottom + court.board_height
    for side, y in (("far", mid - _BOARD_WIDTH / 2), ("near", mid + _BOARD_WIDTH / 2)):
        marks[f"board_{side}_top"] = at(_BOARD_IN, y, top)
        marks[f"board_{side}_bottom"] = at(_BOARD_IN, y, court.board_bottom)
    return {f"{end}_{name}": point for name, point in marks.items()}


def landmarks(court: Court) -> dict[str, Point]:
    return {
        **_end_marks("left", court),
        **_end_marks("right", court),
        "half_far": (court.length / 2, 0.0, 0.0),
        "half_near": (court.length / 2, court.width, 0.0),
    }


LANDMARKS: dict[str, Point] = landmarks(_COURT)


def shot_value(x: float, y: float, end: End) -> tuple[int, float]:
    """2 or 3 for a shot at this end's rim, and signed feet outside the three-point line."""
    along = _from_baseline(x, end) - _RIM_IN
    across = y - _MID
    # Beside the basket the line runs straight to the baseline, not on round the arc.
    distance = abs(across) if along < 0 else math.hypot(along, across)
    margin = distance - _COURT.three
    return (3 if margin > 0 else 2), margin


def zone(x: float, y: float, end: End) -> Zone:
    depth = _from_baseline(x, end)
    across = abs(y - _MID)
    if math.hypot(depth - _RIM_IN, across) <= _RIM_ZONE:
        return "rim"
    if shot_value(x, y, end)[0] == 3:
        return "corner3" if depth < _RIM_IN else "arc3"
    if depth <= _COURT.ft_line and across <= _COURT.lane / 2:
        return "paint"
    return "midrange"
