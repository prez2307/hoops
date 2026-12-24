"""Loads a play fixture into the domain types."""

import json
from pathlib import Path
from typing import Any

from film.domain.types import BallPoint, Position, Track

Play = tuple[
    dict[int, list[Position]],
    list[BallPoint],
    list[Track],
    dict[str, tuple[float, float, float]],
]


def _position(row: dict[str, Any]) -> Position:
    img = row["img"]
    return Position(**{**row, "img": None if img is None else (img[0], img[1])})


def load(name: str) -> Play:
    data = json.loads((Path(__file__).parent / "fixtures" / name).read_text(encoding="utf-8"))
    people = {int(i): [_position(row) for row in rows] for i, rows in data["people"].items()}
    ball = [BallPoint(**row) for row in data["ball"]]
    tracks = [Track(**row) for row in data["tracks"]]
    rims = {end: (x, y, z) for end, (x, y, z) in data["rims"].items()}
    return people, ball, tracks, rims
