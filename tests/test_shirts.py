"""Teams from how light the shirts are, on painted players."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from film.domain.types import Box, Position
from film.vision.shirts import shirt_sides
from tests.test_video import write

TIMES = [i / 10 for i in range(20)]
Shirt = int | tuple[int, int]  # its grey, or one for each half of the video


def told(tmp_path: Path, shirts: list[Shirt], whistle: int = -1, away: int = -1) -> dict[int, str]:
    """The sides of players side by side. `whistle` is a referee, `away` stands off the court."""

    def box(i: int) -> tuple[int, int, int, int]:
        return 20 + 60 * i, 100, 60 + 60 * i, 220

    def paint(frame: int) -> np.ndarray:
        out = np.full((360, 640, 3), 120, np.uint8)
        for i, shirt in enumerate(shirts):
            grey = shirt if isinstance(shirt, int) else shirt[2 * frame // len(TIMES)]
            x1, y1, x2, y2 = box(i)
            cv2.rectangle(out, (x1, y1), (x2, y2), (grey, grey, grey), -1)
        return out

    video = write(tmp_path / "shirts.mp4", TIMES, paint)
    kinds = ["referee" if i == whistle else "player" for i in range(len(shirts))]
    boxes = {t: [Box(*box(i), 0.9, kind) for i, kind in enumerate(kinds)] for t in TIMES}  # type: ignore[arg-type]
    people = {
        i: [
            Position(t, i, -8.0 if i == away else 20.0, 25.0, 1.0, True, True, (40.0 + 60 * i, 220))
            for t in TIMES
        ]
        for i in range(len(shirts))
    }
    return dict(shirt_sides(video, [(0.0, 2.0)], boxes, people))


def test_light_is_home_and_dark_is_away(tmp_path: Path) -> None:
    found = told(tmp_path, [230, 220, 235, 40, 30, 50])
    assert found == {0: "home", 1: "home", 2: "home", 3: "away", 4: "away", 5: "away"}


@pytest.mark.parametrize("odd", [130, (230, 40)])
def test_an_unclear_shirt_gets_no_side(tmp_path: Path, odd: Shirt) -> None:
    """Grey between the teams, or a track that went from one player to another."""
    found = told(tmp_path, [230, 225, 220, 40, 35, 30, odd])
    assert found == {0: "home", 1: "home", 2: "home", 3: "away", 4: "away", 5: "away"}


def test_a_referee_and_who_stands_off_the_court_get_no_side(tmp_path: Path) -> None:
    assert set(told(tmp_path, [230, 225, 40, 35, 30, 235], whistle=4, away=5)) == {0, 1, 2, 3}


def test_shirts_that_are_all_alike_say_nothing(tmp_path: Path) -> None:
    assert told(tmp_path, [120, 125, 90, 95]) == {}
