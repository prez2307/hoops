"""A made-up 70 s game: painted rectangles, a detector that knows them, and an Astra that answers
from the script. Every picture carries its frame number as bars along the top, so both can tell
which moment they are looking at."""

import hashlib
import math
import re
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel

from film.domain.court import LANDMARKS
from film.domain.types import Box
from film.models import codex
from film.models.codex import LABEL_PX
from film.vision.camera import Lens, View, to_pixel
from film.vision.video import Image
from tests.gym import HOME, SMALL, look, photograph
from tests.test_video import write

FPS, SECONDS = 10, 70
TIMES = [i / FPS for i in range(FPS * SECONDS)]
W, H = SMALL
FOCAL = 0.75 * W
ROT = look(HOME, (18.0, 24.0, 3.0))
LENS = Lens(HOME, 0.0, SMALL)
CAMERA = View(0.0, LENS, FOCAL, ROT, True, 0.2)

SPOTS = {
    "11": (30.0, 10.0),
    "12": (34.0, 25.0),
    "13": (30.0, 40.0),
    "14": (16.0, 14.0),
    "15": (14.0, 36.0),
    "21": (22.0, 12.0),
    "22": (25.0, 25.0),
    "23": (22.0, 38.0),
    "24": (9.0, 20.0),
    "25": (8.0, 32.0),
}
RIM = LANDMARKS["left_rim"]
# Who has the ball, and until when. What is between two holds is a flight; a shot goes by the rim.
HOLDS = [
    ("11", 0.0, 14.0),
    ("12", 14.7, 22.0),
    ("21", 25.0, 34.0),
    ("22", 34.7, 44.0),
    ("13", 44.6, 55.0),
    ("24", 57.0, 64.0),
    ("11", 64.7, 70.0),
]
SHOTS = {22.0: 23.1, 55.0: 56.1}  # release, and when it is at the rim
# time, type, team, player, receiver, result, value
Said = tuple[float, str, str, str, str | None, str | None, int | None]
LOG: list[Said] = [
    (14.4, "pass", "light", "11", "12", None, None),
    (22.0, "shot", "light", "12", None, "make", 3),
    (34.4, "pass", "dark", "21", "22", None, None),
    (44.6, "steal", "light", "13", None, None, None),
    (55.0, "shot", "light", "13", None, "miss", 3),
    (57.0, "rebound", "dark", "24", None, None, None),
    (64.0, "turnover", "dark", "24", None, None, None),
]


def feet(number: str, t: float) -> tuple[float, float]:
    x, y = SPOTS[number]
    return x + 0.4 * math.sin(t + int(number)), y + 0.4 * math.cos(0.7 * t + int(number))


def holder(t: float) -> str | None:
    return next((who for who, a, b in HOLDS if a <= t <= b), None)


def _throw(a: Any, b: Any, start: float, end: float, t: float) -> tuple[float, float, float]:
    part, long = (t - start) / (end - start), end - start
    x, y, z = np.array(a) + (np.array(b) - a) * part
    return float(x), float(y), float(z + 16.085 * long**2 * part * (1 - part))


def ball(t: float) -> tuple[float, float, float]:
    who = holder(t)
    if who:
        return (*feet(who, t), 3.5)
    before = max((h for h in HOLDS if h[2] < t), key=lambda h: h[2])
    after = min((h for h in HOLDS if h[1] > t), key=lambda h: h[1])
    a, b = (*feet(before[0], before[2]), 6.0), (*feet(after[0], after[1]), 4.0)
    rim = SHOTS.get(before[2])
    if rim is None:
        return _throw(a, b, before[2], after[1], t)
    if t <= rim:
        return _throw(a, RIM, before[2], rim, t)
    return _throw(RIM, b, rim, after[1], t)


def pixel(xyz: tuple[float, float, float]) -> tuple[float, float]:
    return to_pixel(CAMERA, xyz)


def body(number: str, t: float) -> tuple[float, float, float, float]:
    x, y = feet(number, t)
    left, right = pixel((x - 1, y, 0.0)), pixel((x + 1, y, 0.0))
    return left[0], pixel((x, y, 6.2))[1], right[0], pixel((x, y, 0.0))[1]


def in_order(t: float) -> list[str]:
    """Shirt numbers from the left of the picture to the right."""
    return sorted(SPOTS, key=lambda n: pixel((*feet(n, t), 0.0))[0])


def paint(back: Image, i: int) -> Image:
    t = TIMES[i]
    out = back.copy()
    for number in sorted(SPOTS, key=lambda n: SPOTS[n][1]):
        x1, y1, x2, y2 = (round(v) for v in body(number, t))
        colour = (235, 235, 235) if number < "20" else (60, 30, 20)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, -1)
    x, y = pixel(ball(t))
    cv2.circle(out, (round(x), round(y)), 4, (30, 120, 240), -1)
    for bit in range(10):
        out[:16, bit * W // 10 : (bit + 1) * W // 10] = 255 * (i >> bit & 1)
    return out


def film(folder: Path) -> Path:
    back = photograph(HOME, FOCAL, ROT)
    return write(folder / "game.mp4", TIMES, lambda i: paint(back, i))


def when(image: Image) -> float:
    """The moment a picture, or a shrunken one, was filmed."""
    row, width = image[max(1, 8 * image.shape[1] // W)], image.shape[1]
    bits = [row[(2 * bit + 1) * width // 20].mean() > 128 for bit in range(10)]
    return TIMES[sum(on << bit for bit, on in enumerate(bits))]


class FakeDetector:
    def __init__(self) -> None:
        self.at: list[float] = []  # every moment people were looked for
        self.stop_at = math.inf

    def people(self, frame: Image) -> list[Box]:
        t = when(frame)
        if t >= self.stop_at:
            raise KeyboardInterrupt
        self.at.append(t)
        return [Box(*body(n, t), 0.9, "player") for n in SPOTS]

    def ball(self, frame: Image, near: Any, everywhere: bool = False) -> list[Box]:
        x, y = pixel(ball(when(frame)))
        return [Box(x - 4, y - 4, x + 4, y + 4, 0.8, "ball")]

    def details(self, frame: Image) -> list[Box]:
        return []

    def ankles(self, frame: Image) -> list[Any]:
        t = when(frame)
        out = []
        for n in SPOTS:
            x1, _, x2, y2 = body(n, t)
            out.append((((x1 * 2 + x2) / 3, y2), ((x1 + x2 * 2) / 3, y2), 0.9))
        return out


def cells(sheet: Image, columns: int) -> Iterator[Image]:
    """The pictures of a sheet, without their labels."""
    width = sheet.shape[1] // columns
    tall = width * H // W
    for top in range(LABEL_PX, sheet.shape[0], tall + LABEL_PX):
        for column in range(columns):
            cell = sheet[top : top + tall, column * width : (column + 1) * width]
            if cell[tall // 2 :].max() > 30:  # not the empty end of the last row
                yield cell


class FakeAstra:
    """Stands in for codex.ask."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.asked: list[tuple[str, str]] = []  # what was wanted, and a hash of the question
        self.seen: list[tuple[str, float]] = []  # what was wanted, and each moment shown for it
        self.looked: list[str] = []  # a hash for each event that was looked at again
        self.rims = 0  # of those, how many had the ring close up
        self.dead: list[tuple[float, float]] = []
        self.no_court = False
        self.refuse: dict[int, Exception] = {}  # by how many questions came before
        self.silent: set[str] = set()  # what gets no answer
        self.down_for = 0  # questions still to go without an answer
        self.log_until = math.inf  # stretches that begin later are not written down
        self.checks_limit: Exception | None = None  # raised once
        self.empty: set[int] = set()  # which looks, by their first moment, come back empty

    def ask(self, prompt: str, images: list[Path], schema: type[BaseModel]) -> Any:
        with self.lock:
            problem = self.refuse.pop(len(self.asked), None)
            if problem:
                raise problem
            facts = prompt.encode() + b"".join(image.read_bytes() for image in images)
            if schema.__name__ == "Checks" and self.checks_limit:
                problem, self.checks_limit = self.checks_limit, None
                raise problem
            if self.down_for:
                self.down_for -= 1
                return None
            self.asked.append((schema.__name__, hashlib.sha256(facts).hexdigest()))
        if schema.__name__ in self.silent:
            return None
        pictures = [np.asarray(cv2.imread(str(image)), np.uint8) for image in images]
        answer, times = getattr(self, schema.__name__)(prompt, pictures)
        if schema.__name__ == "PlayLog" and times[0] >= self.log_until:
            return None
        with self.lock:
            self.seen += [(schema.__name__, t) for t in times]
        return schema.model_validate(answer)

    def count(self, what: str) -> int:
        return sum(name == what for name, _ in self.asked)

    def PlaySheet(self, prompt: str, pictures: list[Image]) -> tuple[Any, list[float]]:
        times = [when(cell) for cell in cells(pictures[0], 5)]
        frames = [
            {"frame": i, "state": "dead" if any(a <= t <= b for a, b in self.dead) else "live"}
            for i, t in enumerate(times)
        ]
        return {"frames": frames, "scoreboard": None}, []

    def CourtPoints(self, prompt: str, pictures: list[Image]) -> tuple[Any, list[float]]:
        found = {name: pixel(xyz) for name, xyz in LANDMARKS.items()}
        points = [
            {"name": n, "x": x, "y": y, "sure": True}
            for n, (x, y) in found.items()
            if 0 <= x < W and 0 <= y < H and not self.no_court
        ]
        return {"points": points}, [when(pictures[0])]

    def Anchors(self, prompt: str, pictures: list[Image]) -> tuple[Any, list[float]]:
        times = [when(picture) for picture in pictures]
        if int(times[0]) in self.empty:
            return {"frames": []}, []
        # Ids mean something only inside one request.
        ids = {n: f"P{(int(n) * 7 + int(times[0] * 10)) % 97}" for n in SPOTS}
        frames = []
        for i, t in enumerate(times):
            x, y = pixel(ball(t))
            players = []
            for n in SPOTS:
                foot = pixel((*feet(n, t), 0.0))
                team = "light" if n < "20" else "dark"
                players.append(
                    {"id": ids[n], "team": team, "number": n, "sure": True}
                    | {"foot_x": foot[0], "foot_y": foot[1]}
                )
            has = holder(t)
            frames.append(
                {"frame": i, "ball": {"x": x, "y": y}, "players": players}
                | {"holder": ids[has] if has else None}
            )
        return {"frames": frames}, times

    def PlayLog(self, prompt: str, pictures: list[Image]) -> tuple[Any, list[float]]:
        times = [when(cell) for picture in pictures for cell in cells(picture, 4)]
        events = []
        for t, kind, team, player, to, result, value in LOG:
            if times[0] <= t <= times[-1]:
                frame = min(range(len(times)), key=lambda i: abs(times[i] - t))
                events.append(
                    {"frame": frame, "type": kind, "team": team, "player": player}
                    | {"to_player": to, "result": result, "value": value, "sure": True}
                )
        return {"events": events}, times

    def Checks(self, prompt: str, pictures: list[Image]) -> tuple[Any, list[float]]:
        """One request about a few events, each with pictures of its own."""
        times: list[float] = []
        events = []
        for part in re.split(r"\nEvent ", prompt)[1:]:
            told = re.match(
                r"(\d+), pictures? (\d+)(?: and (\d+))?:\nWe think there was a (\w+)"
                r" at about frame (\d+)",
                part,
            )
            assert told
            picture = pictures[int(told[2])]
            shown = [when(cell) for cell in cells(picture, 3)]
            times += shown
            with self.lock:
                self.looked.append(hashlib.sha256(picture.tobytes()).hexdigest())
                self.rims += told[3] is not None
            middle, kind = shown[int(told[5])], told[4]
            same = [said for said in LOG if said[1] == kind]
            _, _, _, player, to, result, value = min(same, key=lambda one: abs(one[0] - middle))
            letters = {n: chr(ord("A") + i) for i, n in enumerate(in_order(middle))}
            answer = {
                "event": int(told[1]),
                "shooter": letters[to if to else player],
                "made": result == "make" if result else None,
                "value": value,
                "passer": letters[player] if to else None,
                "sure": True,
            }
            events.append(answer)
        return {"events": events}, times


def limit(retry_at: datetime | None) -> codex.PlanLimit:
    return codex.PlanLimit("the ChatGPT plan is used up", retry_at)
