"""A made-up camera and gym for the camera tests."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from film.domain.court import LANDMARKS, Court, Point, landmarks
from film.domain.types import Box
from film.vision.camera import Lens, View, to_floor, to_pixel
from film.vision.video import Image
from tests.test_video import write

Marks = dict[str, tuple[float, float]]
Reading = dict[str, tuple[float, float, bool]]

# --- A made-up camera, with its own projection so the tests do not check the code with itself.


def look(position: np.ndarray, target: tuple[float, float, float], roll: float = 0.0) -> np.ndarray:
    ahead = np.array(target) - position
    ahead = ahead / np.linalg.norm(ahead)
    right = np.array([-ahead[1], ahead[0], 0.0]) / math.hypot(ahead[0], ahead[1])
    down = np.cross(right, ahead)
    tilt = np.array(
        [[math.cos(roll), math.sin(roll), 0], [-math.sin(roll), math.cos(roll), 0], [0, 0, 1]]
    )
    return np.asarray(tilt @ np.stack([right, down, ahead]))


@dataclass
class Cam:
    position: np.ndarray = field(default_factory=lambda: np.array([42.0, 75.0, 14.0]))
    size: tuple[int, int] = (1920, 1080)
    k1: float = 0.0
    court: Court = field(default_factory=Court)
    # (seconds, focal length as a share of the width, where it points, roll)
    shots: tuple[tuple[float, float, tuple[float, float, float], float], ...] = (
        (10.0, 0.95, (12.0, 25.0, 4.0), 0.01),
        (60.0, 1.10, (16.0, 24.0, 4.0), 0.0),
        (90.0, 0.90, (20.0, 26.0, 3.0), -0.01),
        (200.0, 1.05, (72.0, 25.0, 4.0), 0.01),
        (260.0, 0.95, (66.0, 24.0, 4.0), 0.0),
        (300.0, 1.00, (70.0, 26.0, 3.0), 0.0),
    )

    def truth(self) -> dict[float, View]:
        lens = Lens(self.position, self.k1, self.size)
        return {
            t: View(t, lens, f * self.size[0], look(self.position, at, roll), True, 0.0)
            for t, f, at, roll in self.shots
        }

    def pixel(self, view: View, xyz: tuple[float, float, float]) -> tuple[float, float] | None:
        x, y, z = view.rot @ (np.array(xyz) - self.position)
        if z <= 0:
            return None
        a, b = x / z, y / z
        bend = 1 + self.k1 * (a * a + b * b)
        px = view.f * bend * a + self.size[0] / 2
        py = view.f * bend * b + self.size[1] / 2
        inside = 0 <= px < self.size[0] and 0 <= py < self.size[1]
        return (px, py) if inside else None

    def marks(
        self, without: list[str] | None = None, noise: float = 1.0, seed: int = 3
    ) -> dict[float, Marks]:
        rng = np.random.default_rng(seed)
        out: dict[float, Marks] = {}
        for t, view in self.truth().items():
            out[t] = {}
            for name, xyz in landmarks(self.court).items():
                spot = self.pixel(view, xyz)
                if spot and name not in (without or []):
                    dx, dy = rng.normal(0, noise, 2)
                    out[t][name] = (spot[0] + dx, spot[1] + dy)
        return out


def feet_off_rim(views: dict[float, View], cam: Cam, name: str) -> float:
    """How far to the side of the true rim the solved camera looks, at the rim's distance."""
    worst = 0.0
    for t, view in cam.truth().items():
        true = cam.pixel(view, LANDMARKS[name])
        if true:
            distance = float(np.linalg.norm(cam.position - LANDMARKS[name]))
            miss = math.dist(true, to_pixel(views[t], LANDMARKS[name]))
            worst = max(worst, miss * distance / view.f)
    assert worst > 0
    return worst


def floor_miss(solved: View, true: View) -> float:
    """Largest court error over the floor this picture shows, in feet."""
    width, height = true.lens.size
    worst = 0.0
    for x in range(2, 84, 8):
        for y in range(2, 50, 8):
            px = to_pixel(true, (x, y, 0.0))
            if 0 <= px[0] < width and 0 <= px[1] < height:
                worst = max(worst, math.dist(to_floor(solved, px), (x, y)))
    return worst


# --- A made-up gym on video: floor, two boards and three textured walls

SMALL = (640, 360)
SWEEP = 7.0  # seconds from one end to the other and back


def texture(width: int, height: int, seed: int) -> Image:
    rng = np.random.default_rng(seed)
    out = np.zeros((height, width, 3))
    for cell, weight in ((8, 0.5), (24, 0.5)):
        coarse = rng.integers(0, 255, (height // cell + 2, width // cell + 2, 3)).astype(np.uint8)
        out += weight * cv2.resize(coarse, (width, height), interpolation=cv2.INTER_NEAREST)
    return out.astype(np.uint8)


WHITE = (245, 245, 245)


def painted_floor(
    lane: float = 12.0,
    extra: tuple[float, ...] = (),
    white: tuple[int, int, int] = WHITE,
    threes: tuple[float, ...] = (19.75,),
) -> Image:
    """124 x 74 ft from (-20, -12) at 12 pixels a foot, with extra lines across at some x."""
    k = 12
    img = np.full((74 * k, 124 * k, 3), (120, 165, 200), np.uint8)
    img = cv2.add(img, texture(img.shape[1], img.shape[0], 9) // 12).astype(np.uint8)

    def at(x: float, y: float) -> tuple[int, int]:
        return round((x + 20) * k), round((y + 12) * k)

    far, near = 25 - lane / 2, 25 + lane / 2
    for x in extra:
        cv2.line(img, at(x, 0), at(x, 50), white, 4)
    cv2.rectangle(img, at(0, 0), at(84, 50), white, 4)
    cv2.line(img, at(42, 0), at(42, 50), white, 4)
    cv2.circle(img, at(42, 25), 6 * k, white, 4)
    for x, way in ((0.0, 1), (84.0, -1)):
        cv2.rectangle(
            img, at(x, far), at(x + way * 19, near), (130, 60, 40) if white == WHITE else white, -1
        )
        cv2.rectangle(img, at(x, far), at(x + way * 19, near), white, 4)
        turn = 0 if way == 1 else 180
        for three in threes:
            size = (round(three * k), round(three * k))
            cv2.ellipse(img, at(x + way * 5.25, 25), size, turn, -90, 90, white, 4)
            for y in (25 - three, 25 + three):
                cv2.line(img, at(x, y), at(x + way * 5.25, y), white, 4)
        cv2.ellipse(img, at(x + way * 19, 25), (6 * k, 6 * k), turn, -90, 90, white, 4)
    return img


def _board() -> Image:
    img = np.full((42, 72, 3), 235, np.uint8)
    cv2.rectangle(img, (0, 0), (71, 41), (40, 40, 160), 3)
    return img


# (picture, corner, unit vectors of its columns and rows, pixels per foot)
Plane = tuple[Image, np.ndarray, np.ndarray, np.ndarray, float]
X, Y, Z = np.eye(3)
PLANES: list[Plane] = [
    (painted_floor(), np.float32([-20, -12, 0]), X, Y, 12),
    (texture(124 * 8, 30 * 8, 1), np.float32([-20, -12, 30]), X, -Z, 8),
    (texture(74 * 8, 30 * 8, 2), np.float32([-20, -12, 30]), Y, -Z, 8),
    (texture(74 * 8, 30 * 8, 3), np.float32([104, -12, 30]), Y, -Z, 8),
    (_board(), np.float32([4, 22, 13]), Y, -Z, 12),
    (_board(), np.float32([80, 22, 13]), Y, -Z, 12),
]


def photograph(
    position: np.ndarray, f: float, rot: np.ndarray, floor: Image | None = None
) -> Image:
    width, height = SMALL
    u, v = np.meshgrid(np.arange(width) - width / 2, np.arange(height) - height / 2)
    rays = np.stack([u / f, v / f, np.ones_like(u)], -1).astype(np.float32) @ np.float32(rot)
    position = np.asarray(position, np.float32)
    out = np.zeros((height, width, 3), np.uint8)
    nearest = np.full((height, width), np.inf, np.float32)
    for picture, corner, *axes, scale in PLANES:
        if picture is PLANES[0][0] and floor is not None:
            picture = floor
        across, down = np.float32(axes)
        normal = np.cross(across, down)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.nan_to_num(
                (corner - position) @ normal / (rays @ normal), posinf=1e6, neginf=-1e6
            )
        spot = position + depth[..., None] * rays - corner
        a, b = spot @ across * scale, spot @ down * scale
        hit = (depth > 0) & (depth < nearest)
        hit &= (a >= 0) & (b >= 0) & (a < picture.shape[1] - 1) & (b < picture.shape[0] - 1)
        painted = cv2.remap(picture, a.astype(np.float32), b.astype(np.float32), cv2.INTER_LINEAR)
        out[hit] = painted[hit]
        nearest[hit] = depth[hit]
    return out


@dataclass
class CamVideo:
    path: Path
    truth: dict[float, View]
    people: Callable[[float], list[Box]]
    thumbs: dict[float, np.ndarray]

    def at(self, image: Image) -> float:
        """The time of the frame that looks like this."""
        thumb = image[::16, ::16].astype(int)
        return min(self.thumbs, key=lambda t: float(np.abs(self.thumbs[t] - thumb).sum()))

    def read(self, image: Image, places: dict[str, Point] = LANDMARKS) -> Reading:
        """What a perfect reader would say, given where it believes each mark to be."""
        view = self.truth[self.at(image)]
        spots = {name: to_pixel(view, xyz) for name, xyz in places.items()}
        return {
            name: (x, y, True)
            for name, (x, y) in spots.items()
            if 0 <= x < SMALL[0] and 0 <= y < SMALL[1]
        }

    def near(self, t: float) -> View:
        return self.truth[min(self.truth, key=lambda other: abs(other - t))]


def film(
    folder: Path,
    seconds: float,
    position: Callable[[float], np.ndarray],
    fps: int = 10,
    floor: Image | None = None,
    on_arc: int = 0,
    printed: Image | None = None,
    zoom: float = 1.0,
    blurred: bool = False,
) -> CamVideo:
    """The camera sweeps from one end to the other and back, with players in the way.

    `on_arc` more of them stand on each three-point line, moving a few feet along it. `printed` is
    drawn on every picture in the bottom left corner, like the score in a broadcast. `blurred`
    smears each picture as far as the camera turns in half a frame.
    """
    times = [i / fps for i in range(round(seconds * fps))]
    truth: dict[float, View] = {}
    pictures: list[Image] = []
    boxes: dict[float, list[Box]] = {}
    for t in times:
        where = position(t)
        x = 42 - 26 * math.cos(2 * math.pi * t / SWEEP)
        f = zoom * SMALL[0] * (0.95 + 0.1 * math.sin(t))
        view = View(t, Lens(where, 0.0, SMALL), f, look(where, (x, 24.0, 3.0)), True, 0.0)
        truth[t] = view
        picture = photograph(where, f, view.rot, floor)
        boxes[t] = []
        feet = [(x - 14 + 4 * i + 2 * math.sin(t + i), 12.0 + 4 * i) for i in range(8)]
        for i in range(on_arc):
            turn = math.pi * ((i + 0.5) / on_arc - 0.5) + 0.15 * math.sin(t + i)
            out, y = 5.25 + 19.75 * math.cos(turn), 25 + 19.75 * math.sin(turn)
            feet += [(out, y), (84 - out, y)]
        for i, foot in enumerate(feet):
            (x1, y1), (x2, y2) = (
                to_pixel(view, (foot[0] - 1, foot[1], 6)),
                to_pixel(view, (foot[0] + 1, foot[1], 0)),
            )
            colour = (40 * i % 255, 200, 30 * i)
            cv2.rectangle(picture, (int(x1), int(y1)), (int(x2), int(y2)), colour, -1)
            boxes[t].append(Box(x1, y1, x2, y2, 0.9, "player"))
        if printed is not None:
            picture[-10 - printed.shape[0] : -10, 10 : 10 + printed.shape[1]] = printed
        if blurred:
            speed = 26 * 2 * math.pi / SWEEP * abs(math.sin(2 * math.pi * t / SWEEP))  # ft/s
            smear = round(speed / math.dist(where[:2], (x, 24.0)) * f / fps / 2)
            picture = np.asarray(cv2.blur(picture, (max(1, smear), 1)), np.uint8)
        pictures.append(picture)
    path = write(folder / "game.mp4", times, lambda i: pictures[i])

    thumbs = {t: p[::16, ::16].astype(int) for t, p in zip(times, pictures, strict=True)}
    return CamVideo(path, truth, lambda t: boxes[min(boxes, key=lambda b: abs(b - t))], thumbs)


HOME = np.array([42.0, 75.0, 14.0])
AWAY = np.array([30.0, 70.0, 18.0])
