"""Players, ball, jersey numbers, rims and ankles, through ONNX Runtime.

tools/export_onnx.py writes the three models and records each one's class order in the file
(metadata key `film.classes`); the input size is the graph's own static shape. Preprocessing and
decoding follow rfdetr 1.14 (export/_runtime) and transformers 5.19 (RfDetrImageProcessor): a
plain resize to the input (no letterbox, no antialiasing), RGB, ImageNet normalisation; boxes are
cx, cy, w, h as fractions of the picture; scores are a sigmoid per class.

A Detector must be used from one thread at a time: DirectML cannot run a session concurrently.

`python -m film.vision.detect <image>` prints what each model finds and how long it takes.
"""

import argparse
import json
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from film.domain.types import Box
from film.vision.video import Image, frames

MODELS = Path(__file__).parents[2] / "models"
MEAN = (0.485, 0.456, 0.406)  # ImageNet, RGB
STD = np.array((0.229, 0.224, 0.225), np.float32).reshape(1, 3, 1, 1)

# The lowest score kept for each kind. Ball candidates stay low because the path step chooses.
FLOORS = {"player": 0.3, "referee": 0.3, "ball": 0.15, "number": 0.3, "rim": 0.4}
POSE_FLOOR = 0.3
LEFT_ANKLE, RIGHT_ANKLE = 15, 16  # COCO's 17 keypoints

BALL_CROP = 320  # source pixels, so the model sees the ball at about twice the size
TILE = 0.55  # share of each side one of the four search crops covers, so that they overlap
FOLLOW_CONF = 0.3  # a weaker find does not say where to look next

# How often each model runs at most, per second of video.
RATES = {"ball": 30, "people": 15, "details": 2, "ankles": 5}
# Seconds a frame may come before its model's next run and still be used, since timestamps are
# rounded and phones are uneven. Under half a 60 fps frame, so the frame before is not taken.
EARLY = 0.008

Point = tuple[float, float]
Ankles = tuple[Point, Point, float]  # left, right, how sure the model is of the less sure one


@dataclass(frozen=True)
class Seen:
    """What was found in one frame. None: that model did not run on it, which for the ball
    means "not searched"; [] means searched and nothing found."""

    t: float
    ball: list[Box] | None
    people: list[Box] | None
    details: list[Box] | None
    ankles: list[Ankles] | None


def providers() -> list[str]:
    installed = ort.get_available_providers()
    wanted = ("DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
    return [name for name in wanted if name in installed]


def _session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    # DirectML requires both.
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3  # errors only: half precision warns hundreds of times
    return ort.InferenceSession(str(path), options, providers=providers())


def _sigmoid(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return np.asarray(1 / (1 + np.exp(-np.clip(x, -50, 50))), np.float32)


def _centre(box: Box) -> Point:
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def _covers(box: Box, point: Point) -> bool:
    return box.x1 <= point[0] <= box.x2 and box.y1 <= point[1] <= box.y2


class _Model:
    def __init__(self, session: Any) -> None:
        self.session = session
        self.height, self.width = session.get_inputs()[0].shape[2:]
        classes = json.loads(session.get_modelmeta().custom_metadata_map["film.classes"])
        self.classes = {int(column): str(name) for column, name in classes.items()}

    def run(self, image: Image, outputs: list[str]) -> list[npt.NDArray[np.float32]]:
        mean = tuple(255 * m for m in MEAN)
        size = (self.width, self.height)
        blob = cv2.dnn.blobFromImage(image, 1 / 255, size, mean, swapRB=True) / STD
        return [output[0] for output in self.session.run(outputs, {"input": blob})]


class Detector:
    def __init__(self, people: Path, details: Path, pose: Path) -> None:
        self._load(_session(people), _session(details), _session(pose))

    def _load(self, people: Any, details: Any, pose: Any) -> None:
        self._people, self._details, self._pose = _Model(people), _Model(details), _Model(pose)

    @classmethod
    def from_sessions(cls, people: Any, details: Any = None, pose: Any = None) -> Self:
        """Ready-made sessions (tests pass fakes). One that is left out is the `people` one."""
        detector = cls.__new__(cls)
        detector._load(people, details or people, pose or people)
        return detector

    def _boxes(self, model: _Model, image: Image, left: int = 0, top: int = 0) -> list[Box]:
        """Finds in `image`, moved by where its corner is in the full frame."""
        boxes, logits = model.run(image, ["dets", "labels"])
        scores = _sigmoid(logits)
        height, width = image.shape[:2]
        found = []
        for column, kind in model.classes.items():
            floor = FLOORS.get(kind)
            if floor is None:
                continue
            for query in np.flatnonzero(scores[:, column] >= floor):
                cx, cy, w, h = (float(v) for v in boxes[query])
                found.append(
                    Box(
                        left + max(0.0, cx - w / 2) * width,
                        top + max(0.0, cy - h / 2) * height,
                        left + min(1.0, cx + w / 2) * width,
                        top + min(1.0, cy + h / 2) * height,
                        float(scores[query, column]),
                        kind,  # type: ignore[arg-type]  # FLOORS holds only box kinds
                    )
                )
        return sorted(found, key=lambda box: -box.conf)

    def people(self, frame: Image) -> list[Box]:
        found = self._boxes(self._people, frame)
        return [b for b in found if b.kind in ("player", "referee", "ball")]

    def details(self, frame: Image) -> list[Box]:
        found = self._boxes(self._details, frame)
        return [b for b in found if b.kind in ("number", "rim")]

    def ball(self, frame: Image, near: Point | None, everywhere: bool = False) -> list[Box]:
        """Ball candidates, best first: from an enlarged crop around `near`, from four crops
        covering the frame when there is no `near`, or from all five with `everywhere`."""
        height, width = frame.shape[:2]
        crops = []
        if near is None or everywhere:
            w, h = round(width * TILE), round(height * TILE)
            crops = [(x, y, w, h) for y in (0, height - h) for x in (0, width - w)]
        if near is not None:
            side = min(BALL_CROP, width, height)
            x = min(max(round(near[0]) - side // 2, 0), width - side)
            y = min(max(round(near[1]) - side // 2, 0), height - side)
            crops.append((x, y, side, side))
        found = [
            box
            for x, y, w, h in crops
            for box in self._boxes(self._people, frame[y : y + h, x : x + w], x, y)
            if box.kind == "ball"
        ]
        # Crops overlap, and a ball cut by a crop's edge comes out smaller: one ball covers
        # the other's centre.
        kept: list[Box] = []
        for box in sorted(found, key=lambda box: -box.conf):
            if not any(_covers(k, _centre(box)) or _covers(box, _centre(k)) for k in kept):
                kept.append(box)
        return kept

    def ankles(self, frame: Image) -> list[Ankles]:
        _, logits, keypoints = self._pose.run(frame, ["dets", "labels", "keypoints"])
        height, width = frame.shape[:2]
        column = next(c for c, name in self._pose.classes.items() if name == "person")
        # Keypoints are padded to 17 slots for every class column, background included.
        first = column * 17
        found = []
        for query in np.flatnonzero(_sigmoid(logits[:, column]) >= POSE_FLOOR):
            feet = keypoints[query, [first + LEFT_ANKLE, first + RIGHT_ANKLE]]
            left, right = ((float(x) * width, float(y) * height) for x, y in feet[:, :2])
            found.append((left, right, float(_sigmoid(feet[:, 2]).min())))
        return found


def detect_chunk(detector: Detector, path: Path, start_s: float, end_s: float) -> Iterator[Seen]:
    """The frames of start_s <= time < end_s that any model ran on, decoded once, each model at
    its own rate."""
    next_run = dict.fromkeys(RATES, start_s)
    near: Point | None = None
    refresh = False
    for t, frame in frames(path, start_s, end_s):
        due = set()
        for name, rate in RATES.items():
            if t >= next_run[name] - EARLY:
                due.add(name)
                # One step per run keeps the average at the rate. Never behind this frame, so
                # a gap in the video is not followed by a burst of runs.
                next_run[name] = max(next_run[name] + 1 / rate, t)
        if not due:
            continue
        # Search everywhere now and then, so a false ball cannot hold the crop. The ball may
        # not be due on that very frame, so the request waits for the next search.
        refresh = refresh or "details" in due
        ball = None
        if "ball" in due:
            ball = detector.ball(frame, near, everywhere=refresh)
            near = _centre(ball[0]) if ball and ball[0].conf >= FOLLOW_CONF else None
            refresh = False
        yield Seen(
            t,
            ball,
            detector.people(frame) if "people" in due else None,
            detector.details(frame) if "details" in due else None,
            detector.ankles(frame) if "ankles" in due else None,
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m film.vision.detect")
    parser.add_argument("image", type=Path)
    frame = cv2.imread(str(parser.parse_args(argv).image))
    if frame is None:
        raise SystemExit("Could not read the image")
    image = np.asarray(frame, np.uint8)
    detector = Detector(MODELS / "people.onnx", MODELS / "details.onnx", MODELS / "pose.onnx")
    print(f"providers: {', '.join(providers())}")

    def report(name: str, run: Callable[[], Sequence[Box | Ankles]]) -> None:
        run()  # the first run compiles the graph, so it is not timed
        began = time.perf_counter()
        found = run()
        ms = 1000 * (time.perf_counter() - began)
        kinds = [b.kind for b in found if isinstance(b, Box)]
        counts = ", ".join(f"{kinds.count(k)} {k}" for k in dict.fromkeys(kinds))
        print(f"{name}: {counts or len(found)} ({ms:.0f} ms)")

    report("people", lambda: detector.people(image))
    report("details", lambda: detector.details(image))
    report("ball", lambda: detector.ball(image, None))
    report("ankles", lambda: detector.ankles(image))


if __name__ == "__main__":
    main()
