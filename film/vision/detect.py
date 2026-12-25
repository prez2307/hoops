"""Players and ball, through ONNX Runtime.

One look at the whole frame finds the people and often the ball; a second, enlarged look goes
where the ball was last seen. Both models are RF-DETR Nano trained on basketball: the 384 px one is
three times as fast, the 576 px one is better at the ball.

tools/export_onnx.py writes the three models and records each one's class order in the file
(metadata key `film.classes`); the input size is the graph's own static shape. Preprocessing and
decoding follow rfdetr 1.14 (export/_runtime) and transformers 5.19 (RfDetrImageProcessor): a
plain resize to the input (no letterbox, no antialiasing), RGB, ImageNet normalisation; boxes are
cx, cy, w, h as fractions of the picture; scores are a sigmoid per class.

A Detector must be used from one thread at a time: DirectML cannot run a session concurrently.

`python -m film.vision.detect <image>` prints what each look finds and how long it takes.
"""

import argparse
import json
import math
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
PEOPLE, BALL = MODELS / "details.onnx", MODELS / "people.onnx"  # 384 px and 576 px
MEAN = (0.485, 0.456, 0.406)  # ImageNet, RGB
STD = np.array((0.229, 0.224, 0.225), np.float32).reshape(1, 3, 1, 1)

# The lowest score kept for each kind. Ball candidates stay low because the path step chooses.
FLOORS = {"player": 0.3, "referee": 0.3, "ball": 0.15}
# Only tools/export_onnx.py still knows the pose model, which the app no longer runs.
POSE_FLOOR = 0.3
LEFT_ANKLE, RIGHT_ANKLE = 15, 16  # COCO's 17 keypoints

BALL_CROP = 320  # source pixels, so the model sees the ball at about twice the size
TILE = 0.55  # share of each side one of the four search crops covers, so that they overlap
FOLLOW_CONF = 0.3  # a weaker find does not say where to look next

LOOKS = 15  # a second
SEARCH_S = 0.5  # how often the whole frame is searched enlarged, in four crops

Point = tuple[float, float]


@dataclass(frozen=True)
class Seen:
    """What was found in one frame."""

    t: float
    ball: list[Box]
    people: list[Box]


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


def _once(found: list[Box]) -> list[Box]:
    """Each ball once, best first. Crops overlap, and a ball cut by a crop's edge comes out
    smaller: one box covers the other's centre."""
    kept: list[Box] = []
    for box in sorted(found, key=lambda box: -box.conf):
        if not any(_covers(k, _centre(box)) or _covers(box, _centre(k)) for k in kept):
            kept.append(box)
    return kept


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
    def __init__(self, people: Path, ball: Path) -> None:
        same = people == ball
        self._people = _Model(_session(people))
        self._ball = self._people if same else _Model(_session(ball))

    @classmethod
    def from_sessions(cls, people: Any, ball: Any = None) -> Self:
        """Ready-made sessions (tests pass fakes). One that is left out is the `people` one."""
        detector = cls.__new__(cls)
        detector._people, detector._ball = _Model(people), _Model(ball or people)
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
        """Players, referees and ball, from one look at the whole frame."""
        return self._boxes(self._people, frame)

    def ball(self, frame: Image, near: Point | None, everywhere: bool = False) -> list[Box]:
        """Ball candidates, best first: from an enlarged crop around `near`, if there is one, and
        with `everywhere` from four crops covering the frame."""
        height, width = frame.shape[:2]
        crops = []
        if everywhere:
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
            for box in self._boxes(self._ball, frame[y : y + h, x : x + w], x, y)
            if box.kind == "ball"
        ]
        return _once(found)


def detect_chunk(detector: Detector, path: Path, start_s: float, end_s: float) -> Iterator[Seen]:
    """What is found in the frames of start_s <= time < end_s, LOOKS times a second at most."""
    near: Point | None = None
    searched = -math.inf
    for t, frame in frames(path, start_s, end_s, LOOKS):
        people = detector.people(frame)
        seen = [box for box in people if box.kind == "ball"]
        # The place found before comes first: what the whole frame shows may be a false ball.
        near = near or (_centre(seen[0]) if seen and seen[0].conf >= FOLLOW_CONF else None)
        # Search everywhere now and then, so a false ball cannot hold the crop.
        everywhere = t - searched >= SEARCH_S - 1e-6
        searched = t if everywhere else searched
        ball = _once(seen + detector.ball(frame, near, everywhere))
        near = _centre(ball[0]) if ball and ball[0].conf >= FOLLOW_CONF else None
        yield Seen(t, ball, people)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m film.vision.detect")
    parser.add_argument("image", type=Path)
    frame = cv2.imread(str(parser.parse_args(argv).image))
    if frame is None:
        raise SystemExit("Could not read the image")
    image = np.asarray(frame, np.uint8)
    detector = Detector(PEOPLE, BALL)
    print(f"providers: {', '.join(providers())}")

    def report(name: str, run: Callable[[], Sequence[Box]]) -> None:
        run()  # the first run compiles the graph, so it is not timed
        began = time.perf_counter()
        found = run()
        ms = 1000 * (time.perf_counter() - began)
        kinds = [b.kind for b in found]
        counts = ", ".join(f"{kinds.count(k)} {k}" for k in dict.fromkeys(kinds))
        print(f"{name}: {counts or len(found)} ({ms:.0f} ms)")

    report("people", lambda: detector.people(image))
    report("ball", lambda: detector.ball(image, None, everywhere=True))


if __name__ == "__main__":
    main()
