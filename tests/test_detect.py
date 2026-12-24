"""Detector mapping and model fetching, with a fake ONNX session: no weights needed."""

import importlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from film.domain.types import Box
from film.vision import detect
from film.vision.detect import Detector, detect_chunk
from tools.fetch_models import fetch

PEOPLE = {0: "ball", 1: "player", 2: "referee"}
STD = np.array([0.229, 0.224, 0.225])
MEAN = np.array([0.485, 0.456, 0.406])

Found = tuple[tuple[float, float, float, float], int, float]  # cx cy w h, class column, score


class Fake:
    """A session that answers with fixed finds, or with whatever `see` finds in its input."""

    def __init__(self, classes: dict[int, str] = PEOPLE, size: int = 576) -> None:
        self.classes, self.size = classes, size
        self.found: list[Found] = []
        self.see: Callable[[np.ndarray[Any, Any]], list[Found]] | None = None
        self.blobs: list[np.ndarray[Any, Any]] = []

    def returns(self, cx: float, cy: float, w: float, h: float, kind: str, conf: float) -> None:
        column = next(i for i, name in self.classes.items() if name == kind)
        self.found.append(((cx, cy, w, h), column, conf))

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(shape=[1, 3, self.size, self.size])]

    def get_modelmeta(self) -> SimpleNamespace:
        return SimpleNamespace(custom_metadata_map={"film.classes": json.dumps(self.classes)})

    def run(self, names: list[str], feeds: dict[str, np.ndarray[Any, Any]]) -> list[Any]:
        assert names == ["dets", "labels"]
        blob = feeds["input"]
        assert blob.shape == (1, 3, self.size, self.size) and blob.dtype == np.float32
        self.blobs.append(blob)
        found = self.see(blob) if self.see else self.found
        boxes = np.zeros((1, 8, 4), np.float32)
        columns = len(self.classes) + 1  # one more than named: rfdetr's background
        logits = np.full((1, 8, columns), -12.0, np.float32)
        for query, (box, column, conf) in enumerate(found):
            boxes[0, query] = box
            logits[0, query, column] = np.log(conf / (1 - conf))
        return [boxes, logits]


def white(blob: np.ndarray[Any, Any]) -> list[Found]:
    """A "ball" wherever the input has white pixels, as fractions of the input."""
    picture = blob[0].transpose(1, 2, 0) * STD + MEAN
    ys, xs = np.nonzero(picture.min(axis=2) > 0.5)
    if not len(xs):
        return []
    size = blob.shape[2]
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    box = ((x1 + x2) / 2 / size, (y1 + y2) / 2 / size, (x2 - x1) / size, (y2 - y1) / size)
    return [(box, 0, 0.8)]


@pytest.fixture
def fake() -> Fake:
    return Fake()


def picture(*balls: tuple[int, int]) -> np.ndarray[Any, np.dtype[np.uint8]]:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for x, y in balls:
        frame[max(y - 10, 0) : y + 10, max(x - 10, 0) : x + 10] = 255
    return frame


def centre(box: Box) -> tuple[float, float]:
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def test_boxes_return_to_full_frame_pixels(fake: Fake) -> None:
    fake.returns(cx=0.5, cy=0.5, w=0.1, h=0.2, kind="player", conf=0.9)
    b = Detector.from_sessions(fake).people(picture())[0]
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((864, 432, 1056, 648), abs=1)
    assert b.kind == "player" and b.conf == pytest.approx(0.9)


def test_input_is_rgb_with_imagenet_normalisation(fake: Fake) -> None:
    red = np.zeros((1080, 1920, 3), np.uint8)
    red[:, :, 2] = 255  # BGR
    Detector.from_sessions(fake).people(red)
    assert fake.blobs[0][0, :, 0, 0] == pytest.approx((np.array([1, 0, 0]) - MEAN) / STD, abs=1e-5)


def test_each_kind_has_its_own_floor_and_background_is_ignored(fake: Fake) -> None:
    fake.returns(0.2, 0.2, 0.1, 0.1, "ball", 0.2)
    fake.returns(0.5, 0.5, 0.1, 0.1, "player", 0.2)
    fake.found.append(((0.7, 0.7, 0.1, 0.1), 3, 0.99))
    assert [b.kind for b in Detector.from_sessions(fake).people(picture())] == ["ball"]


def test_details_come_from_their_own_model_and_size(fake: Fake) -> None:
    details = Fake({0: "ball", 1: "number", 2: "player", 3: "referee", 4: "rim"}, size=384)
    for kind in ("ball", "number", "player", "rim"):
        details.returns(0.5, 0.5, 0.1, 0.1, kind, 0.9)
    found = Detector.from_sessions(fake, details=details).details(picture())
    assert [b.kind for b in found] == ["number", "rim"]


@pytest.mark.parametrize("near, ball", [((5, 5), (30, 40)), ((1919, 1079), (1890, 1050))])
def test_ball_crop_maps_back_and_stays_inside_the_frame(
    fake: Fake, near: tuple[float, float], ball: tuple[int, int]
) -> None:
    fake.see = white
    found = Detector.from_sessions(fake).ball(picture(ball), near)
    assert len(fake.blobs) == 1
    assert [centre(b) for b in found] == [pytest.approx(ball, abs=1)]
    # A crop hanging over the edge would be squeezed: the 20 px ball would no longer be 20 px.
    assert found[0].x2 - found[0].x1 == pytest.approx(20, abs=2)


def test_same_ball_seen_in_two_crops_is_returned_once(fake: Fake) -> None:
    fake.see = white
    found = Detector.from_sessions(fake).ball(picture((960, 540)), None)
    assert len(fake.blobs) == 4
    assert [centre(b) for b in found] == [pytest.approx((960, 540), abs=2)]


def test_a_refresh_keeps_a_ball_only_the_followed_crop_can_see(fake: Fake) -> None:
    def enlarged_only(blob: np.ndarray[Any, Any]) -> list[Found]:
        found = white(blob)
        return found if found and found[0][0][2] * blob.shape[2] > 25 else []  # 20 px in the frame

    fake.see = enlarged_only
    detector = Detector.from_sessions(fake)
    frame = picture((960, 540))
    assert detector.ball(frame, None) == []
    found = detector.ball(frame, (950, 530), everywhere=True)
    assert len(fake.blobs) == 4 + 5
    assert [centre(b) for b in found] == [pytest.approx((960, 540), abs=1)]


def test_a_ball_seen_by_the_tiles_and_the_followed_crop_is_returned_once(fake: Fake) -> None:
    fake.see = white
    found = Detector.from_sessions(fake).ball(picture((960, 540)), (960, 540), everywhere=True)
    assert [centre(b) for b in found] == [pytest.approx((960, 540), abs=2)]


def test_the_whole_frame_is_searched_without_a_place_to_start(fake: Fake) -> None:
    fake.see = white
    detector = Detector.from_sessions(fake)
    for ball in [(20, 20), (1900, 20), (20, 1060), (1900, 1060)]:
        assert [centre(b) for b in detector.ball(picture(ball), None)] == [
            pytest.approx(ball, abs=2)
        ]


class Pose(Fake):
    def __init__(self, column: int) -> None:
        super().__init__({column: "person"})
        self.column = column

    def run(self, names: list[str], feeds: dict[str, np.ndarray[Any, Any]]) -> list[Any]:
        assert names == ["dets", "labels", "keypoints"]
        logits = np.full((1, 4, 2), -12.0, np.float32)
        logits[0, 1, self.column] = 3.0
        keypoints = np.zeros((1, 4, 2 * 17, 8), np.float32)
        first = self.column * 17
        keypoints[0, 1, first + 15, :3] = 0.25, 0.9, 2.0  # left ankle
        keypoints[0, 1, first + 16, :3] = 0.3, 0.8, 0.0  # right ankle
        return [np.zeros((1, 4, 4), np.float32), logits, keypoints]


@pytest.mark.parametrize("column", [0, 1])  # rfdetr has both a person-first and a background-first
def test_ankles_in_full_frame_pixels(fake: Fake, column: int) -> None:
    found = Detector.from_sessions(fake, pose=Pose(column)).ankles(picture())
    left, right, conf = found[0]
    assert len(found) == 1
    assert left == pytest.approx((480, 972)) and right == pytest.approx((576, 864))
    assert conf == pytest.approx(0.5)  # the less sure of the two


def test_each_model_runs_at_its_rate_over_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    passes = []

    def frames(path: Path, start_s: float, end_s: float) -> Any:
        passes.append(path)
        frame = picture()
        return ((start_s + i / 30, frame) for i in range(60))

    monkeypatch.setattr(detect, "frames", frames)
    fake = Fake()
    fake.returns(0.5, 0.5, 0.01, 0.01, "ball", 0.9)
    searches: list[tuple[bool, bool]] = []  # followed a ball, searched everywhere

    class Spy(Detector):
        def ball(
            self, frame: Any, near: tuple[float, float] | None, everywhere: bool = False
        ) -> list[Box]:
            searches.append((near is not None, everywhere))
            return super().ball(frame, near, everywhere)

    pose = Pose(0)
    seen = list(detect_chunk(Spy.from_sessions(fake, pose=pose), Path("game.mp4"), 90.0, 92.0))

    assert len(passes) == 1 and len(seen) == 60
    assert sum(s.people is not None for s in seen) == 30
    assert sum(s.details is not None for s in seen) == 4
    assert sum(s.ankles is not None for s in seen) == 10
    # The crop follows the ball found before, and twice a second the whole frame is searched too.
    assert [i for i, (followed, _) in enumerate(searches) if not followed] == [0]
    assert [i for i, (_, everywhere) in enumerate(searches) if everywhere] == [0, 15, 30, 45]


def clip(monkeypatch: pytest.MonkeyPatch, times: list[float]) -> list[detect.Seen]:
    """detect_chunk over frames at `times`, each with a ball."""
    frame = picture()
    monkeypatch.setattr(detect, "frames", lambda *_: ((t, frame) for t in times))
    fake = Fake()
    fake.returns(0.5, 0.5, 0.01, 0.01, "ball", 0.9)
    detector = Detector.from_sessions(fake, pose=Pose(0))
    return list(detect_chunk(detector, Path("game.mp4"), 0.0, 10.0))


def test_the_ball_is_searched_30_times_a_second_of_a_60_fps_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = clip(monkeypatch, [i / 60 for i in range(60)])
    assert sum(s.ball is not None for s in seen) == 30
    assert sum(s.people is not None for s in seen) == 15
    assert len(seen) == 30  # the frames no model ran on are left out


def test_every_frame_of_a_30_fps_phone_video_is_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    times = [i / 30 + (0.004 if i % 2 else -0.004) * (i > 0) for i in range(60)]
    seen = clip(monkeypatch, times)
    assert [s.t for s in seen if s.ball is not None] == times


class Stub:
    """A detector that finds nothing, for counting runs over a long video."""

    def ball(self, *_: Any, **__: Any) -> list[Box]:
        return []

    people = details = ankles = ball


@pytest.mark.parametrize("per_second", [None, 1000, 600])  # what timestamps are rounded to
@pytest.mark.parametrize("fps", [24, 25, 30000 / 1001, 30, 60000 / 1001, 60, 120])
def test_rates_hold_wherever_the_frames_fall(
    monkeypatch: pytest.MonkeyPatch, fps: float, per_second: int | None
) -> None:
    frame = picture()
    for offset in (0, 0.01, 0.25, 0.5, 0.75, 0.76, 0.77, 0.99):  # of a frame, after the start
        times = [(i + offset) / fps for i in range(round(60 * fps))]
        if per_second:
            times = [round(t * per_second) / per_second for t in times]
        monkeypatch.setattr(detect, "frames", lambda *_, times=times: ((t, frame) for t in times))
        seen = list(detect_chunk(Stub(), Path("game.mp4"), 0.0, 61.0))  # type: ignore[arg-type]

        searched = [s.t for s in seen if s.ball is not None]
        if fps <= 30:
            assert searched == times, offset
        else:
            assert 1795 <= len(searched) <= 1801, offset  # 30 a second, and the first frame
        for name, rate in (("people", 15), ("details", 2), ("ankles", 5)):
            runs = sum(getattr(s, name) is not None for s in seen)
            assert abs(runs - 60 * rate) <= 1, (offset, name)


def test_a_frame_without_a_ball_search_says_so_and_keeps_the_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searches: list[tuple[bool, bool]] = []
    search = Detector.ball

    def spy(self: Detector, frame: Any, near: Any, everywhere: bool = False) -> list[Box]:
        searches.append((near is not None, everywhere))
        return search(self, frame, near, everywhere)

    monkeypatch.setattr(Detector, "ball", spy)
    # After the gap the ball catches up on 0.48 and 0.485, so at 0.495 only the details are due.
    seen = clip(monkeypatch, [0.0, 0.48, 0.485, 0.495, 0.54])
    assert [s.ball is None for s in seen] == [False, False, False, True, False]
    assert seen[3].details is not None
    # The place found before is kept, and a refresh that fell between searches is not lost.
    assert searches == [(False, True), (True, False), (True, False), (True, True)]


def test_providers_prefer_directml_then_coreml(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = ["CPUExecutionProvider", "AzureExecutionProvider", "DmlExecutionProvider"]
    monkeypatch.setattr(detect.ort, "get_available_providers", lambda: installed)
    assert detect.providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]


def test_sessions_are_set_up_for_directml(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[Any] = []
    monkeypatch.setattr(detect.ort, "InferenceSession", lambda *a, **k: made.append((a, k)))
    detect._session(Path("people.onnx"))
    (path, options), kwargs = made[0]
    assert path == "people.onnx" and kwargs == {"providers": detect.providers()}
    assert options.enable_mem_pattern is False
    assert options.execution_mode == detect.ort.ExecutionMode.ORT_SEQUENTIAL
    assert options.log_severity_level == 3  # errors only


@pytest.fixture
def export_onnx(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))  # run as a script
    return importlib.import_module("export_onnx")


def test_export_is_refused_when_onnx_disagrees_with_torch(export_onnx: ModuleType) -> None:
    boxes = np.array([[[0.2, 0.2, 0.1, 0.1], [0.7, 0.7, 0.1, 0.1]]], np.float32)
    logits = np.array([[[2.0, -9.0], [-9.0, 1.0]]], np.float32)
    keypoints = np.zeros((1, 2, 17, 8), np.float32)
    keypoints[..., 2] = 2.0  # every point clearly visible
    torch_side = [boxes, logits, keypoints]

    # Rounding noise, and near-equal queries picked in the other order, are not a difference.
    swapped = [a[:, ::-1] + 1e-5 for a in torch_side]
    export_onnx.compare("pose.onnx", torch_side, swapped)
    for output, where in [(0, (0, 0, 0)), (1, (0, 1, 1)), (2, (0, 0, 15, 1))]:
        other = [a.copy() for a in torch_side]
        other[output][where] += 0.5
        with pytest.raises(SystemExit, match="pose.onnx differs"):
            export_onnx.compare("pose.onnx", torch_side, other)
    broken = [np.full_like(a, np.nan) for a in torch_side]
    one_spare = [boxes, logits.copy(), keypoints]
    one_spare[1][0, 1, 0] = np.inf
    for onnx_side in (broken, one_spare):
        with pytest.raises(SystemExit, match="pose.onnx differs"):
            export_onnx.compare("pose.onnx", torch_side, onnx_side)
    with pytest.raises(SystemExit, match="pose.onnx differs"):
        export_onnx.compare("pose.onnx", broken, torch_side)


def test_half_precision_may_differ_by_more_but_not_by_much(export_onnx: ModuleType) -> None:
    boxes = np.array([[[0.2, 0.2, 0.1, 0.1], [0.7, 0.7, 0.1, 0.1]]], np.float32)
    logits = np.array([[[2.0, -9.0], [-9.0, -3.0]]], np.float32)  # the second is below any floor
    torch_side = [boxes, logits]
    loose, floor = export_onnx.APP_TOLERANCE, export_onnx.APP_FLOOR

    def moved(logit: float) -> list[Any]:
        other = [boxes, logits.copy()]
        other[1][0, 0, 0] = logit
        return other

    close = moved(1.75)  # 0.88 -> 0.85, as seen on the PC
    with pytest.raises(SystemExit, match="people differs"):
        export_onnx.compare("people", torch_side, close)
    export_onnx.compare("people", torch_side, close, loose, floor)
    for bad in (moved(0.5), moved(np.nan)):
        with pytest.raises(SystemExit, match="people differs"):
            export_onnx.compare("people", torch_side, bad, loose, floor)

    # A query the app would never read may land anywhere, unless nothing at all is sure.
    lost = [boxes.copy(), logits]
    lost[0][0, 1] = 0.4
    export_onnx.compare("people", torch_side, lost, loose, floor)
    unsure = [boxes, np.full_like(logits, -5.0)]
    with pytest.raises(SystemExit, match="people differs"):
        export_onnx.compare("people", unsure, [boxes + 0.2, unsure[1]], loose, floor)


def ball_and_player() -> list[Any]:
    """A 38 x 32 px ball and a player on 1080p, plus a query that found nothing."""
    boxes = np.array(
        [[[0.5, 0.5, 0.02, 0.03], [0.3, 0.6, 0.08, 0.3], [0.8, 0.8, 0.05, 0.05]]], np.float32
    )
    logits = np.array([[[2.0, -9.0], [-9.0, 2.0], [-9.0, -9.0]]], np.float32)
    keypoints = np.zeros((1, 3, 17, 8), np.float32)
    keypoints[0, 1, :, :3] = 0.3, 0.7, 2.0  # the player's points, clearly visible
    keypoints[0, 1, 0, 2] = -3.0  # but not the nose
    return [boxes, logits, keypoints]


def as_half(export_onnx: ModuleType, onnx_side: list[Any]) -> None:
    export_onnx.compare(
        "people",
        ball_and_player(),
        onnx_side,
        tolerance=export_onnx.APP_TOLERANCE,
        floor=export_onnx.APP_FLOOR,
    )


@pytest.mark.parametrize(
    "output, where, value",
    [
        (0, (0, 0, 0), 0.545),  # ball moved 86 px
        (0, (0, 0, slice(2, 4)), 0.0),  # ball box collapsed
        (2, (0, 1, 15, 0), 0.3255),  # ankle moved 49 px
        (1, (0, 2, 0), 4.6),  # a 0.99 detection torch does not have
    ],
    ids=["moved box", "collapsed box", "moved ankle", "extra detection"],
)
def test_half_precision_is_refused_when_clearly_wrong(
    export_onnx: ModuleType, output: int, where: Any, value: float
) -> None:
    onnx_side = ball_and_player()
    onnx_side[output][where] = value
    with pytest.raises(SystemExit, match="people differs"):
        as_half(export_onnx, onnx_side)


def test_half_precision_noise_is_accepted_and_each_gap_is_printed(
    export_onnx: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    onnx_side = ball_and_player()
    onnx_side[0] += 0.002
    onnx_side[1][0, 0, 0] = 1.75  # a score 0.03 lower
    onnx_side[2][0, 1, 1:, :2] += 0.003
    onnx_side[2][0, 1, 0, :2] = 0.9  # a point torch is not sure of may be anywhere
    onnx_side[1][0, 2, 0] = -1.6  # 0.17: just over the floor is not a new detection
    as_half(export_onnx, onnx_side)
    out = capsys.readouterr().out
    assert "box 0.002, keypoint 0.003, score 0.029" in out


def test_the_export_script_finds_the_app(tmp_path: Path) -> None:
    # As it is run on the PC: only tools/ is on the path then.
    script = Path(__file__).parents[1] / "tools" / "export_onnx.py"
    code = f"import runpy; runpy.run_path({str(script)!r})"
    path = {**os.environ, "PYTHONPATH": str(script.parent)}
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=path, check=True)


def test_the_saved_file_is_checked_on_the_apps_providers(
    export_onnx: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[tuple[Any, list[str]]] = []
    onnx_side = ball_and_player()

    def session(path: str, options: Any, providers: list[str]) -> SimpleNamespace:
        made.append((options, providers))
        return SimpleNamespace(run=lambda *_: onnx_side, get_providers=lambda: providers)

    app = ["DmlExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(detect, "providers", lambda: app)
    monkeypatch.setattr(export_onnx.ort, "InferenceSession", session)

    def check(in_app: bool) -> str:
        torch_side = ball_and_player()
        classes = {0: "ball", 1: "player"}
        return str(export_onnx.check(Path("x"), "a.onnx", torch_side, None, classes, in_app=in_app))

    assert check(False) == "box 0, keypoint 0, score 0 on CPU"
    assert check(True) == "box 0, keypoint 0, score 0 on DirectML"
    assert [providers for _, providers in made] == [["CPUExecutionProvider"], app]
    assert all(options.log_severity_level == 3 for options, _ in made)

    onnx_side[1][0, 0, 0] = 1.75  # a score 0.03 lower: fine for the app, not for the export
    check(True)
    with pytest.raises(SystemExit, match="a.onnx on CPU differs"):
        check(False)
    onnx_side[0][0, 0, 0] += 0.006  # past the limit for coordinates
    with pytest.raises(SystemExit, match="a.onnx on DirectML differs"):
        check(True)


def two_people(right_ankle_seen: bool = True) -> list[Any]:
    """Pose output, background column first: a clear person, an unsure one, and two empty queries."""
    boxes = np.array(
        [[[0.3, 0.6, 0.08, 0.3], [0.7, 0.6, 0.08, 0.3], [0.5, 0.2, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]]]
    )
    logits = np.array([[[-9.0, 2.0], [-9.0, -1.2], [-9.0, -9.0], [-9.0, -9.0]]])  # 0.88 and 0.23
    keypoints = np.zeros((1, 4, 34, 8))
    keypoints[:, :2, 17:, :3] = 0.5, 0.7, 2.0
    keypoints[0, 0, 17 + detect.RIGHT_ANKLE, 2] = 2.0 if right_ankle_seen else -1.0
    return [boxes, logits, keypoints]


def crowd() -> list[Any]:
    """24 clear people, each a little less sure than the one before."""
    boxes = np.array([[[0.04 * (i + 1), 0.5, 0.03, 0.2] for i in range(24)]])
    logits = np.array([[[-9.0, 3.0 - 0.1 * i] for i in range(24)]])
    keypoints = np.zeros((1, 24, 34, 8))
    keypoints[:, :, 17:, :3] = 0.5, 0.5, 2.0
    return [boxes, logits, keypoints]


def check_pose_in_app(
    export_onnx: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    torch_side: list[Any],
    onnx_side: list[Any],
) -> None:
    session = SimpleNamespace(
        run=lambda *_: onnx_side, get_providers=lambda: ["DmlExecutionProvider"]
    )
    monkeypatch.setattr(detect, "_session", lambda path: session)
    classes = {1: "person"}
    export_onnx.check(Path("x"), "pose.onnx", torch_side, None, classes, in_app=True)


def test_every_clear_person_is_compared(
    export_onnx: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx_side = crowd()
    check_pose_in_app(export_onnx, monkeypatch, crowd(), onnx_side)
    onnx_side[2][0, 21, ANKLE, 0] += 0.4
    with pytest.raises(SystemExit, match="keypoint 0.4"):
        check_pose_in_app(export_onnx, monkeypatch, crowd(), onnx_side)


def test_a_hidden_ankle_may_move_but_not_appear(
    export_onnx: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch_side = two_people(right_ankle_seen=False)  # 0.27 visible
    onnx_side = two_people(right_ankle_seen=False)
    ankle = onnx_side[2][0, 0, 17 + detect.RIGHT_ANKLE]
    ankle[0] += 0.4
    for still_hidden in (-1.0, 0.1):  # 0.1 is 0.52, inside the margin
        ankle[2] = still_hidden
        check_pose_in_app(export_onnx, monkeypatch, torch_side, onnx_side)
    ankle[2] = 4.6  # 0.99
    with pytest.raises(SystemExit, match="pose.onnx on DirectML differs"):
        check_pose_in_app(export_onnx, monkeypatch, torch_side, onnx_side)


ANKLE = 17 + detect.LEFT_ANKLE  # in the person column's half of the slots


@pytest.mark.parametrize(
    "changes, passes",
    [
        ([(2, (0, 0, 17 + 9, 0), 0.52)], True),
        ([(2, (0, 0, 17 + 9, 2), 0.5)], True),
        ([(2, (0, 1, ANKLE, 0), 0.6), (1, (0, 1, 1), -1.8)], True),
        ([(1, (0, 0, 0), -1.0)], True),
        ([(1, (0, 2, 1), -0.95)], True),  # 0.28, under the app's floor
        ([(2, (0, 0, ANKLE, 0), 0.506)], False),
        ([(2, (0, 0, 17 + detect.RIGHT_ANKLE, 1), 0.706)], False),
        ([(2, (0, 0, ANKLE, 2), 1.0)], False),
        ([(1, (0, 0, 1), -9.0)], False),
        ([(1, (0, 2, 1), 0.0)], False),
    ],
    ids=[
        "moved wrist",
        "less visible wrist",
        "unsure person",
        "background score",
        "extra unsure person",
        "moved left ankle",
        "moved right ankle",
        "less visible ankle",
        "missing person",
        "extra person",
    ],
)
def test_pose_is_held_to_what_the_app_reads(
    export_onnx: ModuleType, monkeypatch: pytest.MonkeyPatch, changes: Any, passes: bool
) -> None:
    onnx_side = two_people()
    for output, where, value in changes:
        onnx_side[output][where] = value

    def session(path: str, options: Any, providers: list[str]) -> SimpleNamespace:
        return SimpleNamespace(run=lambda *_: onnx_side, get_providers=lambda: providers)

    monkeypatch.setattr(export_onnx.ort, "InferenceSession", session)

    def check(in_app: bool) -> None:
        classes = {1: "person"}
        export_onnx.check(Path("x"), "pose.onnx", two_people(), None, classes, in_app=in_app)

    if passes:
        check(in_app=True)
    else:
        with pytest.raises(SystemExit, match="pose.onnx on .* differs"):
            check(in_app=True)
    with pytest.raises(SystemExit, match="pose.onnx on CPU differs"):
        check(in_app=False)  # the strict check still covers every output


def test_the_export_ends_with_one_summary(
    export_onnx: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(export_onnx, "MODELS", tmp_path)
    monkeypatch.setattr(export_onnx.fetch_models, "main", lambda: None)
    for name in ("people", "details", "pose"):

        def export(name: str = name) -> str:
            print("noise")
            return f"{name}.onnx: gaps"

        monkeypatch.setattr(export_onnx, f"export_{name}", export)
    export_onnx.main()
    summary = "people.onnx: gaps\ndetails.onnx: gaps\npose.onnx: gaps\n"
    assert capsys.readouterr().out.endswith(summary)


@pytest.mark.parametrize("app_passes", [True, False])
@pytest.mark.parametrize("name", ["people.onnx", "details.onnx", "pose.onnx"])
def test_only_a_file_checked_as_the_app_runs_it_gets_the_apps_name(
    export_onnx: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    app_passes: bool,
) -> None:
    final = tmp_path / name
    full = tmp_path / "work" / "full.onnx"
    full.parent.mkdir()
    full.write_text("full")
    checked: list[tuple[str, bool]] = []

    def check(path: Path, name: str, *rest: Any, in_app: bool) -> str:
        assert not final.exists()
        checked.append((path.read_text(), in_app))
        if in_app and not app_passes:
            raise SystemExit(f"{name} on DirectML differs")
        return "gaps on DirectML" if in_app else "gaps on CPU"

    def convert(model: str, **options: Any) -> str:
        assert model == "full"
        assert options == {"keep_io_types": True, "op_block_list": ["GridSample", "TopK", "Resize"]}
        return "half"

    def label(path: Path, classes: dict[int, str]) -> None:
        path.write_text(f"{path.read_text()} {classes}")

    onnx = SimpleNamespace(
        load=lambda path: Path(path).read_text(),
        save=lambda model, path: Path(path).write_text(model),
    )
    monkeypatch.setitem(sys.modules, "onnx", onnx)
    float16 = SimpleNamespace(convert_float_to_float16=convert)
    monkeypatch.setitem(sys.modules, "onnxruntime.transformers.float16", float16)
    monkeypatch.setattr(export_onnx, "MODELS", tmp_path)
    monkeypatch.setattr(export_onnx, "check", check)
    monkeypatch.setattr(detect, "providers", lambda: ["DmlExecutionProvider"])
    monkeypatch.setattr(export_onnx, "label", label)

    def finish() -> str:
        return str(export_onnx.finish(full, name, [], None, {0: "ball"}))

    precision = "full" if name == "pose.onnx" else "half"
    if app_passes:
        assert finish() == (
            f"{name}: {precision} precision, gaps on DirectML (full precision: gaps on CPU)"
        )
        assert final.read_text() == f"{precision} {{0: 'ball'}}"
    else:
        with pytest.raises(SystemExit, match=f"{precision} precision on DirectML differs") as stop:
            finish()
        # Only when the very same file passed on the CPU is the provider to blame.
        assert ("DirectML is the cause" in str(stop.value)) == (name == "pose.onnx")
        assert not final.exists()
    assert checked == [("full", False), (precision, True)]


def test_no_earlier_model_outlives_a_run_that_fails_early(
    export_onnx: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("people.onnx", "details.onnx", "pose.onnx"):
        (tmp_path / name).write_text("full precision, from an earlier run")

    def fail() -> None:
        raise SystemExit("no checkpoint")

    monkeypatch.setattr(export_onnx, "MODELS", tmp_path)
    monkeypatch.setattr(export_onnx.fetch_models, "main", fail)
    with pytest.raises(SystemExit, match="no checkpoint"):
        export_onnx.main()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["Ball", "referee", "player"])
def test_people_classes_are_the_three_expected(export_onnx: ModuleType, name: str) -> None:
    assert export_onnx.people_classes({"0": name}) == {0: name.lower()}


def test_an_unexpected_people_class_stops_the_export(export_onnx: ModuleType) -> None:
    with pytest.raises(SystemExit, match="player-dribble"):
        export_onnx.people_classes({0: "ball", 1: "player-dribble"})


def test_the_lock_pins_every_file() -> None:
    lock = json.loads((Path(__file__).parents[1] / "models.lock.json").read_text())
    assert sorted(lock) == [
        "rf-detr-keypoint-preview-xlarge.pth",
        "rfdetr_5class/checkpoint_best_total.pth",
        "rfdetr_basketball_v2/best/config.json",
        "rfdetr_basketball_v2/best/model.safetensors",
        "rfdetr_basketball_v2/best/preprocessor_config.json",
    ]
    assert all(re.fullmatch("[0-9a-f]{64}", sha) for sha in lock.values())


def test_main_prints_counts_and_time(
    fake: Fake, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.returns(0.5, 0.5, 0.1, 0.1, "player", 0.9)
    detector = Detector.from_sessions(fake, pose=Pose(0))
    monkeypatch.setattr(detect, "Detector", lambda *paths: detector)
    cv2.imwrite(str(tmp_path / "a.jpg"), picture())
    detect.main([str(tmp_path / "a.jpg")])
    out = capsys.readouterr().out
    assert "people: 1 player" in out and "ankles: 1" in out and " ms" in out


def test_fetch_records_a_new_file_and_refuses_a_changed_one(tmp_path: Path) -> None:
    source, dest, lock = tmp_path / "source", tmp_path / "models" / "w.pth", tmp_path / "lock.json"
    source.write_bytes(b"weights")

    fetch(source.as_uri(), dest, "a/w.pth", lock)
    assert dest.read_bytes() == b"weights" and list(json.loads(lock.read_text())) == ["a/w.pth"]
    fetch("file:///gone", dest, "a/w.pth", lock)  # already here and unchanged: nothing fetched

    dest.write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="does not match"):
        fetch(source.as_uri(), dest, "a/w.pth", lock)

    dest.unlink()
    source.write_bytes(b"other")
    with pytest.raises(SystemExit, match="does not match"):
        fetch(source.as_uri(), dest, "a/w.pth", lock)
    assert list(dest.parent.iterdir()) == []  # nothing unchecked is left behind


def test_fetch_says_what_it_records(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dest, lock = tmp_path / "config.json", tmp_path / "lock.json"
    dest.write_bytes(b"{}")  # already on disk, not in the lock
    fetch("file:///unused", dest, "a/config.json", lock)
    out = capsys.readouterr().out
    assert "a/config.json" in out and json.loads(lock.read_text())["a/config.json"] in out
    assert "commit lock.json" in out


def test_fetch_checks_the_publishers_md5(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"weights")
    with pytest.raises(SystemExit, match="MD5"):
        fetch(source.as_uri(), tmp_path / "w.pth", "w.pth", tmp_path / "lock.json", md5="0" * 32)
    assert not (tmp_path / "w.pth").exists() and not (tmp_path / "lock.json").exists()
