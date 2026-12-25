import struct
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from film.vision.video import browser_copy, frames, playback_rate, probe, stills

# 3 s of phone-like timing: starts at 0.5 s, gaps alternate 33 and 67 ms.
TIMES = [(500 + 100 * (i // 2) + 33 * (i % 2)) / 1000 for i in range(60)]


def bars(i: int, width: int = 640, height: int = 360) -> np.ndarray:
    """A picture that carries its frame index as eight black or white bars."""
    img = np.zeros((height, width, 3), np.uint8)
    for bit in range(8):
        img[:, bit * width // 8 : (bit + 1) * width // 8] = 255 * (i >> bit & 1)
    return img


def index_of(img: np.ndarray) -> int:
    h, w = img.shape[:2]
    return sum(1 << bit for bit in range(8) if img[h // 2, (2 * bit + 1) * w // 16].mean() > 128)


def write(
    path: Path,
    times: list[float],
    paint: Callable[[int], np.ndarray] = bars,
    audio: str | None = None,
) -> Path:
    """H.264 with B-frames and short GOPs, so packets are stored out of order and seeks matter."""
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=30, options={"g": "12", "bf": "3"})
        video.codec_context.height, video.codec_context.width = paint(0).shape[:2]
        video.codec_context.pix_fmt = "yuv420p"
        video.codec_context.time_base = Fraction(1, 1000)
        sound = out.add_stream(audio, rate=48000, layout="mono") if audio else None
        for i, t in enumerate(times):
            frame = av.VideoFrame.from_ndarray(paint(i), format="bgr24")
            frame.pts, frame.time_base = round(t * 1000), Fraction(1, 1000)
            out.mux(video.encode(frame))
        out.mux(video.encode(None))
        if sound is not None:
            # A click exactly 1.0 s into the file's timeline, sound running from 0.5 s to 2.5 s.
            samples = np.zeros((1, 96000), np.int16)
            samples[0, 24000:24480] = 20000
            chunk = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
            chunk.sample_rate, chunk.pts, chunk.time_base = 48000, 24000, Fraction(1, 48000)
            out.mux(sound.encode(chunk))
            out.mux(sound.encode(None))
    return path


def click_time(path: Path) -> float:
    with av.open(str(path)) as video:
        for frame in video.decode(audio=0):
            loud = np.flatnonzero(np.abs(frame.to_ndarray()[0]) > 0.2 * _full(frame))
            if loud.size:
                assert frame.time is not None
                return float(frame.time + loud[0] / frame.sample_rate)
    raise AssertionError("no click")


def _full(frame: av.AudioFrame) -> float:
    return 1.0 if frame.format.name.startswith("flt") else 32767.0


@pytest.fixture(scope="module")
def uneven(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write(tmp_path_factory.mktemp("v") / "uneven.mp4", TIMES)


@pytest.fixture(scope="module")
def doubled(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("v") / "doubled.mp4"
    return write(path, [i / 30 for i in range(60)], lambda i: bars(i // 2))


@pytest.fixture(scope="module")
def rotated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Stored 640x360 with a white top-left corner and a 90 degree display flag, as phones do."""

    def corner(i: int) -> np.ndarray:
        img = np.zeros((360, 640, 3), np.uint8)
        img[:100, :100] = 255
        return img

    path = write(tmp_path_factory.mktemp("v") / "rotated.mp4", [i / 30 for i in range(5)], corner)
    return turn(path)


def turn(path: Path) -> Path:
    """Set the 90 degree display flag. PyAV cannot write it, so patch the track header's matrix."""
    data = path.read_bytes()
    upright = struct.pack(">9i", 1 << 16, 0, 0, 0, 1 << 16, 0, 0, 0, 1 << 30)
    turned = struct.pack(">9i", 0, 1 << 16, 0, -(1 << 16), 0, 0, 0, 0, 1 << 30)
    at = data.index(upright, data.index(b"tkhd"))
    path.write_bytes(data[:at] + turned + data[at + 36 :])
    return path


def test_times_come_from_the_file(uneven: Path) -> None:
    video = probe(uneven)
    assert video.times == pytest.approx(TIMES, abs=0.002)
    assert video.start_s == pytest.approx(0.5, abs=0.002)
    assert video.duration_s == pytest.approx(3.0, abs=0.05)
    assert (video.width, video.height) == (640, 360)


@pytest.mark.parametrize("start, end", [(0, 10), (0.5, 0.6), (1.7, 2.45), (3.3, 9), (5, 6)])
def test_frames_agree_with_times(uneven: Path, start: float, end: float) -> None:
    times = probe(uneven).times
    want = [(t, i) for i, t in enumerate(times) if start <= t < end]
    assert [(t, index_of(img)) for t, img in frames(uneven, start, end)] == want


def test_frames_of_a_stream_without_a_seek_index(tmp_path: Path) -> None:
    # MPEG-TS starts late and seeks roughly: nothing may be skipped, at the start or midway.
    src = write(tmp_path / "s.ts", TIMES)
    times = probe(src).times
    assert len(times) == 60
    for start in (0.0, times[0], times[13], times[40] + 0.001):
        assert [t for t, _ in frames(src, start, 99)] == [t for t in times if t >= start]


def test_sampling_returns_real_frames(uneven: Path) -> None:
    times = probe(uneven).times
    got = [(t, index_of(img)) for t, img in frames(uneven, 0.5, 2.5, fps=10)]
    # The real frame nearest each tick, each one once.
    nearest = [min(range(60), key=lambda i: abs(times[i] - (0.5 + k / 10))) for k in range(20)]
    assert got == [(times[i], i) for i in sorted(set(nearest))]


def test_sampling_faster_than_the_video_never_repeats(uneven: Path) -> None:
    got = [t for t, _ in frames(uneven, 0, 2, fps=240)]
    assert got == [t for t in probe(uneven).times if t < 2]


def test_browser_copy_keeps_every_time(uneven: Path, tmp_path: Path) -> None:
    copy = tmp_path / "c.mp4"
    browser_copy(uneven, copy)
    assert probe(copy).times == pytest.approx(probe(uneven).times, abs=0.002)
    assert [index_of(img) for _, img in frames(copy, 0, 10)] == list(range(60))
    with av.open(str(copy)) as video:
        assert video.streams.video[0].codec_context.name == "h264"
        assert not video.streams.audio


@pytest.mark.parametrize("codec", ["aac", "pcm_s16le"])
def test_browser_copy_keeps_the_sound_in_place(tmp_path: Path, codec: str) -> None:
    src = write(tmp_path / "s.mov", TIMES, audio=codec)
    copy = tmp_path / "c.mp4"
    browser_copy(src, copy)
    assert probe(copy).times == pytest.approx(TIMES, abs=0.002)
    with av.open(str(copy)) as video:
        assert video.streams.audio[0].codec_context.name == "aac"
    assert click_time(copy) == pytest.approx(click_time(src), abs=0.005)


@pytest.mark.parametrize(
    "size, expected",
    [((1920, 1080), (1280, 720)), ((1080, 1920), (720, 1280)), ((320, 240), (320, 240))],
)
def test_browser_copy_is_720p_and_never_upscales(
    tmp_path: Path, size: tuple[int, int], expected: tuple[int, int]
) -> None:
    src = write(tmp_path / "s.mp4", [0, 1 / 30], lambda i: bars(i, *size))
    browser_copy(src, tmp_path / "c.mp4")
    video = probe(tmp_path / "c.mp4")
    assert (video.width, video.height) == expected


def test_doubled_frames_are_noticed(doubled: Path) -> None:
    assert playback_rate(doubled, 0, 2) == pytest.approx(0.5, abs=0.05)


def test_a_small_moving_ball_is_not_a_repeat(tmp_path: Path) -> None:
    def ball(i: int) -> np.ndarray:
        img = np.full((360, 640, 3), 90, np.uint8)
        img[100:112, 20 + 8 * i : 32 + 8 * i] = (0, 120, 230)
        return img

    src = write(tmp_path / "ball.mp4", [i / 30 for i in range(60)], ball)
    assert playback_rate(src, 0, 2) > 0.95


def test_phone_rotation_swaps_size(rotated: Path) -> None:
    assert (probe(rotated).width, probe(rotated).height) == (360, 640)


def test_rotated_video_is_turned_upright(rotated: Path, tmp_path: Path) -> None:
    browser_copy(rotated, tmp_path / "c.mp4")
    assert (probe(tmp_path / "c.mp4").width, probe(tmp_path / "c.mp4").height) == (360, 640)
    for path in (rotated, tmp_path / "c.mp4"):
        _, img = next(frames(path, 0, 1))
        assert img.shape == (640, 360, 3)
        # Turned a quarter clockwise, the stored top-left corner ends up top-right.
        assert img[50, 310].mean() > 200 and img[50, 50].mean() < 50


def solid(path: Path, yuv: tuple[int, int, int], full: bool) -> Path:
    """One colour, given as raw YUV values: full range, or limited range tagged BT.709."""
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=30)
        context = video.codec_context
        context.width, context.height = 1440, 1080
        context.pix_fmt = "yuvj420p" if full else "yuv420p"
        if full:
            context.color_range = 2
        else:
            context.colorspace = context.color_primaries = context.color_trc = 1
        for i in range(2):
            frame = av.VideoFrame(1440, 1080, context.pix_fmt)
            for plane, value in zip(frame.planes, yuv, strict=True):
                np.frombuffer(plane, np.uint8)[:] = value
            frame.pts = i
            out.mux(video.encode(frame))
        out.mux(video.encode(None))
    return path


def shown(path: Path) -> list[float]:
    """The RGB a player shows: the stored YUV read the way the file's own tags say."""
    with av.open(str(path)) as video:
        context = video.streams.video[0].codec_context
        frame = next(video.decode(video=0))
        y, u, v = (float(np.median(np.frombuffer(p, np.uint8))) for p in frame.planes)
        kr, kb = (0.2126, 0.0722) if context.colorspace == 1 else (0.299, 0.114)
        if context.color_range == 2:
            luma, cb, cr = y, u - 128, v - 128
        else:
            luma, cb, cr = (y - 16) * 255 / 219, (u - 128) * 255 / 224, (v - 128) * 255 / 224
    r, b = luma + 2 * (1 - kr) * cr, luma + 2 * (1 - kb) * cb
    return [r, (luma - kr * r - kb * b) / (1 - kr - kb), b]


@pytest.mark.parametrize("rotate", [False, True], ids=["upright", "rotated"])
@pytest.mark.parametrize(
    "yuv, full", [((148, 85, 53), False), ((154, 75, 39), True)], ids=["bt709", "full"]
)
def test_browser_copy_keeps_the_colour(
    tmp_path: Path, yuv: tuple[int, int, int], full: bool, rotate: bool
) -> None:
    src = solid(tmp_path / "s.mp4", yuv, full)
    if rotate:
        turn(src)
    browser_copy(src, tmp_path / "c.mp4")
    assert shown(tmp_path / "c.mp4") == pytest.approx(shown(src), abs=3)


def test_stills_are_spread_over_the_video_at_their_own_times(tmp_path: Path) -> None:
    times = [i / 10 for i in range(200)]
    path = write(tmp_path / "a.mp4", times)
    found = list(stills(path, 0.0, 20.0, 5.0))
    assert len(found) == 4
    for tick, (t, image) in enumerate(found):
        assert 5 * tick - 1.3 < t <= 5 * tick  # one frame in 12 is stored whole here
        assert index_of(image) == round(t * 10)
    # Asked for more often than there are whole frames, it gives each of them once.
    often = [t for t, _ in stills(path, 0.0, 20.0, 0.1)]
    assert often == sorted(set(often)) and 17 <= len(often) <= 30
