"""Reading video by each frame's own timestamp, and the H.264 copy for the browser.

Every time is the file's presentation time in seconds: never frame number divided by frame
rate, and not shifted to start at zero. Frames are streamed, never held in memory at once.

Chunked reading and the H.264 writer are ported from CourtIntel pipeline/video.py
(MIT, see THIRD_PARTY.md), with its frame-count timing replaced.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import numpy.typing as npt
from av.audio.stream import AudioStream
from av.video.stream import VideoStream

Image = npt.NDArray[np.uint8]

# A frame is a repeat when, shrunk to this width, almost no pixel moved. Re-encoding a doubled
# frame shifts pixels by a few grey levels; a moving ball changes a few pixels by much more.
# Tune these on real footage.
REPEAT_WIDTH = 320
REPEAT_LEVEL = 12  # grey levels a pixel must change to count
REPEAT_SHARE = 0.0001  # share of changed pixels a repeat may have


@dataclass
class Video:
    path: Path
    width: int  # as displayed, after the phone's rotation flag
    height: int
    start_s: float
    duration_s: float
    times: list[float]


def _seconds(stamp: int, stream: VideoStream) -> float:
    assert stream.time_base is not None
    return float(stamp * stream.time_base)


def _decode(path: Path, start_s: float, end_s: float) -> Iterator[tuple[float, av.VideoFrame]]:
    """Frames with start_s <= time < end_s, found by seeking: a game is two hours long."""
    back = 0.0
    while True:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            assert stream.time_base is not None
            first = _seconds(stream.start_time or 0, stream)
            target = start_s - back
            # The opening frames need no seek, and some formats (.ts) cannot seek back to them.
            if target > first:
                container.seek(int(target / stream.time_base), stream=stream)
            decoded = container.decode(stream)
            head = next(decoded, None)
            late = head is None or head.pts is None or _seconds(head.pts, stream) > start_s
            if target > first and late:
                back = max(1.0, back * 2)  # the seek landed late, so start further back
                continue
            last = float("-inf")
            while head is not None:
                stamp = head.pts if head.pts is not None else head.dts
                if stamp is not None:
                    time = _seconds(stamp, stream)
                    if time >= end_s:
                        return
                    if time >= start_s and time > last:
                        last = time
                        yield time, head
                head = next(decoded, None)
            return


def _turn(image: npt.NDArray[Any], rotation: int) -> Image:
    """Apply the rotation flag (degrees anticlockwise), which the decoder leaves to us."""
    return np.ascontiguousarray(np.rot90(image, rotation // 90), dtype=np.uint8)


def _turn_yuv(frame: av.VideoFrame, rotation: int) -> av.VideoFrame:
    """_turn for a yuv420p frame, plane by plane: a trip through RGB would shift the colours."""
    width, height = frame.width, frame.height
    if rotation % 180:
        width, height = height, width
    turned = av.VideoFrame(width, height, "yuv420p")
    for source, target in zip(frame.planes, turned.planes, strict=True):
        # Rows are padded to line_size, so cut the padding off on both sides.
        old = np.frombuffer(source, np.uint8).reshape(source.height, source.line_size)
        new = np.frombuffer(target, np.uint8).reshape(target.height, target.line_size)
        new[:, : target.width] = _turn(old[:, : source.width], rotation)
    return turned


def _first_frame(path: Path) -> av.VideoFrame:
    with av.open(str(path)) as container:
        return next(container.decode(video=0))


def probe(path: Path) -> Video:
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        # Packet timestamps need no decoding. B-frames store them out of order, hence the sort.
        stamps = {
            packet.pts if packet.pts is not None else packet.dts
            for packet in container.demux(stream)
            if not packet.is_discard
        }
        times = sorted(_seconds(stamp, stream) for stamp in stamps if stamp is not None)
    if not times:
        raise ValueError(f"No frames in {path}")
    first = _first_frame(path)
    width, height = first.width, first.height
    if first.rotation % 180:
        width, height = height, width
    last_gap = times[-1] - times[-2] if len(times) > 1 else 0.0
    return Video(path, width, height, times[0], times[-1] - times[0] + last_gap, times)


def _nearest(
    source: Iterator[tuple[float, av.VideoFrame]], start_s: float, end_s: float, fps: float
) -> Iterator[tuple[float, av.VideoFrame]]:
    """The real frame nearest each tick, each frame at most once."""
    tick = 0
    previous = None
    for current in source:
        if previous is not None:
            wanted = False
            halfway = (previous[0] + current[0]) / 2
            while (at := start_s + tick / fps) < end_s and at <= halfway:
                wanted = True
                tick += 1
            if wanted:
                yield previous
        previous = current
    if previous is not None and start_s + tick / fps < end_s:
        yield previous


def frames(
    path: Path, start_s: float, end_s: float, fps: float | None = None
) -> Iterator[tuple[float, Image]]:
    """(time, BGR picture) for start_s <= time < end_s. With fps, only those nearest each tick."""
    for time, picture in peeks(path, start_s, end_s, fps):
        yield time, picture()


def peeks(
    path: Path, start_s: float, end_s: float, fps: float | None = None
) -> Iterator[tuple[float, Callable[[], Image]]]:
    """`frames`, with each picture made only when asked for: most of a 60 fps video is not looked
    at, and making the picture takes about as long as decoding it."""
    source = _decode(path, start_s, end_s)
    if fps is not None:
        source = _nearest(source, start_s, end_s, fps)
    for time, frame in source:
        yield time, partial(_picture, frame)


def _picture(frame: av.VideoFrame) -> Image:
    return _turn(frame.to_ndarray(format="bgr24"), frame.rotation)


def stills(
    path: Path, start_s: float, end_s: float, every_s: float
) -> Iterator[tuple[float, Image]]:
    """(time, BGR picture) about every `every_s`, for an overview of a whole game.

    Only frames that are stored whole are read, the one at or before each tick, because decoding
    two hours takes many minutes. Phones and web videos store one every 1 to 10 s, so with fewer
    of them than ticks there are fewer pictures.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None
        last = float("-inf")
        for tick in range(math.ceil((end_s - start_s) / every_s)):
            if tick:  # some formats (.ts) cannot seek back to the opening
                at = start_s + tick * every_s
                container.seek(int(at / stream.time_base), stream=stream)
            frame = next(container.decode(stream), None)
            stamp = frame.pts if frame else None
            if frame and stamp is not None and (time := _seconds(stamp, stream)) > last:
                last = time
                yield time, _turn(frame.to_ndarray(format="bgr24"), frame.rotation)


def browser_copy(src: Path, dst: Path) -> None:
    """H.264 at 720p (never upscaled), upright, with the source's timestamps and sound."""
    first = _first_frame(src)
    rotation = first.rotation
    short = min(first.width, first.height)
    target = min(short, 720)
    # yuv420p needs even sides.
    width, height = (side * target // short // 2 * 2 for side in (first.width, first.height))

    with (
        av.open(str(src)) as source,
        av.open(str(dst), "w", format="mp4", options={"movflags": "faststart"}) as out,
    ):
        video = source.streams.video[0]
        video.codec_context.thread_type = "AUTO"
        assert video.time_base is not None
        copy = out.add_stream(
            "libx264", rate=video.average_rate, options={"crf": "23", "preset": "veryfast"}
        )
        encoder = copy.codec_context
        encoder.width, encoder.height = (height, width) if rotation % 180 else (width, height)
        encoder.pix_fmt = "yuv420p"
        encoder.time_base = video.time_base
        encoder.colorspace = video.codec_context.colorspace
        encoder.color_primaries = video.codec_context.color_primaries
        encoder.color_trc = video.codec_context.color_trc
        # Full-range sources keep their values, so the copy must say they are full range.
        color_range = first.color_range
        encoder.color_range = color_range

        sound = source.streams.audio[0] if source.streams.audio else None
        # AAC is copied untouched, anything else is re-encoded so browsers can play it.
        remux = sound is not None and sound.codec_context.name == "aac"
        sound_copy: AudioStream | None = None
        if sound is not None and remux:
            sound_copy = out.add_stream_from_template(sound)
        elif sound is not None:
            settings = sound.codec_context
            sound_copy = out.add_stream("aac", rate=settings.rate, layout=settings.layout)

        last = None
        for packet in source.demux([video] if sound is None else [video, sound]):
            if remux and packet.stream is sound:
                if packet.dts is not None:  # the empty end-of-stream packet has none
                    assert sound_copy is not None
                    packet.stream = sound_copy
                    out.mux(packet)
                continue
            for frame in packet.decode():
                if isinstance(frame, av.AudioFrame):
                    assert sound_copy is not None and frame.pts is not None
                    assert frame.time_base is not None
                    # Count in samples: coarser clocks (MP3 in AVI) make the encoder collide.
                    frame.pts = round(frame.pts * frame.time_base * frame.sample_rate)
                    frame.time_base = Fraction(1, frame.sample_rate)
                    out.mux(sound_copy.encode(frame))
                    continue
                assert isinstance(frame, av.VideoFrame)
                stamp = frame.pts if frame.pts is not None else frame.dts
                if stamp is None or (last is not None and stamp <= last):
                    continue
                last = stamp
                small = frame.reformat(
                    width,
                    height,
                    "yuv420p",
                    src_color_range=color_range,
                    dst_color_range=color_range,
                )
                if rotation:
                    small = _turn_yuv(small, rotation)
                small.pts, small.time_base = stamp, video.time_base
                small.pict_type = 0  # let the encoder choose its own keyframes
                out.mux(copy.encode(small))
        out.mux(copy.encode(None))
        if sound_copy is not None and not remux:
            out.mux(sound_copy.encode(None))


def playback_rate(path: Path, start_s: float, end_s: float) -> float:
    """Share of frames that are not repeats of the one before: 0.5 when every frame is doubled."""

    def shrunk() -> Iterator[Image]:
        for _, frame in _decode(path, start_s, end_s):
            height = max(1, frame.height * REPEAT_WIDTH // frame.width)
            small = frame.reformat(REPEAT_WIDTH, height, "gray", interpolation="AREA")
            yield np.asarray(small.to_ndarray(), dtype=np.uint8)

    moved = [
        np.count_nonzero(cv2.absdiff(a, b) > REPEAT_LEVEL) > a.size * REPEAT_SHARE
        for a, b in pairwise(shrunk())
    ]
    return sum(moved) / len(moved) if moved else 1.0
