"""Second looks: Astra sees the frames around each event that is in doubt, and settles it."""

import math
import pickle
from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial

import cv2
import numpy as np

from film.domain.checks import ShotAnswer, apply_check, doubtful
from film.domain.types import BallPoint, Event, Position, Track
from film.models import prompts
from film.models.codex import ShotCheck, sheet
from film.pipeline.astra import Question, ask_all, jpeg, shrunk
from film.pipeline.runner import CHUNK_S, Context
from film.pipeline.whole import RIMS, Whole, between
from film.vision.camera import to_pixel
from film.vision.track import Views
from film.vision.video import Image, frames

FOOT_S = 0.15  # a player's feet are drawn from a position at most this far away in time
SHOT_S, OTHER_S = (-1.0, 3.0), (-1.5, 1.5)  # around the event, what a second look shows
SHOT_FPS, RIM_FPS = 4.0, 10.0
CHECK_COLUMNS, CHECK_WIDTH = 3, 640
RIM_COLUMNS, RIM_WIDTH = 6, 320
RIM_FT = 5.0  # shown on each side of the ring


def _foot(path: list[Position], t: float) -> tuple[float, float] | None:
    near = min(between(path, t - FOOT_S, t + FOOT_S), key=lambda p: abs(p.t - t), default=None)
    return near.img if near else None


def checks(ctx: Context) -> bytes:
    whole: Whole = pickle.loads(ctx.read("game"))

    @cache
    def views(chunk: int) -> Views:
        known = chunk in ctx.inputs["camera"]
        return Views(pickle.loads(ctx.read("camera", chunk)) if known else [])

    asked: list[tuple[Event, dict[str, Track], Callable[[], Question]]] = []
    after: dict[int, Event] = {}
    for event in (event for stretch in whole.stretches for event in stretch.events):
        question = doubtful(event)
        # No stat uses a whistle, so none is worth a request.
        if question is None or event.type == "whistle":
            continue
        letters = _letters(whole, event.t)
        if not letters:  # nobody to point at: only the owner can say
            after[event.id] = replace(event, status="needs_review")
            continue
        chunk = int((event.t - ctx.start_s) // CHUNK_S)
        make = _question(ctx, whole, event, question, letters, partial(views, chunk))
        asked.append((event, letters, make))
    asked.sort(key=lambda one: one[0].type != "shot")
    answers = ask_all(ctx, "checks", [make for _, _, make in asked], ShotCheck)
    for (event, letters, _), answer in zip(asked, answers, strict=True):
        after[event.id] = (
            apply_check(event, ShotAnswer(**answer.model_dump()), letters)
            if answer
            else replace(event, status="needs_review")
        )
    return pickle.dumps(
        [
            replace(stretch, events=[after.get(e.id, e) for e in stretch.events])
            for stretch in whole.stretches
        ]
    )


def _letters(whole: Whole, t: float) -> dict[str, Track]:
    """A letter for each player in the picture, from the left. The order must not come from the
    tracks' ids: those can change as the game grows, and the question would be a new one."""
    spots = [
        (foot, track)
        for track in whole.tracks
        if track.side in ("home", "away") and (foot := _foot(whole.people[track.id], t))
    ]
    spots.sort(key=lambda one: one[0])
    return {chr(ord("A") + i): track for i, (_, track) in enumerate(spots[:26])}


def _question(
    ctx: Context,
    whole: Whole,
    event: Event,
    question: str,
    letters: dict[str, Track],
    views: Callable[[], Views],
) -> Callable[[], Question]:
    def make() -> Question:
        shot = event.type == "shot"
        a, b = (event.t + by for by in (SHOT_S if shot else OTHER_S))
        cells: list[tuple[str, Image]] = []
        at = 0  # the frame it happened in
        for t, image in frames(ctx.video, max(a, ctx.start_s), b, fps=SHOT_FPS):
            at += t < event.t - 1e-6
            small = shrunk(image, CHECK_WIDTH)
            scale = small.shape[1] / image.shape[1]
            for letter, track in letters.items():
                foot = _foot(whole.people[track.id], t)
                if foot:
                    _write(small, letter, (foot[0] * scale, foot[1] * scale))
            cells.append((f"{len(cells)}", small))
        pictures = [jpeg(sheet(cells, CHECK_COLUMNS))]
        close = _at_the_rim(ctx, event.t, b, whole.ball, views()) if shot else []
        if close:
            pictures.append(jpeg(sheet(close, RIM_COLUMNS)))
        return prompts.check(event.type, question, at, bool(close)), pictures

    return make


def _write(image: Image, letter: str, at: tuple[float, float]) -> None:
    spot = round(at[0]) - 6, round(at[1]) + 16
    for colour, thick in (((0, 0, 0), 4), ((0, 255, 255), 2)):
        cv2.putText(image, letter, spot, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thick)


def _at_the_rim(
    ctx: Context, t: float, until: float, ball: list[BallPoint], views: Views
) -> list[tuple[str, Image]]:
    """The ring the ball went to, close up."""
    flight = between(ball, t, until)
    if not flight:
        return []
    end = min(RIMS, key=lambda e: min(math.dist((b.x, b.y), RIMS[e][:2]) for b in flight))
    x, y, z = RIMS[end]
    out: list[tuple[str, Image]] = []
    for at, image in frames(ctx.video, t, until, fps=RIM_FPS):
        view = views.at(at)
        if view is None:
            continue
        middle, above = to_pixel(view, (x, y, z)), to_pixel(view, (x, y, z + RIM_FT))
        half = math.dist(middle, above)
        height, width = image.shape[:2]
        if not (half >= 4 and 0 <= middle[0] < width and 0 <= middle[1] < height):  # or nan
            continue
        # Moved in from the edges, so that every picture has the same size.
        half = min(half, width / 2, height / 2)
        left = round(min(max(middle[0] - half, 0), width - 2 * half))
        top = round(min(max(middle[1] - half, 0), height - 2 * half))
        crop = image[top : top + round(2 * half), left : left + round(2 * half)]
        big = cv2.resize(crop, (RIM_WIDTH, RIM_WIDTH), interpolation=cv2.INTER_CUBIC)
        out.append((f"{len(out)}", np.asarray(big, np.uint8)))
    return out
