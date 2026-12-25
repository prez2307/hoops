"""Second looks: Astra sees the frames around each event that is in doubt, and settles it."""

import math
import pickle
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from functools import cache, partial

import cv2
import numpy as np

from film.domain.checks import ShotAnswer, apply_check, doubtful, once
from film.domain.types import Event, Position, Track
from film.models import prompts
from film.models.codex import MOST_AT_ONCE, Checks, ShotCheck, sheet
from film.pipeline import astra
from film.pipeline.astra import Question, jpeg, shrunk
from film.pipeline.runner import CHUNK_S, Context, Partial
from film.pipeline.waiting import Shut
from film.pipeline.whole import RIMS, Whole, between
from film.vision.camera import to_pixel
from film.vision.track import Views
from film.vision.video import Image, frames

FOOT_S = 0.15  # a player's feet are drawn from a position at most this far away in time
SHOT_S, OTHER_S = (-1.0, 3.0), (-1.5, 1.5)  # around the event, what a second look shows
RIM_S = (0.2, 2.6)  # after a shot, when the ball may reach the ring: from a tip-in to a heave
SHOT_FPS, RIM_FPS = 4.0, 15.0  # the ball is in the net for about 0.2 s
AT_ONCE = 3  # events in one request, each with its own one or two pictures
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
    # ponytail: the pictures of all of them are in memory at once, my guess half a gigabyte for a
    # long game. Keep the questions' hashes and make the pictures again if that is too much.
    with ThreadPoolExecutor(MOST_AT_ONCE) as pool:
        found = _look(ctx, list(pool.map(lambda one: one[2](), asked)))  # by place in `asked`
    for i, (event, letters, _) in enumerate(asked):
        answer = found.get(i)
        after[event.id] = (
            apply_check(event, ShotAnswer(**answer.model_dump()), letters)
            if answer
            else replace(event, status="needs_review")
        )
    result = pickle.dumps(
        [
            replace(stretch, events=once([after.get(e.id, e) for e in stretch.events]))
            for stretch in whole.stretches
        ]
    )
    missing = len(asked) - len(found)
    if missing:
        raise Partial(result, f"events without an answer: {missing}")
    return result


def check_words(ctx: Context) -> list[str]:
    """Every prompt of this step."""
    kinds = ("shot", "pass", "steal", "rebound", "turnover")
    return [prompts.checks([]), *(prompts.check(kind, "", 0, True) for kind in kinds)]


def _look(ctx: Context, questions: list[Question]) -> dict[int, ShotCheck]:
    """The answers there are, by place. Kept ones are read for every event before anything is asked,
    so that no event without an answer hides them. A few events share a request, and those it
    brings nothing for are asked about alone. Answers are kept one by one, as a later run may have
    an event beside others."""
    found: dict[int, ShotCheck] = {}
    for i, question in enumerate(questions):
        if known := astra.recall(ctx, question, ShotCheck):
            found[i] = known

    def ask(groups: list[list[int]], tries: int) -> None:
        def got(place: int, reply: Checks) -> bool:
            for one in reply.events:
                if 0 <= one.event < len(groups[place]):
                    i = groups[place][one.event]
                    found[i] = answer = ShotCheck(**one.model_dump(exclude={"event"}))
                    astra.keep(ctx, questions[i], answer)
            return True

        joined = []
        for group in groups:
            words = prompts.checks([(questions[i][0], len(questions[i][1])) for i in group])
            joined.append((words, [picture for i in group for picture in questions[i][1]]))
        astra.send(ctx, joined, Checks, got, tries)

    with suppress(Shut):  # the replays are worth having without the rest
        for size, tries in ((AT_ONCE, 1), (1, 2)):
            left = [i for i in range(len(questions)) if i not in found]
            ask([left[i : i + size] for i in range(0, len(left), size)], tries)
    return found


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
        close = _at_the_rim(ctx, event.t, whole, views()) if shot else []
        if close:
            pictures.append(jpeg(sheet(close, RIM_COLUMNS)))
        return prompts.check(event.type, question, at, bool(close)), pictures

    return make


def _write(image: Image, letter: str, at: tuple[float, float]) -> None:
    spot = round(at[0]) - 6, round(at[1]) + 16
    for colour, thick in (((0, 0, 0), 4), ((0, 255, 255), 2)):
        cv2.putText(image, letter, spot, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thick)


def _at_the_rim(ctx: Context, t: float, whole: Whole, views: Views) -> list[tuple[str, Image]]:
    """The ring the ball went to, close up."""
    start, until = (t + by for by in RIM_S)
    spots = [(p.x, p.y) for p in between(whole.ball, start, until)]
    if not spots:  # then the end where the players are
        near = (between(path, t - FOOT_S, t + FOOT_S) for path in whole.people.values())
        across = [p.x for rows in near for p in rows]
        if not across:
            return []
        spots = [(float(np.median(across)), RIMS["left"][1])]
    end = min(RIMS, key=lambda e: min(math.dist(spot, RIMS[e][:2]) for spot in spots))
    x, y, z = RIMS[end]
    out: list[tuple[str, Image]] = []
    for at, image in frames(ctx.video, start, until, fps=RIM_FPS):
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
