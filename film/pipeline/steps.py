"""The steps of a game, from the video to what is known of each 30 s chunk. Each one reads what it
needs, calls the code that does the work, and stores the outcome. whole.py and checks.py have
the steps after those.

Step results are pickles: only this program writes them, into its own folder.
"""

import pickle
from collections.abc import Callable, Iterable, Iterator
from functools import cache, partial
from pathlib import Path

import numpy as np

from film.domain.court import Court
from film.domain.types import Anchor, AnchorPoint, Box
from film.models import prompts
from film.models.codex import (
    AnchorFrame,
    Anchors,
    CourtPoints,
    NoAnswer,
    PlayLog,
    PlaySheet,
    sheet,
)
from film.pipeline import astra
from film.pipeline.astra import Question, ask, jpeg, shrunk, side_by_side
from film.pipeline.checks import check_words, checks
from film.pipeline.replay import browser_key
from film.pipeline.runner import CHUNK_S, Context, Step
from film.pipeline.whole import RIMS, Logged, Plays, Span, Tracked, game, replay, roster
from film.vision.ball import ball_track
from film.vision.camera import View, solve_marks
from film.vision.detect import MODELS, Detector, Seen, detect_chunk
from film.vision.follow import find_again, find_marks, follow, judge
from film.vision.identity import identify
from film.vision.looks import anchor_times
from film.vision.track import follow_people
from film.vision.video import Image, browser_copy, frames, stills

STILL_S = 5.0  # between the frames that show whether the game is being played
STILLS = 30  # of them in one request
STILL_COLUMNS, STILL_WIDTH = 5, 384
PAD_S = 5.0  # play may begin this long before the first frame that shows it, and end after
COURT_PLACES = 40  # moments of play offered to find_marks, which reads at most 24
FULL_WIDTH = 1920
LOG_FPS, LOG_FRAMES, LOG_COLUMNS, LOG_WIDTH = 3.0, 16, 4, 480  # frames are on each sheet
PILE_S = 0.3  # a pile of players shorter than this is a crossing; two closer than this are one
MOST_PILED_S = 3.0  # of extra looks in a chunk: each second of them costs about a request
NO_COURT = 3  # frames without an answer, and none with one, before it is taken for an outage
TRY_AGAIN = 20  # chunks before Astra is asked again for a court it could not find


# --- The whole game, before the chunks


def _prepare(ctx: Context) -> bytes:
    target = ctx.store.path(browser_key(ctx.game_id))
    part = target.with_name("browser.part.mp4")
    part.parent.mkdir(parents=True, exist_ok=True)
    browser_copy(ctx.video, part)
    part.replace(target)
    return b""


def _plays(ctx: Context) -> bytes:
    shots: list[tuple[float, Image]] = []
    size = (0, 0)
    for t, image in stills(ctx.video, ctx.start_s, ctx.end_s, STILL_S):
        size = (image.shape[1], image.shape[0])
        shots.append((t, shrunk(image, STILL_WIDTH)))
    if not shots:
        raise ValueError("No frame of the video could be read")
    groups = [shots[i : i + STILLS] for i in range(0, len(shots), STILLS)]

    def question(group: list[tuple[float, Image]]) -> Question:
        cells = [(str(i), image) for i, (_, image) in enumerate(group)]
        return prompts.PLAYS, [jpeg(sheet(cells, STILL_COLUMNS))]

    def answer_to(group: list[tuple[float, Image]]) -> PlaySheet | None:
        return ask(ctx, "plays", question(group), PlaySheet, _every_frame(len(group)))

    answers = side_by_side(ctx, [partial(answer_to, group) for group in groups])
    dead, scores = set(), []
    for group, answer in zip(groups, answers, strict=True):
        if answer is None:
            continue
        said = {one.frame: one.state for one in answer.frames}
        dead |= {t for i, (t, _) in enumerate(group) if said.get(i) == "dead"}
        if answer.scoreboard:
            scores.append((group[-1][0], answer.scoreboard))
    # What nobody called dead is live: a play left out is worse than a few requests too many.
    spans = _spans([(t, t not in dead) for t, _ in shots], ctx.start_s, ctx.end_s)
    return astra.whole(pickle.dumps(Plays(spans, size, scores)), answers.count(None))


def _every_frame(count: int) -> Callable[[PlaySheet | Anchors], bool]:
    return lambda answer: set(range(count)) <= {one.frame for one in answer.frames}


def _spans(shown: list[tuple[float, bool]], start_s: float, end_s: float) -> list[Span]:
    """Live stretches. Between a live and a dead frame it counts as live."""
    out: list[Span] = []
    for i, (t, live) in enumerate(shown):
        if not live:
            continue
        before = shown[i - 1][0] if i else start_s
        after = shown[i + 1][0] if i + 1 < len(shown) else end_s
        a = max(start_s, min(before, t - PAD_S))
        b = min(end_s, max(after, t + PAD_S))
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(b, out[-1][1])
        else:
            out.append((a, b))
    return out


class _Marks:
    """Astra's marks on the court, for find_marks and find_again."""

    def __init__(self, ctx: Context, step: str):
        self.ctx, self.step = ctx, step
        self.asked = self.missing = 0

    def read(self, image: Image) -> dict[str, tuple[float, float, bool]]:
        height, width = image.shape[:2]
        question = prompts.court(width, height), [jpeg(image)]
        points = ask(self.ctx, self.step, question, CourtPoints)
        self.asked += 1
        self.missing += points is None
        if self.missing == self.asked and (self.ctx.careful or self.asked == NO_COURT):
            raise NoAnswer(astra.NOTHING)
        return {p.name: (p.x, p.y, p.sure) for p in points.points} if points else {}

    def check(self) -> None:
        """No answer at all is not the same as no court."""
        if self.asked and self.missing == self.asked:
            raise NoAnswer(astra.NOTHING)


def _court(ctx: Context) -> bytes:
    """The marked frames, as views. Empty when no court was found."""
    plays: Plays = pickle.loads(ctx.read("plays"))
    reader = _Marks(ctx, "court")
    marks = find_marks(ctx.video, _places(plays.live, COURT_PLACES), reader.read)
    reader.check()
    views = solve_marks(marks, plays.size, Court())[1] if marks else {}
    return astra.whole(pickle.dumps(judge(ctx.video, views) if views else {}), reader.missing)


def _places(spans: list[Span], count: int) -> list[float]:
    """Moments spread evenly over the time of play."""
    lengths = np.array([b - a for a, b in spans])
    if not len(lengths):
        return []
    ends = np.cumsum(lengths)
    out = []
    for at in (np.arange(count) + 0.5) / count * ends[-1]:
        i = int(np.searchsorted(ends, at))
        out.append(float(spans[i][0] + at - (ends[i] - lengths[i])))
    return out


# --- Each chunk


def _live(ctx: Context) -> list[Span]:
    """The stretches of play in this chunk, overlap included. None when all it has is overlap."""
    plays: Plays = pickle.loads(ctx.read("plays"))
    parts = [(max(a, ctx.start_s), min(b, ctx.end_s)) for a, b in plays.live]
    return [(a, b) for a, b in parts if a < b and a < ctx.start_s + CHUNK_S]


@cache
def detector() -> Detector:
    """One for the program: only the detection lane uses it."""
    return Detector(MODELS / "people.onnx", MODELS / "details.onnx", MODELS / "pose.onnx")


def _detect(ctx: Context) -> bytes:
    return pickle.dumps(
        [seen for a, b in _live(ctx) for seen in detect_chunk(detector(), ctx.video, a, b)]
    )


def _camera(ctx: Context) -> bytes:
    seen: list[Seen] = pickle.loads(ctx.read("detect"))
    people = _nearest_people(seen)
    reader = _Marks(ctx, "camera")
    views = [view for a, b in _live(ctx) for view in _views(ctx, reader, people, a, b)]
    return astra.whole(pickle.dumps(views), reader.missing)


def _nearest_people(seen: list[Seen]) -> Callable[[float], list[Box]]:
    found = [(s.t, s.people) for s in seen if s.people is not None]
    times = np.array([t for t, _ in found])

    def people(t: float) -> list[Box]:
        i = int(np.abs(times - t).argmin()) if len(times) else -1
        return found[i][1] if i >= 0 and abs(times[i] - t) <= 0.1 else []

    return people


def _views(
    ctx: Context, reader: _Marks, people: Callable[[float], list[Box]], a: float, b: float
) -> list[View]:
    """The camera through one stretch. The court step's marked frames come first. When they do not
    fit, the camera was moved: then what an earlier chunk found after the move, then Astra."""
    marked: dict[float, View] = pickle.loads(ctx.read("court"))
    views = follow(ctx.video, marked, people, a, b)
    if not _lost(views):
        return views
    assert ctx.chunk is not None

    def key(chunk: int) -> str:
        return f"games/{ctx.game_id}/moved/{chunk}.bin"

    tried = next((c for c in range(ctx.chunk - 1, -1, -1) if ctx.store.exists(key(c))), None)
    if tried is not None:
        moved: dict[float, View] = pickle.loads(ctx.store.get(key(tried)))
        if moved:
            again = follow(ctx.video, moved, people, a, b)
            if not _lost(again):
                return again
        elif ctx.chunk - tried < TRY_AGAIN:
            return views  # up to 24 requests, and just now they gave nothing
    views = find_again(ctx.video, views, reader.read, people)
    reader.check()
    good = [] if _lost(views) else [view for view in views if view.ok]
    some = good[:: max(1, len(good) // 5)]
    fresh = judge(ctx.video, {view.t: view for view in some}) if some else {}
    fresh = {t: view for t, view in fresh.items() if view.ok}
    if fresh or not reader.missing:  # with answers missing, nothing found means little
        ctx.store.put(key(ctx.chunk), pickle.dumps(fresh))
    return views


def _lost(views: list[View]) -> bool:
    return 2 * sum(view.ok for view in views) < len(views)


def _anchors(ctx: Context) -> bytes:
    """Astra's looks, one list for each request."""
    seen: list[Seen] = pickle.loads(ctx.read("detect"))
    piles = _piles(seen)
    groups: list[list[float]] = []
    pictures: dict[float, tuple[float, bytes]] = {}  # by wanted time: the frame's own, and it
    size, scale = (0, 0), 1.0
    for a, b in _live(ctx):
        wanted = anchor_times(a, b, piles)
        for ask_t, (t, image) in _frames_at(ctx.video, {t for group in wanted for t in group}, b):
            small = shrunk(image, FULL_WIDTH)
            size, scale = (small.shape[1], small.shape[0]), image.shape[1] / small.shape[1]
            pictures[ask_t] = t, jpeg(small)
        groups += [[t for t in group if t in pictures] for group in wanted]
    groups = [group for group in groups if group]

    def question(group: list[float]) -> Question:
        return prompts.anchors(len(group), *size), [pictures[t][1] for t in group]

    def answer_to(group: list[float]) -> Anchors | None:
        return ask(ctx, "anchors", question(group), Anchors, _every_frame(len(group)))

    answers = side_by_side(ctx, [partial(answer_to, group) for group in groups])
    looks = [
        [
            _look(pictures[group[frame.frame]][0], frame, scale)
            for frame in answer.frames
            if 0 <= frame.frame < len(group)
        ]
        for group, answer in zip(groups, answers, strict=True)
        if answer
    ]
    return astra.whole(pickle.dumps(looks), answers.count(None))


def _look(t: float, frame: AnchorFrame, scale: float) -> Anchor:
    players = [
        AnchorPoint(p.id, p.team, p.number, (p.foot_x * scale, p.foot_y * scale), p.sure)
        for p in frame.players
    ]
    ball = (frame.ball.x * scale, frame.ball.y * scale) if frame.ball else None
    return Anchor(t, players, ball, frame.holder)


def _frames_at(
    video: Path, times: Iterable[float], end_s: float
) -> Iterator[tuple[float, tuple[float, Image]]]:
    """Each wanted time with the first frame from then on, reading the video once."""
    left = sorted(times)
    if not left:
        return
    for t, image in frames(video, left[0] - 1e-3, end_s):
        while left and t >= left[0] - 1e-3:
            yield left.pop(0), (t, image)
        if not left:
            return


def _piles(seen: list[Seen]) -> list[Span]:
    """When players hide each other so much that tracks may swap: two pairs at once, each with
    one mostly behind the other. The longest first, up to MOST_PILED_S."""
    spans: list[Span] = []
    for s in seen:
        boxes = [(b.x1, b.y1, b.x2, b.y2) for b in s.people or [] if b.kind == "player"]
        if len(boxes) < 3:
            continue
        a = np.array(boxes)
        shared = np.minimum(a[:, None, 2:], a[None, :, 2:]) - np.maximum(
            a[:, None, :2], a[None, :, :2]
        )
        area = (a[:, 2:] - a[:, :2]).prod(1)
        both = np.maximum(shared, 0).prod(2)
        hidden = both > 0.6 * np.minimum(area[:, None], area[None])
        twice = both > 0.8 * np.maximum(area[:, None], area[None])  # one player found twice
        if np.triu(hidden & ~twice, 1).sum() >= 2:
            if spans and s.t - spans[-1][1] <= PILE_S:
                spans[-1] = spans[-1][0], s.t
            else:
                spans.append((s.t, s.t))
    left, out = MOST_PILED_S, []
    for start, end in sorted(spans, key=lambda one: one[0] - one[1]):
        if end - start >= PILE_S and left > 0:
            out.append((start, min(end, start + left)))
            left -= end - start
    return sorted(out)


def _log(ctx: Context) -> bytes:
    """What Astra says happened, with the times of the frames it names."""
    cells: list[tuple[str, Image]] = []
    times: list[float] = []
    for a, b in _live(ctx):
        for t, image in frames(ctx.video, a, b, fps=LOG_FPS):
            cells.append(
                (f"{len(times)}   {int(t // 60)}:{t % 60:04.1f}", shrunk(image, LOG_WIDTH))
            )
            times.append(t)
    if not cells:
        return pickle.dumps([])
    parts = [cells[i : i + LOG_FRAMES] for i in range(0, len(cells), LOG_FRAMES)]
    sheets = [jpeg(sheet(part, LOG_COLUMNS)) for part in parts]
    answer = ask(ctx, "log", (prompts.log(len(cells)), sheets), PlayLog)
    if answer is None:
        raise NoAnswer(astra.NOTHING)
    return pickle.dumps(
        [Logged(times[e.frame], e) for e in answer.events if 0 <= e.frame < len(times)]
    )


def _track(ctx: Context) -> bytes:
    seen: list[Seen] = pickle.loads(ctx.read("detect"))
    views: list[View] = pickle.loads(ctx.read("camera"))
    groups: list[list[Anchor]] = pickle.loads(ctx.read("anchors"))
    tracks = follow_people(
        {s.t: s.people for s in seen if s.people is not None},
        {s.t: s.ankles for s in seen if s.ankles is not None},
        views,
    )
    # Sides and numbers are read again over the whole game.
    people, _, _, looks, who = identify(tracks, groups, views, None)
    ball = ball_track({s.t: s.ball for s in seen if s.ball is not None}, looks, people, RIMS, views)
    return pickle.dumps(Tracked(people, who, looks, ball))


# The words of the prompts are part of a step's input, so that a change to them reaches the chunks
# that are finished. Of `plays` a chunk uses its own stretches only: when one sheet changes, the
# rest of the game is not detected again.
STEPS: list[Step] = [
    Step("prepare", 1, (), False, _prepare, lane="copy"),
    Step("plays", 1, (), False, _plays, lane="astra", also=lambda _: prompts.PLAYS),
    Step("court", 1, ("plays",), False, _court, lane="astra", also=lambda _: prompts.court(0, 0)),
    Step("detect", 1, ("plays",), True, _detect, lane="detect", also=_live, partly=("plays",)),
    Step("camera", 1, ("plays", "court", "detect"), True, _camera, also=_live, partly=("plays",)),
    Step(
        "anchors",
        1,
        ("plays", "detect"),
        True,
        _anchors,
        lane="astra",
        also=lambda ctx: [_live(ctx), prompts.anchors(0, 0, 0)],
        partly=("plays",),
    ),
    # It does not read what was detected. Waiting for it keeps the log from using up the plan far
    # ahead of the possessions it belongs to.
    Step(
        "log",
        1,
        ("plays", "detect"),
        True,
        _log,
        lane="astra",
        also=lambda ctx: [_live(ctx), prompts.log(0)],
        partly=("plays",),
    ),
    Step("track", 1, ("detect", "camera", "anchors"), True, _track),
    Step("game", 1, ("plays", "track", "log"), False, game, also=roster),
    Step("checks", 1, ("game", "camera"), False, checks, lane="astra", also=check_words),
    Step("replay", 1, ("plays", "game", "checks"), False, replay),
]
