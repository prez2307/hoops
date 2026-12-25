"""A first drawing of each chunk, from the small local models alone: circles, their movement and
the ball. It is there long before Astra has said who is who and what happened.

It is kept apart from the possessions: files of its own, no rows, and nothing else reads it but the
page that shows it. Where there is a finished possession, that one is shown and not this.
"""

import json
import pickle
from collections.abc import Iterable
from dataclasses import dataclass, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from film.domain.types import Possession, Track
from film.pipeline import db
from film.pipeline.replay import to_replay
from film.pipeline.runner import CHUNK_S, Context
from film.pipeline.store import Store
from film.pipeline.whole import RIMS, Plays, Span
from film.vision.ball import ball_track
from film.vision.camera import View
from film.vision.detect import Seen
from film.vision.shirts import shirt_sides
from film.vision.track import follow_people, smooth

MANY = 100  # more stretches than a chunk has; a drawing's id is its chunk times this, and its own
LEAST_S = 1.0  # a shorter piece is not worth a drawing


@dataclass(frozen=True)
class Quick:
    """One drawing, and the part of it that no finished possession shows."""

    id: int
    start: float
    end: float


def quick_key(game_id: int, quick_id: int) -> str:
    """One Replay, as JSON."""
    return f"games/{game_id}/quick/{quick_id}.json"


def _list_key(game_id: int, chunk: int) -> str:
    """Id, start and end of a chunk's drawings, so that a list of them needs no drawing opened."""
    return f"games/{game_id}/quick/chunk-{chunk}.json"


def quick_views(
    store: Store, game_id: int, chunks: int, plays: Iterable[db.Possession]
) -> list[Quick]:
    """The drawings to show beside these finished possessions."""
    done = [(play.start, play.end) for play in plays]
    out = []
    for chunk in range(chunks):
        key = _list_key(game_id, chunk)
        if store.exists(key):
            rows = [Quick(*row) for row in json.loads(store.get(key))]
            out += [left for row in rows if (left := _left(row, done))]
    return out


def _left(row: Quick, done: list[Span]) -> Quick | None:
    """Possessions are finished from the front of a stretch on, so what is left is its end."""
    start = max((b for a, b in done if a < row.end and b > row.start), default=row.start)
    return replace(row, start=max(start, row.start)) if row.end - start >= LEAST_S else None


def quick(ctx: Context, live: list[Span]) -> bytes:
    """`live` has the stretches of play in this chunk, overlap included."""
    assert ctx.chunk is not None
    with Session(ctx.db) as session:
        rows = select(db.Possession).where(db.Possession.game_id == ctx.game_id)
        done = [(play.start, play.end) for play in session.scalars(rows)]
    # The overlap is the next chunk's to show.
    wanted = [
        Quick(ctx.chunk * MANY + i, a, min(b, ctx.start_s + CHUNK_S))
        for i, (a, b) in enumerate(live)
    ]
    # A game that was finished before there were quick drawings needs none.
    wanted = [row for row in wanted if _left(row, done)]
    drawn = _draw(ctx, live, wanted) if wanted else []
    ctx.store.put(_list_key(ctx.game_id, ctx.chunk), json.dumps(drawn).encode())
    return b""


def _draw(ctx: Context, live: list[Span], wanted: list[Quick]) -> list[tuple[int, float, float]]:
    plays: Plays = pickle.loads(ctx.read("plays"))
    seen: list[Seen] = pickle.loads(ctx.read("detect"))
    views: list[View] = pickle.loads(ctx.read("camera"))
    boxes = {s.t: s.people for s in seen}
    people = follow_people(boxes, views)
    sides = shirt_sides(ctx.video, live, boxes, people)
    people = {i: smooth(path) for i, path in people.items()}
    # Who has the ball, and what is a pass, would be guesses here: only where it was is shown.
    ball = [
        replace(point, holder=None, state="unknown")
        for point in ball_track({s.t: s.ball for s in seen}, [], people, RIMS, views)
    ]
    tracks = [Track(i, side, None, None) for i, side in sides.items()]
    drawn = []
    for row in wanted:
        stretch = Possession(row.id, row.start, row.end, "other", "other", [], None)
        drawing = to_replay(stretch, people, ball, tracks, [], plays.size)
        if drawing.players:  # without the court or the shirts there is nothing to see
            data = drawing.model_copy(update={"offense": None}).model_dump_json().encode()
            ctx.store.put(quick_key(ctx.game_id, row.id), data)
            drawn.append((row.id, row.start, row.end))
    return drawn
