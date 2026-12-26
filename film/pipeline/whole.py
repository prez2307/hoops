"""The steps that put the chunks together: who is who over the game, what happened, and at the end
the replays. They run on the chunks that are finished, so each must give the same for the same part
of the game however much of it there is.
"""

import pickle
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
from typing import Any, cast

import numpy as np
from scipy.optimize import linear_sum_assignment
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from film.domain.court import rim
from film.domain.possessions import possessions
from film.domain.types import Anchor, BallPoint, Event, Position, Possession, Side, Track
from film.models.codex import LoggedEvent, Scoreboard
from film.pipeline import db
from film.pipeline.replay import replay_key, to_replay
from film.pipeline.runner import CHUNK_S, OVERLAP_S, Context
from film.vision.lineup import name_pieces
from film.vision.looks import SIDES, sides
from film.vision.track import smooth

Span = tuple[float, float]

RIMS = {"left": rim("left"), "right": rim("right")}
MANY = (
    10_000  # more tracks than a chunk ever has; a track's id is its chunk times this, and its own
)
EDGE_S = 0.7  # how far apart two chunks put one event at the edge between them
PLACE_S = 0.5  # a player's place is taken from a position at most this far away in time
SAME_FT, APART_FT = 1.5, 1.0  # on both sides of a chunk edge, and how much further anybody else is

# --- What the steps leave for each other


@dataclass
class Plays:
    """When the game is being played, and what the scoreboard said."""

    live: list[Span]
    size: tuple[int, int]
    scores: list[tuple[float, Scoreboard]]


@dataclass
class Tracked:
    """Everybody and the ball in one chunk."""

    people: dict[int, list[Position]]
    who: dict[int, str]  # the id each track has in `looks`
    looks: list[Anchor]
    ball: list[BallPoint]


@dataclass
class Logged:
    """What Astra wrote down in one chunk, with the time of the frame it named."""

    t: float
    event: LoggedEvent


@dataclass
class Stretch:
    """Play without a break, as far as its possessions are known to have ended."""

    start: float
    end: float
    events: list[Event]


@dataclass
class Whole:
    tracks: list[Track]
    people: dict[int, list[Position]]
    ball: list[BallPoint]
    stretches: list[Stretch]
    same: dict[int, int]  # every piece of a track to the track it became part of


# --- One set of tracks over the chunks


def _carried(before: Tracked, now: Tracked, start: float) -> dict[int, int]:
    """Which track of the chunk before each track goes on from, by where both were in the overlap.
    Only clear cases: `name_pieces` can still put the others together by number."""

    def inside(tracked: Tracked) -> dict[int, Any]:
        paths = {
            i: [(p.t, p.x, p.y) for p in path if start <= p.t < start + OVERLAP_S]
            for i, path in tracked.people.items()
        }
        return {i: np.array(path) for i, path in paths.items() if len(path) > 2}

    old, new = inside(before), inside(now)
    if not old or not new:
        return {}
    far = np.full((len(new), len(old)), 1e6)
    for i, b in enumerate(new.values()):
        for j, a in enumerate(old.values()):
            both = b[(b[:, 0] >= a[0, 0]) & (b[:, 0] <= a[-1, 0])]
            if len(both) > 2:
                x, y = (np.interp(both[:, 0], a[:, 0], a[:, k]) for k in (1, 2))
                far[i, j] = np.hypot(both[:, 1] - x, both[:, 2] - y).mean()
    out = {}
    rows, columns = linear_sum_assignment(far)
    for i, j in zip(rows.tolist(), columns.tolist(), strict=True):
        others = min(
            np.delete(far[i], j).min(initial=1e6), np.delete(far[:, j], i).min(initial=1e6)
        )
        if far[i, j] <= SAME_FT and others - far[i, j] >= APART_FT:
            out[list(new)[i]] = list(old)[j]
    return out


def _named(look: Anchor, ids: Mapping[str, str], chunk: int) -> Anchor:
    """A look with the ids of the whole game, for reading sides and numbers from."""
    return replace(
        look, players=[replace(p, id=ids.get(p.id, f"{chunk}:{p.id}")) for p in look.players]
    )


def _together(
    chunks: dict[int, Tracked], start_s: float, players: list[list[Any]]
) -> tuple[list[Track], dict[int, list[Position]], list[BallPoint], dict[int, int]]:
    ids: dict[tuple[int, int], int] = {}  # chunk and its track to the track of the game
    people: dict[int, list[Position]] = defaultdict(list)
    looks: list[Anchor] = []
    for chunk, now in sorted(chunks.items()):
        start = start_s + chunk * CHUNK_S
        end = start + CHUNK_S  # what comes after is the next chunk's
        before = chunks.get(chunk - 1)
        old = _carried(before, now, start) if before else {}
        for track, path in now.people.items():
            known = ids[chunk - 1, old[track]] if track in old else chunk * MANY + track
            ids[chunk, track] = known
            people[known] += [p for p in path if start <= p.t < end]
        names = {name: str(ids[chunk, track]) for track, name in now.who.items()}
        looks += [_named(look, names, chunk) for look in now.looks if start <= look.t < end]

    listed: dict[str, set[str]] = defaultdict(set)
    for _, side, number in players:
        listed[side].add(number)

    people = {i: path for i, path in people.items() if path}
    by_name = sides(looks)
    side = {i: by_name.get(str(i), "other") for i in people}
    number = name_pieces(people, side, looks, listed or None)
    joined, first = {}, dict[tuple[str, str], int]()
    whole: dict[int, dict[float, Position]] = defaultdict(dict)
    for i, path in sorted(people.items(), key=lambda item: item[1][0].t):
        joined[i] = first.setdefault((side[i], number[i]), i) if i in number else i
        mine = whole[joined[i]]
        for p in path:
            # Two pieces of a player may overlap a little. Where he was seen counts for more.
            there = mine.get(p.t)
            if there is None or (p.seen, -p.err_ft) > (there.seen, -there.err_ft):
                mine[p.t] = p
    people = {
        i: [replace(p, track=i) for p in smooth([path[t] for t in sorted(path)])]
        for i, path in whole.items()
    }
    ids_of = {(row[1], row[2]): row[0] for row in players}
    tracks = [
        Track(i, cast(Side, side[i]), number.get(i), ids_of.get((side[i], number.get(i))))
        for i in people
    ]
    same = {chunk * MANY + track: joined.get(i, i) for (chunk, track), i in ids.items()}
    ball = []
    for chunk, now in sorted(chunks.items()):
        start = start_s + chunk * CHUNK_S
        for b in now.ball:
            if start <= b.t < start + CHUNK_S:
                holder = None if b.holder is None else same.get(chunk * MANY + b.holder)
                ball.append(replace(b, holder=holder))
    return tracks, people, ball, same


def _time(row: Position | BallPoint) -> float:
    return row.t


def between[T: (Position, BallPoint)](rows: list[T], a: float, b: float) -> list[T]:
    return rows[bisect_left(rows, a, key=_time) : bisect_right(rows, b, key=_time)]


def _cut(people: Mapping[int, list[Position]], a: float, b: float) -> dict[int, list[Position]]:
    return {i: rows for i, path in people.items() if (rows := between(path, a, b))}


# --- What happened


def _one_log(chunks: dict[int, list[Logged]], start_s: float) -> list[Logged]:
    """The logs one after the other. Two chunks see the time around the edge between them, and an
    event there is often a little apart in each, or on both sides of it."""
    out: list[Logged] = []
    for chunk in sorted({*chunks, *(chunk + 1 for chunk in chunks)}):
        edge = start_s + chunk * CHUNK_S
        now = [one for one in chunks.get(chunk, []) if one.t >= edge]
        # What the chunk before says from just before the edge on. It saw what led up to it.
        before = [one for one in chunks.get(chunk - 1, []) if one.t >= edge - EDGE_S]
        # One to one, and never two of the same chunk: a putback is two shots.
        pairs = sorted(
            (abs(a.t - b.t), i, j)
            for i, a in enumerate(before)
            for j, b in enumerate(now)
            if (a.event.type, a.event.team) == (b.event.type, b.event.team)
        )
        gone: set[int] = set()
        used: set[int] = set()
        for apart, i, j in pairs:
            if apart < EDGE_S and i not in used and j not in gone:
                used.add(i)
                gone.add(j)
        out += [
            one
            for i, one in enumerate(before)
            if one.t >= edge and (i in used or one.t < edge + EDGE_S)
        ]
        out += [one for j, one in enumerate(now) if j not in gone and one.t < edge + CHUNK_S]
    return sorted(out, key=lambda one: one.t)


def _from_log(logged: Logged, tracks: list[Track], people: Mapping[int, list[Position]]) -> Event:
    """What happened and who did it is Astra's word. The tracks only say whose circle that is."""
    said = logged.event
    side = cast(Side, SIDES[said.team] if said.team else "other")
    worn = {track.number for track in tracks if track.side == side}

    def shirt(number: str | None) -> str | None:
        """A number Astra was not sure of, and that nobody on the team wears, was misread."""
        return number if said.sure or number in worn else None

    def wearing(number: str | None) -> int | None:
        """The track with this shirt that is there at the time; None unless there is just one."""
        found = [
            track.id
            for track in tracks
            if number
            and (track.side, track.number) == (side, number)
            and between(people[track.id], logged.t - 1, logged.t + 1)
        ]
        return found[0] if len(found) == 1 else None

    shot = said.type == "shot"
    number = shirt(said.player)
    to_number = shirt(said.to_player) if said.type == "pass" else None
    return Event(
        id=0,
        t=logged.t,
        type=said.type,
        side=side,
        track=wearing(number),
        result=said.result if shot else None,
        value=said.value if shot else None,
        x=None,
        y=None,
        to_track=wearing(to_number),
        confidence=0.8 if said.sure else 0.4,
        status="auto",
        number=number,
        to_number=to_number,
    )


def _placed(event: Event, people: Mapping[int, list[Position]]) -> Event:
    """Where the player was at that moment."""
    path = [] if event.track is None else people[event.track]
    path = between(path, event.t - PLACE_S, event.t + PLACE_S)
    near = min(path, key=lambda p: abs(p.t - event.t), default=None)
    return replace(event, x=near.x, y=near.y) if near else event


def _possessions(
    stretch: Stretch, people: Mapping[int, list[Position]], ball: list[BallPoint]
) -> list[Possession]:
    """At least one for each stretch: where nothing is known there is still the video."""
    here = _cut(people, stretch.start, stretch.end)
    path = between(ball, stretch.start, stretch.end)
    found = possessions(stretch.events, here, path)
    if not found:
        every = [e.id for e in stretch.events]
        return [Possession(1, stretch.start, stretch.end, "other", "other", every, None)]
    # They begin and end where the ball was seen, or at 0 without a single position. The video on
    # either side is still play.
    found[0] = replace(found[0], start=stretch.start)
    found[-1] = replace(found[-1], end=stretch.end)
    return found


def _stretches(
    live: list[Span], chunks: Collection[int], failed: Collection[int], start_s: float
) -> list[tuple[Span, bool]]:
    """Play in the chunks there are, and whether that is all of it. When the chunk after failed it
    is, as nothing more will come."""
    runs: list[Span] = []
    for chunk in sorted(chunks):
        start = start_s + chunk * CHUNK_S
        if runs and abs(runs[-1][1] - start) < 1e-6:
            runs[-1] = runs[-1][0], start + CHUNK_S
        else:
            runs.append((start, start + CHUNK_S))
    return [
        (
            (max(a, low), min(b, high)),
            b <= high or round((high - start_s) / CHUNK_S) in failed,
        )
        for a, b in live
        for low, high in runs
        if max(a, low) < min(b, high)
    ]


def game(ctx: Context) -> bytes:
    plays: Plays = pickle.loads(ctx.read("plays"))
    chunks: dict[int, Tracked] = {
        chunk: pickle.loads(data) for chunk, data in ctx.read_chunks("track").items()
    }
    logs = {chunk: pickle.loads(data) for chunk, data in ctx.read_chunks("log").items()}
    logged = _one_log(logs, ctx.start_s)
    tracks, people, ball, same = _together(chunks, ctx.start_s, roster(ctx))

    failed = ctx.settled - set(chunks)
    stretches = []
    count = 0
    for (a, b), ended in _stretches(plays.live, chunks, failed, ctx.start_s):
        said = [_from_log(one, tracks, people) for one in logged if a <= one.t < b]
        events = [replace(e, id=count + i) for i, e in enumerate(said, 1)]
        count += len(events)
        stretch = Stretch(a, b, events)
        if not ended:
            # The last possession goes on in a chunk that is not finished.
            last = _possessions(stretch, people, ball)[-1]
            mine = set(last.event_ids)
            stretch = Stretch(a, last.start, [e for e in events if e.id not in mine])
        if stretch.end > stretch.start:
            stretches.append(stretch)
    return pickle.dumps(Whole(tracks, people, ball, stretches, same))


def roster(ctx: Context) -> list[list[Any]]:
    """Id, side and number of the players the owner listed."""
    with Session(ctx.db) as session:
        rows = session.scalars(
            select(db.Player).where(db.Player.game_id == ctx.game_id).order_by(db.Player.id)
        )
        return [[p.id, p.side, p.number] for p in rows if p.side and p.number]


# --- The replays


def replay(ctx: Context) -> bytes:
    whole: Whole = pickle.loads(ctx.read("game"))
    stretches: list[Stretch] = pickle.loads(ctx.read("checks"))
    plays: Plays = pickle.loads(ctx.read("plays"))
    ctx.save_events(
        [
            {k: v for k, v in asdict(_placed(event, whole.people)).items() if k != "id"}
            for stretch in stretches
            for event in stretch.events
        ]
    )
    drawn = []
    with Session(ctx.db) as session, session.begin():
        _save_tracks(session, ctx, whole)
        events = db.load_events(session, ctx.game_id)  # the owner's fixes are in these
        found = [
            play
            for stretch in stretches
            for play in _possessions(
                replace(stretch, events=[e for e in events if stretch.start <= e.t <= stretch.end]),
                whole.people,
                whole.ball,
            )
        ]
        # Rows are changed in place, so that a play being watched keeps its address.
        rows = session.scalars(
            select(db.Possession)
            .where(db.Possession.game_id == ctx.game_id)
            .order_by(db.Possession.start, db.Possession.id)
        )
        for row, play in zip_longest(rows.all(), found):
            if play is None:
                session.delete(row)
                continue
            if row is None:
                row = db.Possession(team_id=ctx.team_id, game_id=ctx.game_id)
                session.add(row)
            row.start, row.end, row.result = play.start, play.end, play.result
            row.offense = None if play.offense == "other" else play.offense
            session.flush()
            session.execute(
                update(db.Event).where(db.Event.id.in_(play.event_ids)).values(possession_id=row.id)
            )
            drawn.append((row.id, row.offense, play))
    for row_id, offense, play in drawn:
        drawing = to_replay(play, whole.people, whole.ball, whole.tracks, events, plays.size)
        data = drawing.model_copy(update={"offense": offense}).model_dump_json().encode()
        key = replay_key(ctx.game_id, row_id)
        if not ctx.store.exists(key) or ctx.store.get(key) != data:
            ctx.store.put(key, data)
    return b""


def _save_tracks(session: Session, ctx: Context, whole: Whole) -> None:
    session.execute(delete(db.Track).where(db.Track.game_id == ctx.game_id))
    session.add_all(
        db.Track(
            team_id=ctx.team_id,
            game_id=ctx.game_id,
            track=track.id,
            side=track.side,
            number=track.number,
            player_id=track.player_id,
        )
        for track in whole.tracks
    )
    # A fix names the track the owner saw, which may since have become part of another.
    for event in session.scalars(select(db.Event).where(db.Event.game_id == ctx.game_id)):
        event.track = whole.same.get(event.track or 0, event.track)
        event.to_track = whole.same.get(event.to_track or 0, event.to_track)
