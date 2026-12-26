"""The records (spec section 7), and keeping the owner's fixes across reruns of events.

Positions and ball paths are files in the store, not rows.
"""

import datetime
import math
from pathlib import Path
from typing import Any, cast

from alembic import command
from alembic.config import Config
from sqlalchemy import (
    JSON,
    URL,
    Engine,
    ForeignKey,
    UniqueConstraint,
    create_engine,
    delete,
    select,
)
from sqlalchemy import event as sa_event
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from film.domain import types as domain

MIGRATIONS = Path(__file__).parent / "migrations"
MATCH_S = 1.5  # how far apart in time a rerun's event may be and still be the one that was fixed
# What the owner may change on an event.
FIXABLE = (
    *("t", "type", "side", "track", "number", "result", "value", "x", "y"),
    *("to_track", "to_number"),
)


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"
    team_id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]


class Row(Base):
    __abstract__ = True
    id: Mapped[int] = mapped_column(primary_key=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), index=True)


class Court(Row):
    __tablename__ = "courts"
    name: Mapped[str]
    length_ft: Mapped[float] = mapped_column(default=84.0)
    width_ft: Mapped[float] = mapped_column(default=50.0)


class Game(Row):
    __tablename__ = "games"
    video: Mapped[str]  # store key
    court_id: Mapped[int | None] = mapped_column(ForeignKey("courts.id"))
    date: Mapped[datetime.date | None]
    opponent: Mapped[str | None]
    light_colour: Mapped[str | None]
    dark_colour: Mapped[str | None]
    start_s: Mapped[float | None]  # first frame's time; read from the video when missing
    duration_s: Mapped[float | None]


class GameRow(Row):
    __abstract__ = True
    game_id: Mapped[int] = mapped_column(ForeignKey("games.id", ondelete="CASCADE"), index=True)


class Player(GameRow):
    __tablename__ = "players"
    side: Mapped[str | None]
    number: Mapped[str | None]  # text: "0" and "00" are different players
    name: Mapped[str | None]


class CourtMark(GameRow):
    """A floor point found in one frame, in image pixels."""

    __tablename__ = "court_marks"
    court_id: Mapped[int | None] = mapped_column(ForeignKey("courts.id"))
    t: Mapped[float]
    name: Mapped[str]
    x: Mapped[float]
    y: Mapped[float]


class Camera(GameRow):
    __tablename__ = "cameras"
    x: Mapped[float]
    y: Mapped[float]
    z: Mapped[float]
    k1: Mapped[float]


class Track(GameRow):
    __tablename__ = "tracks"
    track: Mapped[int]
    side: Mapped[str | None]
    number: Mapped[str | None]
    player_id: Mapped[int | None] = mapped_column(ForeignKey("players.id", ondelete="SET NULL"))
    confidence: Mapped[float | None]


class Possession(GameRow):
    __tablename__ = "possessions"
    start: Mapped[float]
    end: Mapped[float]
    offense: Mapped[str | None]
    result: Mapped[str | None]
    lineups: Mapped[Any] = mapped_column(JSON, nullable=True)
    play_type: Mapped[str | None]
    defense_type: Mapped[str | None]


class Event(GameRow):
    __tablename__ = "events"
    # Ids are never reused, so a fix can safely remember which row it was applied to.
    __table_args__ = ({"sqlite_autoincrement": True},)
    possession_id: Mapped[int | None] = mapped_column(
        ForeignKey("possessions.id", ondelete="SET NULL")
    )
    t: Mapped[float]
    type: Mapped[str]
    side: Mapped[str | None]
    track: Mapped[int | None]
    result: Mapped[str | None]
    value: Mapped[int | None]
    x: Mapped[float | None]
    y: Mapped[float | None]
    to_track: Mapped[int | None]
    # The shirts Astra read, for when no track carries that number. Empty: the track's own.
    number: Mapped[str | None]
    to_number: Mapped[str | None]
    confidence: Mapped[float | None]
    status: Mapped[str] = mapped_column(default="auto")
    # A fixed event the last rerun did not find again, put back from the fix.
    restored: Mapped[bool] = mapped_column(default=False)


class Fix(GameRow):
    __tablename__ = "fixes"
    event_id: Mapped[int] = mapped_column(index=True)  # not a foreign key: reruns replace events
    # The event as the step first logged it, which is what a rerun will log again.
    type: Mapped[str]
    side: Mapped[str | None]
    t: Mapped[float]
    field: Mapped[str]
    old_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    new_value: Mapped[Any] = mapped_column(JSON, nullable=True)
    snapshot: Mapped[Any] = mapped_column(JSON)  # the whole event after this fix


class Run(GameRow):
    """The latest attempt at one step on one chunk. chunk -1 is a whole-game step."""

    __tablename__ = "runs"
    __table_args__ = (UniqueConstraint("game_id", "step", "chunk"),)
    step: Mapped[str]
    chunk: Mapped[int]
    version: Mapped[int]
    input_hash: Mapped[str]
    state: Mapped[str]  # running, waiting, done, failed or skipped
    seconds: Mapped[float | None]
    error: Mapped[str | None]  # the traceback, why it waits or was skipped, or what is missing


def fix_event(session: Session, event: Event, field: str, value: Any) -> None:
    """Apply the owner's change and remember it, so it outlives the event row."""
    if field not in FIXABLE:
        raise ValueError(f"Cannot fix {field!r}")
    first = session.scalars(select(Fix).where(Fix.event_id == event.id).order_by(Fix.id)).first()
    key = first or event
    kind, side, t = key.type, key.side, key.t
    old = getattr(event, field)
    setattr(event, field, value)
    event.status = "fixed"
    session.add(
        Fix(
            team_id=event.team_id,
            game_id=event.game_id,
            event_id=event.id,
            type=kind,
            side=side,
            t=t,
            field=field,
            old_value=old,
            new_value=value,
            snapshot={name: getattr(event, name) for name in (*FIXABLE, "confidence")},
        )
    )


def load_events(session: Session, game_id: int) -> list[domain.Event]:
    """A game's events in time order, for possessions, replays and stats.

    Leaves out type "none", the owner's answer that nothing happened there. The row itself has to
    stay, or the event would come back the next time the events step runs.
    """
    rows = select(Event).where(Event.game_id == game_id, Event.type != "none")
    return [
        domain.Event(
            id=e.id,
            t=e.t,
            type=cast(domain.EventType, e.type),
            side=cast(domain.Side, e.side or "other"),
            track=e.track,
            result=cast(domain.EventResult | None, e.result),
            value=e.value,
            x=e.x,
            y=e.y,
            to_track=e.to_track,
            confidence=e.confidence or 0.0,
            status=cast(domain.EventStatus, e.status),
            number=e.number,
            to_number=e.to_number,
        )
        for e in session.scalars(rows.order_by(Event.t, Event.id))
    ]


def save_events(
    session: Session,
    game_id: int,
    team_id: int,
    rows: list[dict[str, Any]],
    lo: float = -math.inf,
    hi: float = math.inf,
) -> None:
    """Replace the game's events with lo <= t < hi, then put the owner's fixes back on top."""
    mine = Event.game_id == game_id
    window = (Event.t >= lo) & (Event.t < hi)
    replaced = [
        (kind, side, t)
        for kind, side, t in session.execute(
            select(Event.type, Event.side, Event.t).where(mine, window, Event.status != "fixed")
        )
    ]
    session.execute(delete(Event).where(mine, window | Event.restored))
    new = [Event(**row, team_id=team_id, game_id=game_id) for row in rows if lo <= row["t"] < hi]
    session.add_all(new)
    session.flush()
    _apply_fixes(session, game_id, team_id, new, replaced)


def _apply_fixes(
    session: Session,
    game_id: int,
    team_id: int,
    new: list[Event],
    replaced: list[tuple[str, str | None, float]],
) -> None:
    """Say which known event each new row is, and put the fixes on the ones that were fixed."""
    status = {
        row_id: state
        for row_id, state in session.execute(
            select(Event.id, Event.status).where(Event.game_id == game_id)
        )
    }
    by_event: dict[int, list[Fix]] = {}
    for fix in session.scalars(select(Fix).where(Fix.game_id == game_id).order_by(Fix.id)):
        by_event.setdefault(fix.event_id, []).append(fix)
    # Fixes whose row was just deleted. The others are still in place.
    lost = {i: fixes for i, fixes in by_event.items() if status.get(i) != "fixed"}
    # Everything already known, as the step logged it: the unfixed rows just replaced (rank 0),
    # fixes that need a row (1) and fixed rows still in place (2). Ids and times change, so pair
    # them with the new rows one to one, closest first. On a tie the lower rank wins, which keeps
    # the row. A new row paired with a fixed row in place is a second copy and is dropped.
    # What time cannot tell apart: if a rerun does not log a fixed event again but does log a
    # different one of the same type and side within MATCH_S, with no old row of its own, the
    # different one is taken for the fixed event.
    known = [(key, 0, 0) for key in replaced] + [
        ((fixes[0].type, fixes[0].side, fixes[0].t), 1 if event_id in lost else 2, event_id)
        for event_id, fixes in by_event.items()
    ]
    pairs = sorted(
        (abs(event.t - t), rank, k, n, event_id)
        for k, ((kind, side, t), rank, event_id) in enumerate(known)
        for n, event in enumerate(new)
        if (event.type, event.side) == (kind, side) and abs(event.t - t) <= MATCH_S
    )
    used: set[int] = set()
    taken: set[int] = set()
    for _, rank, k, n, event_id in pairs:
        if k in used or n in taken:
            continue
        used.add(k)
        taken.add(n)
        event = new[n]
        if rank == 1:
            for fix in lost.pop(event_id):
                setattr(event, fix.field, fix.new_value)
                fix.event_id = event.id
            event.status = "fixed"
        elif rank == 2:
            session.delete(event)
    # Not found again: the fix still wins, so keep the event as the owner left it.
    for fixes in lost.values():
        event = Event(
            **fixes[-1].snapshot,
            team_id=team_id,
            game_id=game_id,
            status="fixed",
            restored=True,
        )
        session.add(event)
        session.flush()
        for fix in fixes:
            fix.event_id = event.id


def _engine(path: Path, **connect_args: Any) -> Engine:
    url = URL.create("sqlite", database=str(path))
    # Several steps and the app write at once, and each waits its turn.
    return create_engine(url, connect_args={"timeout": 30, **connect_args})


def _set_pragmas(connection: Any, _record: object) -> None:
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")


def open_db(path: Path) -> Engine:
    """Open a database file, bring it up to date, with WAL and foreign keys on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS).replace("%", "%%"))
    # autocommit=False makes table changes part of the transaction: a PC stopped in the middle
    # of a migration leaves the old database, not half of the new one.
    migrating = _engine(path, autocommit=False)
    with migrating.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    migrating.dispose()
    engine = _engine(path)
    sa_event.listen(engine, "connect", _set_pragmas)
    return engine
