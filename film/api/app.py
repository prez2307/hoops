"""The local web app: adding games, watching replays, and saving the owner's fixes."""

import datetime
import hashlib
import json
import math
import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

import av
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from film.api.links import NO_ROOM, Fetch, Links, Problem
from film.domain import stats as counting
from film.domain.court import Zone
from film.domain.types import EventResult, Side
from film.pipeline import db
from film.pipeline.quick import Quick, quick_key, quick_views
from film.pipeline.replay import FixedType, Replay, ReplayEvent, browser_key, replay_key
from film.pipeline.runner import CHUNK_S, WHOLE
from film.pipeline.store import LocalStore, Store

HOST = "127.0.0.1"
PORT = 8000
PIECE = 8 * 1024 * 1024
NOT_A_VIDEO = "This file isn't a video we can read."
LAST_STEP = "replay"  # a game is ready when this pipeline step and all others have finished
WEB = Path(__file__).parents[2] / "web" / "dist"


class UploadState(BaseModel):
    received: int  # bytes saved so far: send the next piece from here
    game_id: int | None  # set once the whole file has arrived


class StepProgress(BaseModel):
    step: str
    done: int
    failed: int
    total: int


class GameSummary(BaseModel):
    id: int
    name: str  # the file's name when it was added
    opponent: str | None
    date: datetime.date | None
    state: Literal["waiting", "working", "ready"]
    reason: str | None  # what the work is waiting for, such as the ChatGPT plan
    failed: list[tuple[float, float]]  # the parts of the video where a step failed, in seconds
    steps: list[StepProgress]
    possessions: int
    quick: int  # drawings to watch until the possessions there are finished
    has_video: bool  # the copy that plays in the browser exists
    to_check: int


class EventToCheck(ReplayEvent):
    possession_id: int | None


class GameDetail(GameSummary):
    review: list[EventToCheck]


class PossessionSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    start: float
    end: float
    offense: Side | None
    result: str | None
    # A first drawing, without names, passes and shots. Its id is one of the game's quick drawings.
    quick: bool = False


class Play(EventToCheck):
    """A play that counts in the stats. Its numbers are the shirts, wherever they were read."""

    zone: Zone | None
    assist: str | None


class GameStats(BaseModel):
    teams: list[counting.TeamLine]
    plays: list[Play]
    findings: list[counting.Finding]
    to_check: int


class Link(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: Annotated[str, Field(min_length=1, max_length=4000)]


class EventFix(BaseModel):
    """Only the fields that were sent are saved; the defaults here just make each optional.

    A field sent with the value it already has is saved as confirmed.
    """

    model_config = ConfigDict(extra="forbid")

    t: Annotated[FiniteFloat, Field(ge=0)] = 0
    type: FixedType = "none"
    side: Side = "home"
    track: int | None = None
    result: EventResult | None = None
    value: Literal[1, 2, 3] | None = None
    x: FiniteFloat | None = None
    y: FiniteFloat | None = None
    to_track: int | None = None


class OnlyThisApp:
    """Refuses requests that another website, open in the same browser, could send."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            if scope["type"] == "lifespan":
                await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host, origin = headers.get("host", ""), headers.get("origin")
        port = scope["server"][1]
        # A foreign name that points at this computer (DNS rebinding) shows up in Host.
        ours = host in (f"{HOST}:{port}", f"localhost:{port}") and origin in (
            None,
            f"http://{host}",
        )
        # Pictures and videos embedded elsewhere are fetched without an Origin.
        if scope["path"].startswith("/api/"):
            ours = ours and headers.get("sec-fetch-site", "none") in ("same-origin", "none")
        if not ours:
            await Response("Not allowed from here.", status_code=403)(scope, receive, send)
            return

        async def protect(message: Message) -> None:
            if message["type"] == "http.response.start":
                out = MutableHeaders(scope=message)
                out["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
                out["Cross-Origin-Resource-Policy"] = "same-origin"
                out["X-Content-Type-Options"] = "nosniff"
            await send(message)

        await self.app(scope, receive, protect)


def _is_video(path: Path) -> bool:
    try:
        with av.open(str(path)) as container:
            return bool(container.streams.video)
    except (av.FFmpegError, OSError):
        return False


def _chunks(game: db.Game) -> int:
    return math.ceil((game.duration_s or 0) / CHUNK_S - 1e-9)


def _steps(session: Session, game: db.Game) -> list[StepProgress]:
    chunks = _chunks(game)
    steps: dict[str, StepProgress] = {}
    runs = select(db.Run).where(db.Run.game_id == game.id).order_by(db.Run.id)
    for run in session.scalars(runs):
        total = 1 if run.chunk == WHOLE else chunks
        step = steps.setdefault(
            run.step, StepProgress(step=run.step, done=0, failed=0, total=total)
        )
        step.done += run.state == "done"
        step.failed += run.state in ("failed", "skipped")
    return list(steps.values())


def _failed(session: Session, game: db.Game) -> list[tuple[float, float]]:
    bad = db.Run.state.in_(("failed", "skipped"))
    chunks = select(db.Run.chunk).where(db.Run.game_id == game.id, db.Run.chunk != WHOLE, bad)
    first = game.start_s or 0.0
    parts: list[tuple[float, float]] = []
    for chunk in session.scalars(chunks.distinct().order_by(db.Run.chunk)):
        start = first + chunk * CHUNK_S
        end = min(start + CHUNK_S, first + (game.duration_s or 0.0))
        if parts and abs(parts[-1][1] - start) < 1e-6:
            parts[-1] = parts[-1][0], end
        else:
            parts.append((start, end))
    return parts


def _possession_of(known: int | None, t: float, possessions: list[db.Possession]) -> int | None:
    """An event put back from a fix does not say which possession it is in, so go by time."""
    if known is not None:
        return known
    return next((p.id for p in possessions if p.start <= t < p.end), None)


def create_app(
    store: Store, engine: Engine, team_id: int, start: Callable[[int], None] = lambda game_id: None
) -> FastAPI:
    """start(game_id) is called once when a game's video has arrived. It must return at once."""
    app = FastAPI(title="Film room", docs_url=None, redoc_url=None)
    app.add_middleware(OnlyThisApp)

    @app.exception_handler(RequestValidationError)
    def refuse(request: Request, problem: RequestValidationError) -> JSONResponse:
        # The default answer repeats what was sent, and fails when that is NaN.
        return JSONResponse({"detail": problem.errors()[0]["msg"]}, status_code=422)

    # ponytail: one lock for all uploads; one per file if several people ever upload at once.
    uploading = threading.Lock()

    def one[R: db.Row](session: Session, table: type[R], row_id: int) -> R:
        row = session.scalars(
            select(table).where(table.id == row_id, table.team_id == team_id)
        ).one_or_none()
        if row is None:
            raise HTTPException(404, "Not found.")
        return row

    def possessions_of(session: Session, game_id: int) -> list[db.Possession]:
        rows = select(db.Possession).where(db.Possession.game_id == game_id)
        return list(session.scalars(rows.order_by(db.Possession.start, db.Possession.id)))

    def quick_of(game: db.Game, plays: list[db.Possession]) -> list[Quick]:
        return quick_views(store, game.id, _chunks(game), plays)

    def summary(session: Session, game: db.Game) -> GameSummary:
        steps = _steps(session, game)
        plays = possessions_of(session, game.id)
        # The last step also runs early, on the part of the game that is finished.
        finished = any(s.step == LAST_STEP for s in steps) and all(
            s.done + s.failed >= s.total for s in steps
        )
        info = f"games/{game.id}/upload.json"
        return GameSummary(
            id=game.id,
            name=json.loads(store.get(info))["name"] if store.exists(info) else f"Game {game.id}",
            opponent=game.opponent,
            date=game.date,
            state="ready" if finished else "working" if steps else "waiting",
            reason=session.scalar(
                select(db.Run.error)
                .where(db.Run.game_id == game.id, db.Run.state == "waiting")
                .limit(1)
            ),
            failed=_failed(session, game),
            steps=steps,
            possessions=len(plays),
            quick=len(quick_of(game, plays)),
            has_video=store.exists(browser_key(game.id)),
            to_check=session.scalar(
                select(func.count()).where(
                    db.Event.game_id == game.id, db.Event.status == "needs_review"
                )
            )
            or 0,
        )

    def add_piece(name: str, size: int, modified: int, offset: int, piece: bytes) -> UploadState:
        # The same file always gets the same key, so dropping it again carries on. The name is
        # only hashed and shown, never used as a path.
        facts = json.dumps([team_id, name, size, modified])
        digest = hashlib.sha256(facts.encode()).hexdigest()[:32]
        key = f"videos/{digest}"
        video, part = store.path(key), store.path(f"uploads/{digest}")
        with uploading:
            with Session(engine) as session:
                here = select(db.Game.id).where(db.Game.video == key, db.Game.team_id == team_id)
                if (known := session.scalar(here)) is not None:
                    return UploadState(received=size, game_id=known)
            if not video.exists():
                part.parent.mkdir(parents=True, exist_ok=True)
                video.parent.mkdir(parents=True, exist_ok=True)
                received = part.stat().st_size if part.exists() else 0
                if shutil.disk_usage(part.parent).free < size - received:
                    raise HTTPException(507, NO_ROOM)
                if offset == received and piece:
                    if offset + len(piece) > size:
                        raise HTTPException(400, "More arrived than the file's size.")
                    # Even a torn write leaves a correct beginning, and the size says how much.
                    try:
                        with part.open("ab") as file:
                            file.write(piece)
                            file.flush()
                            os.fsync(file.fileno())
                    except OSError as problem:
                        raise HTTPException(507, NO_ROOM) from problem
                    received += len(piece)
                if received < size:
                    return UploadState(received=received, game_id=None)
                if not _is_video(part):
                    part.unlink()
                    raise HTTPException(422, NOT_A_VIDEO)
                os.replace(part, video)
            game_id = new_game(key, name)
        start(game_id)
        return UploadState(received=size, game_id=game_id)

    def new_game(key: str, name: str) -> int:
        with Session(engine) as session, session.begin():
            game = db.Game(team_id=team_id, video=key)
            session.add(game)
            session.flush()
            store.put(f"games/{game.id}/upload.json", json.dumps({"name": name}).encode())
            return game.id

    def fetched(part: Path, digest: str, name: str) -> None:
        if not _is_video(part):
            raise Problem(NOT_A_VIDEO)
        key = f"videos/{digest[:32]}"
        with uploading:
            with Session(engine) as session:
                here = select(db.Game.id).where(db.Game.video == key, db.Game.team_id == team_id)
                if session.scalar(here) is not None:
                    return  # the same video from another link
            video = store.path(key)
            video.parent.mkdir(parents=True, exist_ok=True)
            os.replace(part, video)
            game_id = new_game(key, name)
        start(game_id)

    links = Links(store.path("uploads"), fetched)

    @app.get("/api/links")
    def fetching() -> list[Fetch]:
        return links.all()

    @app.post("/api/links")
    def add_link(link: Link) -> Fetch:
        try:
            return links.add(link.url.strip())
        except Problem as problem:
            raise HTTPException(422, str(problem)) from None

    @app.delete("/api/links/{link_id}", status_code=204)
    def put_away(link_id: int) -> None:
        links.remove(link_id)

    @app.post("/api/games")
    async def upload(
        request: Request,
        name: Annotated[str, Query(min_length=1, max_length=255)],
        size: Annotated[int, Query(gt=0)],
        modified: int,
        offset: Annotated[int, Query(ge=0)],
    ) -> UploadState:
        """One piece of up to 8 MB as the raw body. An empty body asks how much has arrived."""
        piece = bytearray()
        async for data in request.stream():
            piece += data
            if len(piece) > PIECE:
                raise HTTPException(413, "Pieces can be at most 8 MB.")
        return await run_in_threadpool(add_piece, name, size, modified, offset, bytes(piece))

    @app.get("/api/games")
    def games() -> list[GameSummary]:
        with Session(engine) as session:
            rows = select(db.Game).where(db.Game.team_id == team_id).order_by(db.Game.id.desc())
            return [summary(session, game) for game in session.scalars(rows)]

    @app.get("/api/games/{game_id}")
    def game(game_id: int) -> GameDetail:
        with Session(engine) as session:
            row = one(session, db.Game, game_id)
            plays = possessions_of(session, game_id)
            doubtful = select(db.Event).where(
                db.Event.game_id == game_id, db.Event.status == "needs_review"
            )
            return GameDetail(
                **summary(session, row).model_dump(),
                review=[
                    EventToCheck(
                        **ReplayEvent.model_validate(e).model_dump(),
                        possession_id=_possession_of(e.possession_id, e.t, plays),
                    )
                    for e in session.scalars(doubtful.order_by(db.Event.t, db.Event.id))
                ],
            )

    @app.get("/api/games/{game_id}/stats")
    def game_stats(game_id: int) -> GameStats:
        with Session(engine) as session:
            one(session, db.Game, game_id)
            rows = possessions_of(session, game_id)
            tracks = select(db.Track.track, db.Track.number).where(db.Track.game_id == game_id)
            shirts = {track: number for track, number in session.execute(tracks)}
            pairs = select(db.Event.id, db.Event.possession_id).where(db.Event.game_id == game_id)
            known = {event_id: play_id for event_id, play_id in session.execute(pairs)}
            found = counting.stats(
                db.load_events(session, game_id), shirts, [p.offense for p in rows]
            )
            return GameStats(
                teams=found.teams,
                plays=[
                    Play(
                        **ReplayEvent.model_validate(p.event).model_dump()
                        | {"number": p.number, "to_number": p.to_number},
                        possession_id=_possession_of(known[p.event.id], p.event.t, rows),
                        zone=p.zone,
                        assist=p.assist,
                    )
                    for p in found.plays
                ],
                findings=found.findings,
                to_check=found.to_check,
            )

    @app.get("/api/games/{game_id}/video", response_class=FileResponse)
    def video(game_id: int) -> FileResponse:
        with Session(engine) as session:
            one(session, db.Game, game_id)
        path = store.path(browser_key(game_id))
        if not path.is_file():
            raise HTTPException(404, "The video is still being prepared.")
        # FileResponse answers byte ranges, reading a little at a time.
        return FileResponse(path, media_type="video/mp4")

    @app.get("/api/games/{game_id}/possessions")
    def possessions(game_id: int) -> list[PossessionSummary]:
        """The finished ones, and quick drawings where there is none yet, in time order."""
        with Session(engine) as session:
            game = one(session, db.Game, game_id)
            rows = possessions_of(session, game_id)
            finished = [PossessionSummary.model_validate(p) for p in rows]
            first = [
                PossessionSummary(
                    id=q.id, start=q.start, end=q.end, offense=None, result=None, quick=True
                )
                for q in quick_of(game, rows)
            ]
            return sorted(finished + first, key=lambda p: p.start)

    @app.get("/api/games/{game_id}/quick/{quick_id}/replay")
    def quick_replay(game_id: int, quick_id: int) -> Replay:
        with Session(engine) as session:
            one(session, db.Game, game_id)
        key = quick_key(game_id, quick_id)
        if not store.exists(key):
            raise HTTPException(404, "Not found.")
        return Replay.model_validate_json(store.get(key))

    @app.get("/api/possessions/{possession_id}/replay")
    def replay(possession_id: int) -> Replay:
        with Session(engine) as session:
            row = one(session, db.Possession, possession_id)
            key = replay_key(row.game_id, row.id)
            if not store.exists(key):
                raise HTTPException(404, "The drawing for this possession isn't ready yet.")
            plays = possessions_of(session, row.game_id)
            pairs = select(db.Event.id, db.Event.possession_id).where(
                db.Event.game_id == row.game_id
            )
            known = {event_id: play_id for event_id, play_id in session.execute(pairs)}
            # From the table, not the file, so the owner's fixes show at once.
            mine = [
                ReplayEvent.model_validate(e)
                for e in db.load_events(session, row.game_id)
                if _possession_of(known[e.id], e.t, plays) == row.id
            ]
            # Replaced before it is checked: an older version may have saved its events differently.
            return Replay.model_validate(json.loads(store.get(key)) | {"events": mine})

    @app.put("/api/events/{event_id}")
    def fix(event_id: int, changes: EventFix) -> ReplayEvent:
        fields = {name: getattr(changes, name) for name in sorted(changes.model_fields_set)}
        if not fields:
            raise HTTPException(422, "Nothing to save.")
        with Session(engine) as session, session.begin():
            event = one(session, db.Event, event_id)
            tracks = select(db.Track.track, db.Track.side).where(db.Track.game_id == event.game_id)
            sides = {track: side for track, side in session.execute(tracks)}
            if not {changes.track, changes.to_track} <= {None, *sides}:
                raise HTTPException(422, "That player isn't in this game.")
            if "track" in fields:
                # A player brings their team, and does not stand where the wrong player stood.
                side = None if changes.track is None else sides[changes.track]
                if side is not None and side != event.side:
                    fields.setdefault("side", side)
                if changes.track != event.track:
                    fields = {"x": None, "y": None, "number": None} | fields
            if "to_track" in fields and changes.to_track != event.to_track:
                fields["to_number"] = None
            for name, value in fields.items():
                db.fix_event(session, event, name, value)
            return ReplayEvent.model_validate(event)

    if WEB.is_dir():
        app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


def serve(
    data: Path, start: Callable[[int], None] = lambda game_id: None, port: int = PORT
) -> None:
    """Run the app on this computer only, with everything it saves in one folder."""
    engine = db.open_db(data / "film.db")
    with Session(engine) as session, session.begin():
        team = session.scalars(select(db.Team).order_by(db.Team.team_id)).first()
        if team is None:
            team = db.Team(name="My team")
            session.add(team)
            session.flush()
        team_id = team.team_id
    uvicorn.run(create_app(LocalStore(data), engine, team_id, start), host=HOST, port=port)
