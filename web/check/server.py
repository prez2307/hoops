"""The real app on a made-up game, for check/run.mjs: server.py <data folder> <port> [video]

The clip starts at 0.5 s with uneven frame times. Each picture carries its own frame number as 12
black or white bars, and a green dot at #23's feet, so a drawing that is one frame off can be seen.
Given a video of the traced play, that is used instead.
"""

import json
import sys
from bisect import bisect_right
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from sqlalchemy.orm import Session

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from film.api.app import serve
from film.domain.types import Position, Possession
from film.pipeline import db
from film.pipeline.replay import browser_key, replay_key, to_replay
from film.pipeline.store import LocalStore
from film.vision.video import browser_copy, probe
from tests.play import load

data, port = Path(sys.argv[1]), int(sys.argv[2])
given = Path(sys.argv[3]) if len(sys.argv) > 3 else None
W, H = 854, 480
PLAY = 5.0
start = 0.0 if given else 0.5
store = LocalStore(data)
people, ball, tracks, _ = load("hazen_352.json")


def later(by: float) -> dict[int, list[Position]]:
    return {i: [replace(p, t=p.t + by) for p in path] for i, path in people.items()}


def feet(path: list[Position], t: float) -> tuple[float, float] | None:
    i = bisect_right([p.t for p in path], t)
    if not 0 < i < len(path) or (a := path[i - 1].img) is None or (b := path[i].img) is None:
        return None
    u = (t - path[i - 1].t) / (path[i].t - path[i - 1].t)
    return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u


def film(path: Path) -> None:
    shooter = later(start)[1]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        coder = stream.codec_context
        coder.width, coder.height, coder.pix_fmt = W, H, "yuv420p"
        coder.time_base = Fraction(1, 30000)
        t = start
        for i in range(600):
            picture = np.full((H, W, 3), 70, np.uint8)
            for bit in range(12):
                picture[:60, bit * 71 : (bit + 1) * 71] = 235 if i >> bit & 1 else 16
            if (spot := feet(shooter, t)) is not None:
                cv2.circle(picture, (round(spot[0]), round(spot[1])), 4, (0, 255, 0), -1)
            frame = av.VideoFrame.from_ndarray(picture, format="bgr24").reformat(format="yuv420p")
            frame.time_base, frame.pts = coder.time_base, round(t * 30000)
            out.mux(stream.encode(frame))
            t += 1 / 30 if i % 3 else 1 / 20
            if t >= start + 4 * PLAY:
                break
        out.mux(stream.encode(None))


def add_game(engine: object, team: int) -> None:
    with Session(engine) as session, session.begin():  # type: ignore[arg-type]
        game = db.Game(team_id=team, video="videos/x", start_s=start, duration_s=4 * PLAY)
        session.add(game)
        session.flush()
        named = json.dumps({"name": "Hazen and Lamoille.mp4"})
        store.put(f"games/{game.id}/upload.json", named.encode())
        copy = store.path(browser_key(game.id))
        source = given or data / "source.mp4"
        if given is None:
            film(source)
        browser_copy(source, copy)
        (data / "times.json").write_text(json.dumps(probe(copy).times))
        mine = {"team_id": team, "game_id": game.id}
        session.add_all(db.Track(**mine, track=t.id, side=t.side) for t in tracks)
        for step, chunk, state in [("prepare", -1, "done"), ("replay", 0, "done")]:
            run = {"step": step, "chunk": chunk, "state": state, "version": 1, "input_hash": ""}
            session.add(db.Run(**mine, **run))

        def event(row: db.Possession, t: float, type: str, **more: object) -> None:
            values = {"side": "home", "confidence": 0.9, "status": "auto", **more}
            session.add(
                db.Event(**mine, possession_id=row.id, t=row.start + t, type=type, **values)
            )

        rows = [
            db.Possession(**mine, start=start + i * PLAY, end=start + (i + 1) * PLAY, offense=side)
            for i, side in enumerate(["home", "away", "home", None][: 1 if given else 4])
        ]
        session.add_all(rows)
        session.flush()
        for i, row in enumerate(rows):
            by = start + i * PLAY
            points = [replace(b, t=b.t + by) for b in ball]
            if i == 1:  # height unknown from the shot on
                points = [replace(b, z=None if b.state == "shot" else b.z) for b in points]
            there = {} if i == 2 else later(by)  # the court was not found
            play = Possession(row.id, row.start, row.end, "home", "away", [], None)
            if i == 1:
                play = replace(play, offense="away", defense="home")
            replay = to_replay(play, there, points if there else [], tracks, [], (W, H))
            replay.offense = row.offense  # type: ignore[assignment]
            store.put(replay_key(game.id, row.id), replay.model_dump_json().encode())
        shot = {"result": "make", "value": 2, "x": 4.1, "y": 20.8}
        event(rows[0], 1.75, "shot", track=1, **shot)
        if given is None:
            event(
                rows[1],
                1.75,
                "shot",
                **shot | {"track": None, "result": None},
                confidence=0.4,
                status="needs_review",
            )
            event(
                rows[1],
                4.65,
                "rebound",
                side="away",
                track=7,
                confidence=0.5,
                status="needs_review",
            )


def start_game(game_id: int) -> None:
    # Stands in for the pipeline: an added game gets its browser copy and nothing else.
    with Session(engine) as session:
        video = session.get_one(db.Game, game_id).video
    store.path(browser_key(game_id)).parent.mkdir(parents=True, exist_ok=True)
    browser_copy(store.path(video), store.path(browser_key(game_id)))


engine = db.open_db(data / "film.db")
with Session(engine) as session, session.begin():
    team = db.Team(name="My team")
    session.add(team)
    session.flush()
    team_id = team.team_id
copy_folder = store.path(browser_key(1)).parent
copy_folder.mkdir(parents=True)
add_game(engine, team_id)
serve(data, start_game, port)
