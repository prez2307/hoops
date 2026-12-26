"""The web app's API: uploads that resume, exact video ranges, fixes, and who may ask."""

import errno
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from film.api import app as api
from film.domain.possessions import possessions
from film.domain.types import Possession
from film.pipeline import db
from film.pipeline.quick import quick_key
from film.pipeline.replay import browser_key, replay_key, to_replay
from film.pipeline.store import LocalStore
from tests.play import load

ORIGIN = "http://127.0.0.1:8000"
SIZE = (854, 480)


@dataclass
class World:
    client: TestClient
    db: Engine
    store: LocalStore
    root: Path
    team: int
    started: list[int]

    def add(self, *rows: Any) -> list[int]:
        with Session(self.db) as session, session.begin():
            session.add_all(rows)
            session.flush()
            return [row.id for row in rows]

    def game(self, team: int | None = None, **values: Any) -> int:
        return self.add(db.Game(team_id=team or self.team, video="videos/x", **values))[0]

    def send(self, data: bytes, offset: int, piece: bytes, name: str = "game.mp4") -> Any:
        params = {"name": name, "size": len(data), "modified": 5, "offset": offset}
        return self.client.post("/api/games", params=params, content=piece)


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    engine = db.open_db(tmp_path / "data" / "film.db")
    with Session(engine) as session, session.begin():
        teams = [db.Team(name="us"), db.Team(name="them")]
        session.add_all(teams)
        session.flush()
        team = teams[0].team_id
    store, started = LocalStore(tmp_path / "data"), []  # type: ignore[var-annotated]
    app = api.create_app(store, engine, team, started.append)
    with TestClient(app, base_url=ORIGIN) as client:
        yield World(client, engine, store, tmp_path, team, started)
    engine.dispose()


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    path = tmp_path_factory.mktemp("clip") / "c.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        encoder = stream.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = 64, 48, "yuv420p"
        for grey in range(10):
            picture = np.full((48, 64, 3), grey * 20, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        out.mux(stream.encode(None))
    return path.read_bytes()


# --- adding a game


def test_an_interrupted_upload_continues_from_the_last_piece(world: World, clip: bytes) -> None:
    assert world.send(clip, 0, clip[:700]).json() == {"received": 700, "game_id": None}
    # The browser was closed. It asks what has arrived, and carries on from there.
    assert world.send(clip, 0, b"").json() == {"received": 700, "game_id": None}
    # A piece from the wrong place is not written: the answer says where to go on.
    assert world.send(clip, 0, clip[:700]).json()["received"] == 700
    assert world.send(clip, 900, clip[900:]).json()["received"] == 700
    assert world.client.get("/api/games").json() == []
    done = world.send(clip, 700, clip[700:]).json()
    assert done["received"] == len(clip)
    with Session(world.db) as session:
        game = session.get_one(db.Game, done["game_id"])
        assert world.store.get(game.video) == clip
        assert game.team_id == world.team
    assert world.started == [done["game_id"]]
    # The last answer was lost, or the same file was dropped again: still one game, started once.
    assert world.send(clip, 0, b"").json() == done
    assert len(world.client.get("/api/games").json()) == 1
    assert len(world.started) == 1


@pytest.mark.parametrize(
    "name", ["../../x", "/etc/x", "..\\..\\x", "C:\\x", "a\x00b", "\u00e9 :?*"]
)
def test_a_file_name_never_leaves_the_data_folder(world: World, clip: bytes, name: str) -> None:
    before = {p for p in world.root.rglob("*")}
    game = world.send(clip, 0, clip, name).json()["game_id"]
    new = [p.relative_to(world.root) for p in set(world.root.rglob("*")) - before if p.is_file()]
    assert new and all(p.parts[0] == "data" for p in new)
    assert not any("x" == p.name for p in new)
    assert world.client.get(f"/api/games/{game}").json()["name"] == name


def test_a_file_that_is_not_a_video_is_refused_and_removed(world: World) -> None:
    answer = world.send(b"not a video", 0, b"not a video")
    assert answer.status_code == 422
    assert not list((world.root / "data" / "uploads").iterdir())
    assert world.client.get("/api/games").json() == []


def test_too_much_data_is_refused(world: World) -> None:
    assert world.send(b"abc", 0, b"abcd").status_code == 400
    assert world.send(b"abc", 0, bytes(api.PIECE + 1)).status_code == 413
    assert world.send(b"abc", 0, b"").json()["received"] == 0


def test_a_full_disk_is_said_and_the_upload_can_go_on(
    world: World, clip: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(handle: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as broken:
        broken.setattr("os.fsync", full)
        answer = world.send(clip, 0, clip[:700])
    assert answer.status_code == 507
    assert "enough free space" in answer.json()["detail"]
    received = world.send(clip, 0, b"").json()["received"]
    assert world.send(clip, received, clip[received:]).json()["game_id"] is not None


def test_progress_is_shown_per_step(world: World) -> None:
    game = world.game(duration_s=70.0)  # three chunks

    def run(step: str, chunk: int, state: str) -> db.Run:
        return db.Run(
            team_id=world.team,
            game_id=game,
            step=step,
            chunk=chunk,
            version=1,
            input_hash="",
            state=state,
        )

    def seen() -> dict[str, Any]:
        found: dict[str, Any] = world.client.get(f"/api/games/{game}").json()
        return found

    assert (seen()["state"], seen()["steps"]) == ("waiting", [])
    world.add(run("prepare", -1, "done"), run("detect", 0, "done"), run("detect", 1, "failed"))
    world.add(run("detect", 2, "running"))
    assert seen()["state"] == "working"
    assert seen()["steps"] == [
        {"step": "prepare", "done": 1, "failed": 0, "total": 1},
        {"step": "detect", "done": 1, "failed": 1, "total": 3},
    ]
    assert seen()["reason"] is None
    assert seen()["failed"] == [[30.0, 60.0]]
    world.add(run("track", 0, "done"), run("track", 1, "skipped"), run("track", 2, "failed"))
    assert seen()["failed"] == [[30.0, 70.0]]
    waiting = run("replay", -1, "waiting")
    waiting.error = "the ChatGPT plan is used up"
    world.add(waiting)
    assert (seen()["state"], seen()["reason"]) == ("working", "the ChatGPT plan is used up")

    def change(step: str) -> None:
        with Session(world.db) as session, session.begin():
            rows = select(db.Run).where(db.Run.step == step, db.Run.state != "failed")
            for row in session.scalars(rows):
                row.state, row.error = "done", None

    change("replay")  # the first plays are drawn while the rest of the game is still worked on
    assert seen()["state"] == "working"
    change("detect")
    assert seen()["state"] == "ready"


# --- the video


def test_a_byte_range_returns_exactly_those_bytes(world: World) -> None:
    data = bytes(range(256)) * 1000
    game = world.game()
    url = f"/api/games/{game}/video"
    assert world.client.get(url).status_code == 404  # not prepared yet
    world.store.put(browser_key(game), data)
    for header, start, end in [
        ("bytes=1000-1999", 1000, 2000),
        ("bytes=255000-", 255000, 256000),
        ("bytes=-10", 255990, 256000),
        ("bytes=255990-999999", 255990, 256000),
        ("bytes=0-0", 0, 1),
    ]:
        answer = world.client.get(url, headers={"Range": header})
        assert answer.status_code == 206
        assert answer.content == data[start:end]
        assert answer.headers["content-range"] == f"bytes {start}-{end - 1}/{len(data)}"
        assert answer.headers["content-type"] == "video/mp4"
    assert world.client.get(url, headers={"Range": "bytes=256000-"}).status_code == 416
    whole = world.client.get(url)
    assert (whole.status_code, whole.headers["accept-ranges"]) == (200, "bytes")
    assert whole.content == data


def test_a_range_past_3_gb_is_right(world: World) -> None:
    game = world.game()
    path = world.store.path(browser_key(game))
    path.parent.mkdir(parents=True)
    with path.open("wb") as file:  # a hole, so it takes no room on the disk
        file.seek(3_200_000_000)
        file.write(b"the end")
    url = f"/api/games/{game}/video"
    answer = world.client.get(url, headers={"Range": "bytes=3200000000-"})
    assert (answer.status_code, answer.content) == (206, b"the end")
    assert answer.headers["content-range"] == "bytes 3200000000-3200000006/3200000007"


# --- replays and fixes


def play(world: World, team: int | None = None) -> tuple[int, int, int]:
    """The traced play as a saved game: game, possession and shot ids."""
    team = team or world.team
    game = world.game(team, duration_s=5.0)
    people, ball, tracks, _ = load("hazen_352.json")
    world.add(*(db.Track(team_id=team, game_id=game, track=t.id, side=t.side) for t in tracks))
    row = db.Possession(team_id=team, game_id=game, start=0, end=5, offense="home", result="make")
    [possession] = world.add(row)
    [shot] = world.add(
        db.Event(
            team_id=team,
            game_id=game,
            possession_id=possession,
            t=1.75,
            type="shot",
            side="home",
            track=2,
            result="make",
            value=2,
            x=4.1,
            y=20.8,
            confidence=0.4,
            status="needs_review",
        )
    )
    domain = Possession(possession, 0, 5, "home", "away", [], "make")
    replay = to_replay(domain, people, ball, tracks, [], SIZE)
    world.store.put(replay_key(game, possession), replay.model_dump_json().encode())
    return game, possession, shot


def test_replay_has_everyone_the_ball_and_the_events(world: World) -> None:
    game, possession, shot = play(world)
    listed = world.client.get(f"/api/games/{game}/possessions").json()
    assert listed == [
        {"id": possession, "start": 0, "end": 5, "offense": "home", "result": "make"}
        | {"quick": False}
    ]
    replay = world.client.get(f"/api/possessions/{possession}/replay").json()
    assert (replay["start"], replay["end"], replay["offense"]) == (0, 5, "home")
    assert replay["size"] == list(SIZE)
    assert len(replay["players"]) == 10
    first = replay["players"][0]
    assert (first["track"], first["number"], first["side"]) == (1, "23", "home")
    assert first["path"][0] == [0.23, 12.9, 21.3, 0, True, 480, 317.5]
    # Out of the picture: no image position is made up.
    gone = replay["players"][3]["path"][-1]
    assert gone[4:] == [False, None, None]
    assert replay["ball"][18] == [1.75, 4.14, 20.75, 7.4, "shot", None, False]
    assert [e["id"] for e in replay["events"]] == [shot]


def test_a_replay_saved_by_an_older_version_still_opens(world: World) -> None:
    game, possession, shot = play(world)
    key = replay_key(game, possession)
    saved = json.loads(world.store.get(key)) | {"events": [{"id": 1, "t": 1.0}]}
    world.store.put(key, json.dumps(saved).encode())
    answer = world.client.get(f"/api/possessions/{possession}/replay").json()
    assert [e["id"] for e in answer["events"]] == [shot]


def test_the_stats_leave_out_what_is_unsure_until_it_is_fixed(world: World) -> None:
    game, possession, shot = play(world)
    path = f"/api/games/{game}/stats"
    before = world.client.get(path).json()
    assert (before["to_check"], before["plays"], before["teams"][0]["points"]) == (1, [], 0)
    world.client.put(f"/api/events/{shot}", json={"result": "make"})
    after = world.client.get(path).json()
    assert (after["to_check"], after["teams"][0]["points"]) == (0, 2)
    assert [(p["possession_id"], p["zone"]) for p in after["plays"]] == [(possession, "paint")]


def test_replay_is_cut_to_the_possession(world: World) -> None:
    people, ball, tracks, _ = load("hazen_352.json")
    ball = [replace(b, z=None) for b in ball]
    tracks[1] = replace(tracks[1], side="ref")
    people[3] = [p for p in people[3] if p.t < 1]
    part = to_replay(Possession(1, 2, 3, "away", "home", [], None), people, ball, tracks, [], SIZE)
    # One point on each side of 2 to 3 s, so the edges are drawn between real points.
    assert [p[0] for p in part.players[0].path] == [1.73, 2.23, 2.73, 3.23]
    assert (part.ball[0][0], part.ball[-1][0]) == (2, 3)
    assert all(b[3] is None for b in part.ball)
    # The referee, and a player who was not there in that time, are left out.
    assert {p.track for p in part.players} == {1, *range(4, 11)}


def test_a_ball_that_may_be_far_off_is_sent_as_a_guess(world: World) -> None:
    people, ball, tracks, _ = load("hazen_352.json")
    ball = [replace(b, seen=True, err_ft=err) for b, err in zip(ball, [3, 3.1, 12, math.nan])]
    play = Possession(1, 0, 5, "home", "away", [], None)
    assert [b[6] for b in to_replay(play, people, ball, tracks, [], SIZE).ball] == [
        True,
        False,
        False,
        False,
    ]


@pytest.mark.parametrize("err", [math.inf, math.nan])
def test_an_endless_error_still_loads(world: World, err: float) -> None:
    _, possession, _ = play(world)
    people, ball, tracks, _ = load("hazen_352.json")
    people[1] = [replace(p, err_ft=err) for p in people[1]]
    ball = [replace(b, err_ft=err) for b in ball]
    drawn = to_replay(Possession(1, 0, 5, "home", "away", [], None), people, ball, tracks, [], SIZE)
    world.store.put(replay_key(1, possession), drawn.model_dump_json().encode())
    answer = world.client.get(f"/api/possessions/{possession}/replay")
    assert answer.status_code == 200
    assert answer.json()["players"][0]["path"][0][3] > 100


def test_a_replay_that_is_not_drawn_yet_says_so(world: World) -> None:
    game = world.game()
    [possession] = world.add(db.Possession(team_id=world.team, game_id=game, start=0, end=5))
    answer = world.client.get(f"/api/possessions/{possession}/replay")
    assert (answer.status_code, "ready yet" in answer.json()["detail"]) == (404, True)


def test_a_quick_drawing_is_listed_only_where_nothing_is_finished(world: World) -> None:
    game = world.game(duration_s=70.0)
    world.store.put(f"games/{game}/quick/chunk-0.json", b"[[0, 0.0, 30.0]]")
    world.store.put(f"games/{game}/quick/chunk-1.json", b"[[100, 30.0, 60.0]]")

    def listed() -> list[tuple[Any, ...]]:
        rows = world.client.get(f"/api/games/{game}/possessions").json()
        quick = sum(row["quick"] for row in rows)
        assert world.client.get(f"/api/games/{game}").json()["quick"] == quick
        return [(row["quick"], row["start"], row["end"]) for row in rows]

    def finish(start: float, end: float) -> None:
        world.add(db.Possession(team_id=world.team, game_id=game, start=start, end=end))

    assert listed() == [(True, 0, 30), (True, 30, 60)]
    finish(0, 12)
    finish(12, 25)
    done = [(False, 0, 12), (False, 12, 25)]
    assert listed() == [*done, (True, 25, 30), (True, 30, 60)]
    finish(25, 44.6)
    done.append((False, 25, 44.6))
    assert listed() == [*done, (True, 44.6, 60)]
    finish(44.6, 59.8)  # what is left is too short to watch
    assert listed() == [*done, (False, 44.6, 59.8)]


def test_a_fix_saves_the_old_and_the_new_value(world: World) -> None:
    game, possession, shot = play(world)
    detail = world.client.get(f"/api/games/{game}").json()
    assert detail["to_check"] == 1
    assert [(e["id"], e["possession_id"]) for e in detail["review"]] == [(shot, possession)]

    answer = world.client.put(f"/api/events/{shot}", json={"track": 1, "result": "make"})
    assert answer.status_code == 200
    assert (answer.json()["track"], answer.json()["status"]) == (1, "fixed")
    with Session(world.db) as session:
        fixes = {f.field: (f.old_value, f.new_value) for f in session.scalars(select(db.Fix))}
    assert fixes == {
        "track": (2, 1),
        "result": ("make", "make"),
        "x": (4.1, None),  # where the wrong player stood
        "y": (20.8, None),
        "number": (None, None),
    }
    replay = world.client.get(f"/api/possessions/{possession}/replay").json()
    assert replay["events"][0]["track"] == 1
    assert world.client.get(f"/api/games/{game}").json()["review"] == []


def test_not_a_shot_takes_it_out_of_the_replay(world: World) -> None:
    _, possession, shot = play(world)
    assert world.client.put(f"/api/events/{shot}", json={"type": "none"}).status_code == 200
    assert world.client.get(f"/api/possessions/{possession}/replay").json()["events"] == []


def test_an_event_that_did_not_happen_decides_no_possession(world: World) -> None:
    game, _, _ = play(world)
    mine: dict[str, Any] = {"team_id": world.team, "game_id": game, "status": "fixed"}
    world.add(
        db.Event(**mine, t=1.0, type="none", side="away"),
        db.Event(**mine, t=0.5, type="pass", side="home", track=1),
        db.Event(**mine, t=1.5, type="pass", side=None),
        db.Event(team_id=world.team, game_id=world.game(), t=0.7, type="steal", side="away"),
    )
    with Session(world.db) as session:
        events = db.load_events(session, game)
    # In time order, this game's only, and an unknown side or confidence is not made up.
    assert [(e.t, e.type, e.side) for e in events] == [
        (0.5, "pass", "home"),
        (1.5, "pass", "other"),
        (1.75, "shot", "home"),
    ]
    assert events[1].confidence == 0
    people, ball, _, _ = load("hazen_352.json")
    assert possessions(events, people, ball)[0].offense == "home"
    assert len(possessions(events, people, ball)) == 1


def test_another_player_brings_their_team_and_not_the_old_place(world: World) -> None:
    _, _, shot = play(world)

    def fix(**changes: Any) -> tuple[Any, ...]:
        saved = world.client.put(f"/api/events/{shot}", json=changes).json()
        return saved["track"], saved["side"], saved["x"], saved["y"]

    assert fix(track=2) == (2, "home", 4.1, 20.8)  # the same player, confirmed
    assert fix(track=7) == (7, "away", None, None)
    with Session(world.db) as session:
        fixes = [(f.field, f.new_value) for f in session.scalars(select(db.Fix))]
    # Saved as fixes too, so they outlive the next run of the events step.
    assert {("side", "away"), ("x", None), ("y", None)} <= set(fixes)
    assert fix(track=1, x=5, y=6) == (1, "home", 5, 6)
    assert fix(track=None) == (None, "home", None, None)
    assert fix(track=7, side="home") == (7, "home", None, None)  # what the owner sends wins


def test_another_player_does_not_keep_the_shirt_astra_read(world: World) -> None:
    _, _, shot = play(world)
    with Session(world.db) as session, session.begin():
        event = session.get_one(db.Event, shot)
        event.number, event.to_number = "30", "31"

    def fix(**changes: Any) -> tuple[Any, ...]:
        saved = world.client.put(f"/api/events/{shot}", json=changes).json()
        return saved["number"], saved["to_number"]

    assert fix(track=2, result="miss") == ("30", "31")  # the same player
    assert fix(track=7) == (None, "31")
    assert fix(to_track=1) == (None, None)


@pytest.mark.parametrize(
    "body",
    [
        "{}",
        '{"type": "dunk"}',
        '{"t": null}',
        '{"t": NaN}',
        '{"x": Infinity}',
        '{"track": 99}',
        '{"value": 7}',
        '{"status": "auto"}',
        '{"team_id": 2}',
    ],
)
def test_a_bad_fix_changes_nothing(world: World, body: str) -> None:
    _, _, shot = play(world)
    json = {"Content-Type": "application/json"}
    assert world.client.put(f"/api/events/{shot}", content=body, headers=json).status_code == 422
    with Session(world.db) as session:
        assert session.get_one(db.Event, shot).status == "needs_review"
        assert not session.scalars(select(db.Fix)).all()


# --- who may ask


def test_another_teams_game_is_not_found(world: World) -> None:
    game, possession, shot = play(world, team=world.team + 1)
    world.store.put(browser_key(game), b"theirs")
    drawing = world.store.get(replay_key(game, possession))
    world.store.put(quick_key(game, 0), drawing)
    for path in [
        f"games/{game}",
        f"games/{game}/video",
        f"games/{game}/possessions",
        f"games/{game}/quick/0/replay",
        f"possessions/{possession}/replay",
    ]:
        assert world.client.get(f"/api/{path}").status_code == 404, path
    assert world.client.put(f"/api/events/{shot}", json={"track": 1}).status_code == 404
    assert world.client.get("/api/games").json() == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "evil.example"},
        {"Host": "evil.example:8000"},
        {"Host": "127.0.0.1:9999"},
        {"Host": "127.0.0.1:8000.evil.example"},
        {"Origin": "http://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1:3000"},
        {"Sec-Fetch-Site": "cross-site"},  # a video tag on another website sends no Origin
        {"Sec-Fetch-Site": "same-site"},
    ],
)
def test_other_websites_are_refused(world: World, clip: bytes, headers: dict[str, str]) -> None:
    assert world.client.get("/api/games", headers=headers).status_code == 403
    params = {"name": "a", "size": len(clip), "modified": 0, "offset": 0}
    sent = world.client.post("/api/games", params=params, content=clip, headers=headers)
    assert sent.status_code == 403
    assert world.started == []


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:8000"])
def test_the_app_itself_is_allowed(world: World, host: str) -> None:
    headers = {"Host": host, "Origin": f"http://{host}", "Sec-Fetch-Site": "same-origin"}
    assert world.client.get("/api/games", headers=headers).status_code == 200


def test_it_listens_on_this_computer_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **how: calls.append(how))
    api.serve(tmp_path)
    api.serve(tmp_path)  # a restart finds the same team
    assert [c["host"] for c in calls] == ["127.0.0.1", "127.0.0.1"]
    with Session(db.open_db(tmp_path / "film.db")) as session:
        assert len(session.scalars(select(db.Team)).all()) == 1
