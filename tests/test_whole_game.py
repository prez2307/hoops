"""A made-up game goes from a video to replays, through everything but the models."""

import math
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from film import __main__ as command
from film.api.app import create_app
from film.pipeline import astra, db, runner, steps
from film.pipeline.replay import Replay, browser_key, replay_key
from film.pipeline.runner import Context, run_game
from film.pipeline.store import LocalStore
from film.vision.camera import View
from tests import made_up_game as made
from tests.made_up_game import FakeAstra, FakeDetector


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return made.film(tmp_path_factory.mktemp("film"))


@dataclass
class World:
    root: Path
    store: LocalStore
    db: Engine
    game: int
    team: int
    astra: FakeAstra
    detector: FakeDetector

    def run(self, on_progress: Callable[..., None] = lambda *a: None, **options: Any) -> None:
        run_game(self.game, steps.STEPS, Context(self.store, self.db), on_progress, **options)

    def replays(self) -> list[Replay]:
        with Session(self.db) as session:
            rows = select(db.Possession).where(db.Possession.game_id == self.game)
            ids = [row.id for row in session.scalars(rows.order_by(db.Possession.start))]
        return [
            Replay.model_validate_json(self.store.get(replay_key(self.game, i))) for i in ids
        ]

    def runs(self) -> dict[tuple[str, int], db.Run]:
        with Session(self.db) as session:
            return {(run.step, run.chunk): run for run in session.scalars(select(db.Run))}

    def page(self) -> dict[str, Any]:
        app = create_app(self.store, self.db, self.team)
        client = TestClient(app, base_url="http://127.0.0.1:8000")
        found: dict[str, Any] = client.get(f"/api/games/{self.game}").json()
        return found


def true_views(lost: tuple[float, float] = (math.inf, math.inf)) -> Callable[..., list[View]]:
    def follow(video: Path, marked: Any, people: Any, a: float, b: float) -> list[View]:
        return [
            replace(made.CAMERA, t=t, ok=not lost[0] <= t < lost[1])
            for t in made.TIMES
            if a <= t < b
        ]

    return follow


@pytest.fixture
def new_world(
    video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[], World]]:
    """Makes a world with the video in it. The camera is given, as finding it takes long: the
    camera has a test of its own below."""
    monkeypatch.setattr(steps, "follow", true_views())
    monkeypatch.setattr(steps, "find_marks", lambda *a: {})
    monkeypatch.setattr(steps, "browser_copy", shutil.copyfile)

    def make() -> World:
        store = LocalStore(tmp_path / "data")
        engine = db.open_db(tmp_path / "data" / "film.db")
        store.path("videos/a").parent.mkdir()
        shutil.copyfile(video, store.path("videos/a"))
        with Session(engine) as session, session.begin():
            team = db.Team(name="us")
            session.add(team)
            session.flush()
            game = db.Game(team_id=team.team_id, video="videos/a")
            session.add(game)
            session.flush()
            world = World(
                tmp_path, store, engine, game.id, team.team_id, FakeAstra(), FakeDetector()
            )
        monkeypatch.setattr(astra.codex, "ask", world.astra.ask)
        monkeypatch.setattr(steps, "detector", lambda: world.detector)
        return world

    yield make
    for thread in threading.enumerate():  # what a stopped run left in hand
        if thread.name.startswith("film-"):
            thread.join()


@pytest.fixture
def world(new_world: Callable[[], World]) -> World:
    return new_world()


def asked_twice(fake: FakeAstra) -> list[tuple[str, str]]:
    return [question for question, times in Counter(fake.asked).items() if times > 1]


def test_from_video_to_replays(world: World) -> None:
    world.run()
    assert {run.state for run in world.runs().values()} == {"done"}
    assert world.store.exists(browser_key(world.game))
    assert world.page()["state"] == "ready"

    plays = world.replays()
    assert [play.offense for play in plays] == ["home", "away", "home", "away", "home"]
    # Dark has the ball from 25 to 44.6 s, over the chunk edge at 30 s: one possession.
    ends = [play.end for play in plays]
    assert ends == pytest.approx([25, 44.6, 57, 64, 69.9], abs=1.0)
    assert [play.start for play in plays[1:]] == ends[:-1]

    who = [{p.track: (p.side, p.number) for p in play.players} for play in plays]
    everybody = {("home" if n < "20" else "away", n) for n in made.SPOTS}
    assert all(set(names.values()) == everybody for names in who)
    assert all(names == who[0] for names in who)  # one track for each player, all game

    across = next(p for p in plays[1].players if p.number == "21")
    times = [row[0] for row in across.path]
    assert max(np.diff(times)) < 0.15
    for t, x, y, err, seen, *_ in across.path:
        assert math.dist((x, y), made.feet("21", t)) < 1.5
        assert seen and 0 < err < 4

    shots = [e for play in plays for e in play.events if e.type == "shot"]
    assert [(e.result, e.value, e.status) for e in shots] == [
        ("make", 3, "rewatched"),
        ("miss", 3, "rewatched"),
    ]
    numbers = {track: number for track, (_, number) in who[0].items()}
    assert [numbers[e.track or 0] for e in shots] == ["12", "13"]

    # A second run finds everything done.
    asked, looked = len(world.astra.asked), len(world.detector.at)
    world.run()
    assert (len(world.astra.asked), len(world.detector.at)) == (asked, looked)
    assert not asked_twice(world.astra)

    used = astra.usage(world.store, world.game)
    assert sum(line.asked for line in used.values()) == asked
    assert used["plays"].asked == 1 and used["log"].asked == 3 and used["anchors"].asked >= 17


def test_a_plan_limit_waits_and_carries_on(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "SOON", timedelta(seconds=0.2))
    world.astra.refuse = {9: made.limit(datetime.now(UTC)), 14: made.limit(datetime.now(UTC))}
    pages: list[dict[str, Any]] = []

    def watch(step: str, chunk: int | None, state: str) -> None:
        if state == "waiting":
            pages.append(world.page())

    world.run(watch)
    assert "ChatGPT plan is used up" in pages[0]["reason"]
    assert pages[0]["state"] == "working"
    assert not world.astra.refuse
    assert {run.state for run in world.runs().values()} == {"done"}
    assert world.page()["reason"] is None
    assert not asked_twice(world.astra)
    assert len(world.replays()) == 5


def test_a_stop_loses_only_the_chunk_in_hand(world: World) -> None:
    world.detector.stop_at = 45.0
    with pytest.raises(KeyboardInterrupt):
        world.run()
    for thread in threading.enumerate():
        if thread.name.startswith("film-"):
            thread.join()
    first = list(world.detector.at)
    world.detector.stop_at = math.inf
    world.run()
    again = world.detector.at[len(first) :]
    assert max(first) == pytest.approx(44.9) and min(again) == 30.0
    assert not asked_twice(world.astra)
    assert len(world.replays()) == 5


def test_half_time_costs_nothing(world: World) -> None:
    world.astra.dead = [(24.0, 61.0)]
    world.run()
    assert not [t for t in world.detector.at if 30 <= t < 60]
    assert not [t for _, t in world.astra.seen if 30 <= t < 60]
    assert {run.state for run in world.runs().values()} == {"done"}
    assert all(play.end <= 30 or play.start >= 59 for play in world.replays())


def test_plays_appear_early_and_nothing_is_asked_again(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "FIRST_PLAYS", 1)
    monkeypatch.setattr(runner, "MORE_PLAYS", 1)
    early: list[list[Replay]] = []

    def watch(step: str, chunk: int | None, state: str) -> None:
        if step == "replay":
            early.append(world.replays())

    world.run(watch)
    assert len(early) == 3
    # Dark's possession is still going on at 30 s, so only the one before it is shown.
    assert [play.offense for play in early[0]] == ["home"]
    assert len(early[-1]) == 5
    assert early[0][0].model_dump(exclude={"players"}) == early[-1][0].model_dump(
        exclude={"players"}
    )
    assert not asked_twice(world.astra)


def test_a_lost_camera_leaves_the_video(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "follow", true_views(lost=(30.0, 60.0)))
    world.astra.dead = [(24.0, 31.0), (59.0, 70.0)]
    world.astra.no_court = True
    world.run()
    assert {run.state for run in world.runs().values()} == {"done"}
    before, lost = world.replays()
    assert before.players and before.offense == "home"
    assert (lost.start, lost.end) == pytest.approx((30, 60), abs=0.2)
    assert lost.players == [] and lost.ball == [] and lost.offense is None
    # What only the play log said is there to be checked, not claimed.
    assert lost.events and {e.status for e in lost.events} == {"needs_review"}


def test_a_new_roster_reruns_the_names(world: World) -> None:
    world.run()
    before = {step: run.input_hash for (step, chunk), run in world.runs().items() if chunk < 0}
    asked = len(world.astra.asked)
    with Session(world.db) as session, session.begin():
        listed = db.Player(
            team_id=world.team, game_id=world.game, side="home", number="12", name="Sam"
        )
        session.add(listed)
        session.flush()
        player = listed.id
    world.run()
    after = {step: run.input_hash for (step, chunk), run in world.runs().items() if chunk < 0}
    assert {step for step in after if after[step] != before[step]} == {"game", "checks", "replay"}
    assert len(world.astra.asked) == asked
    numbers = {p.number for p in world.replays()[0].players if p.side == "home"}
    assert numbers == {"12", None}  # with a roster, only listed numbers count
    with Session(world.db) as session:
        row = session.scalars(select(db.Track).where(db.Track.number == "12")).one()
        assert row.player_id == player


def test_the_real_camera(
    new_world: Callable[[], World], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The court step, `follow` and the tracks behind them, on a few seconds of the video."""
    from film.vision import follow

    world = new_world()
    monkeypatch.setattr(steps, "follow", follow.follow)
    monkeypatch.setattr(steps, "find_marks", follow.find_marks)
    monkeypatch.setattr(steps, "COURT_PLACES", 4)
    world.astra.dead = [(9.0, 70.0)]
    monkeypatch.setattr(steps, "PAD_S", 0.0)
    world.run(span=(0.0, 5.0))
    (play,) = world.replays()
    assert len(play.players) == 10
    for player in play.players:
        for t, x, y, err, *_ in player.path:
            assert math.dist((x, y), made.feet(player.number or "", t)) < 1.5 and err < 4


def test_commands(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = world.root / "data"
    command.main(["run", str(world.game), "--from", "0", "--to", "20"], data)
    assert max(world.detector.at) < 32
    assert "chunk 1" in capsys.readouterr().out

    def serve(folder: Path, start: Callable[[int], None]) -> None:
        deadline = time.monotonic() + 60
        while world.page()["state"] != "ready" and time.monotonic() < deadline:
            time.sleep(0.05)

    monkeypatch.setattr(command, "serve", serve)
    command.main(["serve"], data)
    assert len(world.replays()) == 5  # the unfinished game was finished

    command.main(["usage", str(world.game)], data)
    lines = capsys.readouterr().out.splitlines()
    assert any(line.split()[:2] == ["log", "3"] for line in lines)
    with pytest.raises(SystemExit):
        command.main(["run", "99"], data)
