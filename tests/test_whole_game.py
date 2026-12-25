"""A made-up game goes from a video to replays, through everything but the models."""

import math
import pickle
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
from film.models import codex, prompts
from film.pipeline import astra, checks, db, runner, steps, waiting, whole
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

    def ids(self) -> list[int]:
        with Session(self.db) as session:
            rows = select(db.Possession.id).where(db.Possession.game_id == self.game)
            return list(session.scalars(rows.order_by(db.Possession.start)))

    def replays(self) -> list[Replay]:
        keys = [replay_key(self.game, i) for i in self.ids()]
        return [Replay.model_validate_json(self.store.get(key)) for key in keys]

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


def asked_twice(fake: FakeAstra) -> list[Any]:
    return [one for one, times in Counter([*fake.asked, *fake.looked]).items() if times > 1]


def test_from_video_to_replays(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert world.astra.rims == 2
    # Up to three events go in one request.
    assert world.astra.count("Checks") == math.ceil(len(world.astra.looked) / 3)

    # A second run finds everything done.
    asked, looked = len(world.astra.asked), len(world.detector.at)
    world.run()
    assert (len(world.astra.asked), len(world.detector.at)) == (asked, looked)
    assert not asked_twice(world.astra)

    used = astra.usage(world.store, world.game)
    assert sum(line.asked for line in used.values()) == asked
    assert used["plays"].asked == 1 and used["log"].asked == 3 and used["anchors"].asked == 16

    # A new roster changes the names, from what is known already.
    before = {step: run.input_hash for (step, chunk), run in world.runs().items() if chunk < 0}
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
        named = session.scalars(select(db.Track).where(db.Track.player_id.is_not(None))).all()
        assert [(row.player_id, row.side) for row in named] == [(player, "home")]

    # A changed prompt reaches the finished chunks, and only what it is about is asked.
    words = prompts.log
    monkeypatch.setattr(prompts, "log", lambda count: words(count) + "Take care.\n")
    before = world.astra.count("PlayLog")
    others, looked = len(world.astra.asked) - before, len(world.detector.at)
    world.run()
    assert world.astra.count("PlayLog") == before + 3
    assert len(world.detector.at) == looked
    assert len(world.astra.asked) - before - 3 == others


def test_what_astra_did_not_answer_is_asked_at_the_next_start(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    world.astra.dead = [(24.0, 70.0)]
    world.astra.empty = {9}  # the looks from 9 s on
    world.astra.silent = {"Checks"}
    with pytest.raises(runner.Unanswered, match="checks"):
        world.run()
    assert {run.state for run in world.runs().values()} == {"done"}
    assert world.runs()["anchors", 0].error and world.runs()["checks", -1].error
    assert world.astra.count("Anchors") == 6 + 2  # one of them was tried three times
    (play,) = world.replays()  # it can be watched
    assert "needs_review" in {e.status for e in play.events}

    world.astra.empty, world.astra.silent = set(), set()
    before, looked = Counter(world.astra.asked), len(world.detector.at)
    world.run()
    new = Counter(world.astra.asked) - before
    assert Counter(name for name, _ in new.elements())["Anchors"] == 1
    assert not [run.error for run in world.runs().values() if run.error]
    assert len(world.detector.at) == looked
    (play,) = world.replays()
    assert "needs_review" not in {e.status for e in play.events}


def test_an_outage_ends(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.1))
    world.astra.dead = [(24.0, 70.0)]
    world.astra.down_for = 3
    reasons: list[str] = []

    def watch(step: str, chunk: int | None, state: str) -> None:
        if state == "waiting":
            reasons.append(world.page()["reason"])

    world.run(watch)
    assert len(reasons) == 3 and "no answer" in reasons[0]
    assert {run.state for run in world.runs().values()} == {"done"}
    assert len(world.replays()) == 1


def test_a_last_question_without_an_answer_holds_no_play_back(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    world.astra.dead = [(0.0, 24.0)]
    world.astra.log_until = 59.0
    monkeypatch.setitem(runner.LANES, "astra", 1)  # so that it is the last one asked
    with pytest.raises(SystemExit, match="log chunk 2"):
        command.main(["run", str(world.game)], world.root / "data")
    early = world.replays()
    assert early and early[-1].end == 60.0
    assert world.page()["reason"] == "Astra gives no answer"
    # Once before the second looks were answered, then again and after each of three waits.
    assert world.astra.count("PlayLog") == 2 + 1 + 1 + 3

    world.astra.log_until = math.inf
    command.main(["run", str(world.game)], world.root / "data")
    assert world.replays()[-1].end > 69
    assert world.page()["state"] == "ready"


def statuses(world: World) -> dict[float, str]:
    return {event.t: event.status for play in world.replays() for event in play.events}


def test_a_question_without_an_answer_does_not_stop_the_second_looks(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    monkeypatch.setitem(runner.LANES, "astra", 1)  # so that it is the last one asked
    world.astra.log_until = 59.0
    with pytest.raises(runner.Unanswered, match="log chunk 2$"):
        world.run()
    assert set(statuses(world).values()) == {"rewatched"}
    names = [name for name, _ in world.astra.asked]
    # After the first wait they come before the question that had no answer.
    assert names[names.index("Checks") :].count("PlayLog") >= 3
    assert len(world.astra.looked) == len(set(world.astra.looked))


def test_a_second_look_that_was_answered_stays(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    monkeypatch.setattr(runner, "FIRST_PLAYS", 1)
    # A later shot is then asked about before the first chunk's pass.
    monkeypatch.setattr(checks, "AT_ONCE", 1)
    monkeypatch.setitem(runner.LANES, "astra", 1)
    world.astra.log_until = 59.0
    shown: list[dict[float, str]] = []

    def watch(step: str, chunk: int | None, state: str) -> None:
        if (step, state) == ("replay", "done"):
            shown.append(statuses(world))

    with pytest.raises(runner.Unanswered):
        world.run(watch)
    first, waited = shown[:2]
    assert "rewatched" in first.values()
    assert "needs_review" in waited.values()  # that run asked nothing
    seen = {t for t, status in first.items() if status == "rewatched"}
    assert {waited[t] for t in seen} == {"rewatched"}


def test_second_looks_without_an_answer_are_asked_again_by_serve(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.02))
    monkeypatch.setattr(waiting, "LONGEST_OUTAGE_WAIT", timedelta(seconds=0.1))
    world.astra.dead = [(24.0, 70.0)]
    world.astra.silent = {"Checks"}
    first, last = threading.Event(), threading.Event()
    early: list[set[str]] = []

    def tell(step: str, chunk: int | None, state: str) -> None:
        if (step, state) != ("replay", "done"):
            return
        if not first.is_set():
            early.append(set(statuses(world).values()))
            first.set()
        if "needs_review" not in statuses(world).values():
            last.set()

    monkeypatch.setattr(command, "_tell", tell)
    command._worker(Context(world.store, world.db))(world.game)
    assert first.wait(30) and "needs_review" in early[0]
    until = time.monotonic() + 30
    while world.astra.count("Checks") < 6 and time.monotonic() < until:  # it stepped aside
        time.sleep(0.05)
    asked = world.astra.count("Checks")
    world.astra.silent = set()
    assert last.wait(30)
    assert asked >= 6
    assert not world.runs()["checks", -1].error


def test_a_plan_limit_in_the_second_looks_shows_the_plays_first(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "SOON", timedelta(seconds=0.05))
    world.astra.dead = [(24.0, 70.0)]
    world.astra.checks_limit = made.limit(datetime.now(UTC))
    shown: list[set[str]] = []

    def watch(step: str, chunk: int | None, state: str) -> None:
        if (step, state) == ("replay", "done"):
            shown.append({e.status for play in world.replays() for e in play.events})

    world.run(watch)
    assert len(shown) == 2
    assert "needs_review" in shown[0] and "needs_review" not in shown[1]
    assert not asked_twice(world.astra)
    assert not [run.error for run in world.runs().values() if run.error]


def test_a_plan_limit_waits_and_carries_on(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(waiting, "SOON", timedelta(seconds=0.2))
    world.astra.dead = [(24.0, 70.0)]
    world.astra.refuse = {3: made.limit(datetime.now(UTC)), 6: made.limit(datetime.now(UTC))}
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
    assert len(world.replays()) == 1


def test_a_stop_loses_only_the_chunk_in_hand(world: World) -> None:
    world.astra.dead = [(36.0, 70.0)]
    world.detector.stop_at = 33.0
    with pytest.raises(KeyboardInterrupt):
        world.run()
    for thread in threading.enumerate():
        if thread.name.startswith("film-"):
            thread.join()
    first = list(world.detector.at)
    world.detector.stop_at = math.inf
    world.run()
    again = world.detector.at[len(first) :]
    assert max(first) == pytest.approx(32.9) and min(again) == 30.0
    assert not asked_twice(world.astra)
    assert len(world.replays()) == 2


def test_half_time_costs_nothing(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "STILL_S", 1.0)  # for a break this short
    monkeypatch.setattr(steps, "PAD_S", 1.0)
    world.astra.dead = [(24.0, 62.0)]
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
    monkeypatch.setitem(runner.LANES, "astra", 1)  # so that chunk 0 is finished alone
    world.astra.dead = [(36.0, 70.0)]
    early: list[list[Replay]] = []
    ids: list[int] = []  # of the first possession, each time

    def watch(step: str, chunk: int | None, state: str) -> None:
        if step == "replay":
            early.append(world.replays())
            ids.append(world.ids()[0])

    world.run(watch)
    assert len(early) >= 2
    # Dark's possession is still going on at 30 s, so only the one before it is shown.
    assert [play.offense for play in early[0]] == ["home"]
    assert [play.offense for play in early[-1]] == ["home", "away"]
    first, last = early[0][0], early[-1][0]
    assert (first.start, first.end, first.ball) == (last.start, last.end, last.ball)
    assert len(set(ids)) == 1  # it keeps its address
    assert not asked_twice(world.astra)


def test_a_lost_camera_leaves_the_video(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "follow", true_views(lost=(29.0, 60.0)))
    world.astra.dead = [(24.0, 31.0), (59.0, 70.0)]
    world.astra.no_court = True
    world.run()
    assert {run.state for run in world.runs().values()} == {"done"}
    before, lost = world.replays()
    assert before.players and before.offense == "home"
    assert (lost.start, lost.end) == pytest.approx((30, 60), abs=0.5)
    assert lost.players == [] and lost.offense is None
    assert not any(seen for t, *_, seen in lost.ball if t >= lost.start)
    # What only the play log said is there to be checked, not claimed.
    assert lost.events and {e.status for e in lost.events} == {"needs_review"}


def test_the_real_camera(new_world: Callable[[], World], monkeypatch: pytest.MonkeyPatch) -> None:
    """The court step, `follow` and the tracks behind them, on the first 4 s of the video."""
    from film.vision import follow

    world = new_world()
    monkeypatch.setattr(steps, "follow", follow.follow)
    monkeypatch.setattr(steps, "find_marks", follow.find_marks)
    monkeypatch.setattr(steps, "COURT_PLACES", 4)
    world.astra.dead = [(4.0, 70.0)]
    monkeypatch.setattr(steps, "PAD_S", 0.0)
    world.run(span=(0.0, 5.0))
    (play,) = world.replays()
    assert len(play.players) == 10
    for player in play.players:
        for t, x, y, err, *_ in player.path:
            assert min(math.dist((x, y), made.feet(n, t)) for n in made.SPOTS) < 1.5 and err < 4


def test_commands(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = world.root / "data"
    world.astra.dead = [(24.0, 70.0)]
    command.main(["run", str(world.game), "--from", "0", "--to", "20"], data)
    assert max(world.detector.at) < 32
    assert "track chunk 0 done" in capsys.readouterr().out

    finished = threading.Event()

    def tell(step: str, chunk: int | None, state: str) -> None:
        if (step, state) == ("replay", "done"):
            finished.set()

    def serve(folder: Path, start: Callable[[int], None]) -> None:
        assert finished.wait(60)

    monkeypatch.setattr(command, "_tell", tell)
    monkeypatch.setattr(command, "serve", serve)
    command.main(["serve"], data)
    assert world.page()["state"] == "ready"  # the unfinished game was finished

    command.main(["usage", str(world.game)], data)
    lines = capsys.readouterr().out.splitlines()
    assert any(line.split()[:2] == ["log", "1"] for line in lines)
    with pytest.raises(SystemExit):
        command.main(["run", "99"], data)


def test_play_before_a_failed_chunk_is_all_there_will_be() -> None:
    live = [(5.0, 100.0)]
    # Chunk 2 is still to come, or has failed.
    assert whole._stretches(live, {0, 1}, set(), 0.0) == [((5.0, 60.0), False)]
    assert whole._stretches(live, {0, 1, 3}, {2}, 0.0) == [
        ((5.0, 60.0), True),
        ((90.0, 100.0), True),
    ]


def test_court_frames_without_an_answer(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    replies: list[Any] = []

    def find_marks(video: Path, times: list[float], read: Callable[..., Any]) -> dict[float, Any]:
        for shade in range(5):
            read(np.full((36, 64, 3), shade * 40, np.uint8))
        return {}

    monkeypatch.setattr(steps, "find_marks", find_marks)
    monkeypatch.setattr(astra.codex, "ask", lambda *_: replies.pop(0))
    world.store.put("plays", pickle.dumps(whole.Plays([(0.0, 70.0)], (64, 36), [])))
    ctx = Context(world.store, world.db, world.game, inputs={"plays": {runner.WHOLE: "plays"}})
    seen = codex.CourtPoints(points=[])

    replies += [None] * 5
    with pytest.raises(codex.NoAnswer):
        steps._court(ctx)
    assert len(replies) == 2  # three were enough to see that nothing comes
    replies[:] = [seen, None, seen, seen, seen]
    with pytest.raises(runner.Partial, match="answer: 1"):
        steps._court(ctx)
    replies[:] = [seen]
    assert pickle.loads(steps._court(ctx)) == {} and not replies


def said(t: float, kind: str, player: str | None = None) -> whole.Logged:
    facts = {"to_player": None, "result": None, "value": None, "sure": True}
    row = {"frame": 0, "type": kind, "team": "light", "player": player, **facts}
    return whole.Logged(t, codex.LoggedEvent.model_validate(row))


def test_an_event_at_a_chunk_edge_counts_once() -> None:
    def joined(first: list[whole.Logged], second: list[whole.Logged]) -> list[tuple[float, str]]:
        found = whole._one_log({0: first, 1: second}, 0.0)
        return [(one.t, one.event.type) for one in found]

    assert joined([said(29.67, "pass")], [said(30.0, "pass")]) == [(29.67, "pass")]
    assert joined([said(30.3, "pass")], [said(30.0, "pass")]) == [(30.3, "pass")]
    # Only the first saw it just after the edge. Further on, the second had the better view.
    assert joined([said(30.3, "pass"), said(31.5, "steal")], []) == [(30.3, "pass")]
    assert joined([said(29.0, "pass")], [said(30.0, "pass")]) == [(29.0, "pass"), (30.0, "pass")]
    assert joined([said(29.8, "pass")], [said(30.0, "steal")]) == [(29.8, "pass"), (30.0, "steal")]


def test_a_putback_at_a_chunk_edge_stays_two_shots() -> None:
    first = [said(29.7, "shot"), said(30.2, "shot")]
    assert [one.t for one in whole._one_log({0: first, 1: [said(30.2, "shot")]}, 0.0)] == [
        29.7,
        30.2,
    ]
    second = [said(30.0, "shot"), said(30.5, "shot")]
    assert len(whole._one_log({0: [said(29.8, "shot")], 1: second}, 0.0)) == 2


def test_only_the_event_without_an_answer_is_asked_about_again(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[int] = []

    def ask(prompt: str, images: list[Path], schema: type[codex.Checks]) -> codex.Checks:
        sent.append(len(images))
        facts = {"shooter": "A", "made": None, "value": None, "passer": None, "sure": True}
        # The first reply leaves out event 1 and makes up an event 7.
        events = [{"event": i, **facts} for i in ((0, 2, 7) if len(sent) == 1 else (0,))]
        return schema.model_validate({"events": events})

    monkeypatch.setattr(astra.codex, "ask", ask)
    ctx = Context(world.store, world.db, world.game)
    makes = [lambda i=i: (f"event {i}", [bytes([i])] * (i + 1)) for i in range(3)]
    found: dict[int, codex.ShotCheck] = {}
    checks._look(ctx, dict(enumerate(makes)), found)
    assert set(found) == {0, 2}
    checks._look(ctx, dict(enumerate(makes)), found)
    assert set(found) == {0, 1, 2}
    assert sent == [6, 2]
