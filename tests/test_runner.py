"""Saved results and restarts: a killed or sleeping PC must never lose or double data."""

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, delete, select, text
from sqlalchemy.orm import Session

from film import __main__ as command
from film.models.codex import NoAnswer, PlanLimit, SignedOut
from film.pipeline import runner, waiting
from film.pipeline.db import Base, Event, Fix, Game, Run, Team, fix_event, open_db
from film.pipeline.runner import CHUNK_S, OVERLAP_S, Context, Partial, Step, run_game
from film.pipeline.store import LocalStore


def noop(*args: object) -> None:
    pass


@pytest.fixture
def ctx(tmp_path: Path) -> Context:
    return Context(LocalStore(tmp_path / "store"), open_db(tmp_path / "film.db"))


@pytest.fixture
def game(ctx: Context) -> int:
    ctx.store.put("videos/a.mp4", b"made-up video")
    return add_game(ctx.db, start_s=0.0, duration_s=150.0)  # five chunks


def add_game(db: Engine, **times: float) -> int:
    with Session(db) as session, session.begin():
        team = Team(name="us")
        session.add(team)
        session.flush()
        row = Game(team_id=team.team_id, video="videos/a.mp4", **times)
        session.add(row)
        session.flush()
        return row.id


def step(
    calls: list[int],
    stop_at: int | None = None,
    fail_at: int | None = None,
    name: str = "detect",
    needs: tuple[str, ...] = (),
    version: int = 1,
) -> Step:
    def run(ctx: Context) -> bytes:
        assert ctx.chunk is not None
        calls.append(ctx.chunk)
        if ctx.chunk == stop_at:
            raise KeyboardInterrupt
        if ctx.chunk == fail_at:
            raise RuntimeError("bad chunk")
        return f"{name}{ctx.chunk}".encode()

    return Step(name, version, needs, True, run)


def whole(name: str, needs: tuple[str, ...], run: Callable[[Context], bytes]) -> Step:
    return Step(name, 1, needs, False, run)


def states(ctx: Context, name: str) -> dict[int, str]:
    with Session(ctx.db) as session:
        rows = session.scalars(select(Run).where(Run.step == name))
        return {row.chunk: row.state for row in rows}


def test_resume_skips_finished_chunks(game: int, ctx: Context) -> None:
    calls: list[int] = []
    with pytest.raises(KeyboardInterrupt):
        run_game(game, [step(calls, stop_at=3)], ctx, noop)
    assert states(ctx, "detect") == {0: "done", 1: "done", 2: "done", 3: "running"}
    run_game(game, [step(calls)], ctx, noop)
    assert calls == [0, 1, 2, 3, 3, 4]  # only the stopped chunk is repeated


def test_new_version_reruns_it_and_what_needs_it(game: int, ctx: Context) -> None:
    calls: dict[str, list[int]] = {"detect": [], "track": [], "events": []}

    def steps(track_version: int) -> list[Step]:
        return [
            step(calls["detect"]),
            step(calls["track"], name="track", needs=("detect",), version=track_version),
            step(calls["events"], name="events", needs=("track",)),
        ]

    run_game(game, steps(1), ctx, noop)
    run_game(game, steps(2), ctx, noop)
    assert calls["detect"] == [0, 1, 2, 3, 4]
    assert calls["track"] == calls["events"] == [0, 1, 2, 3, 4] * 2
    # Going back is a change too: the saved rows hold version 2's work by now.
    run_game(game, steps(1), ctx, noop)
    assert calls["track"] == [0, 1, 2, 3, 4] * 3


def test_another_video_reruns_everything(game: int, ctx: Context) -> None:
    calls: list[int] = []
    run_game(game, [step(calls)], ctx, noop)
    ctx.store.put("videos/a.mp4", b"a different video")
    run_game(game, [step(calls)], ctx, noop)
    assert calls == [0, 1, 2, 3, 4] * 2


def test_failed_chunk_is_tried_three_times_then_game_continues(game: int, ctx: Context) -> None:
    calls: list[int] = []
    later: list[int] = []
    seen: list[dict[int, bytes]] = []

    def summary(c: Context) -> bytes:
        seen.append(c.read_chunks("track"))
        assert c.settled == {0, 1, 2, 3, 4}  # so that nobody waits for the one that failed
        return b"ok"

    def steps(fail_at: int | None) -> list[Step]:
        return [
            step(calls, fail_at=fail_at),
            step(later, name="track", needs=("detect",)),
            whole("summary", ("track",), summary),
        ]

    run_game(game, steps(2), ctx, noop)
    assert calls == [0, 1, 2, 2, 2, 3, 4]
    assert states(ctx, "detect") == {0: "done", 1: "done", 2: "failed", 3: "done", 4: "done"}
    assert later == [0, 1, 3, 4]  # skipped downstream
    assert states(ctx, "track")[2] == "skipped"
    assert sorted(seen[-1]) == [0, 1, 3, 4]  # the whole-game step uses what exists
    with Session(ctx.db) as session:
        errors = session.scalars(select(Run.error).where(Run.state == "failed")).all()
    assert len(errors) == 1 and errors[0]
    assert errors[0].startswith("Traceback") and errors[0].endswith("RuntimeError: bad chunk\n")

    run_game(game, steps(None), ctx, noop)  # a restart tries the failed chunk again
    assert calls[-1] == 2 and later[-1] == 2
    assert sorted(seen[-1]) == [0, 1, 2, 3, 4]  # and the summary is redone with it


def test_failed_whole_game_step_skips_what_needs_it(game: int, ctx: Context) -> None:
    calls: list[int] = []
    progress: list[tuple[str, int | None, str]] = []

    def broken(c: Context) -> bytes:
        raise ValueError("no court")

    steps = [whole("court", (), broken), step(calls, name="camera", needs=("court",))]
    run_game(game, steps, ctx, lambda *a: progress.append(a))
    assert not calls
    assert progress == [("court", None, "failed")] + [("camera", i, "skipped") for i in range(5)]


def test_chunk_by_chunk_after_the_whole_game_steps_it_needs(game: int, ctx: Context) -> None:
    order: list[str] = []

    def note(c: Context) -> bytes:
        order.append(f"{c.chunk}:{c.start_s:g}-{c.end_s:g}")
        return b""

    def court(c: Context) -> bytes:
        order.append("court")
        return b"court"

    def camera(c: Context) -> bytes:
        assert c.read("court") == b"court" and c.read("detect") == b""
        order.append(f"camera{c.chunk}")
        return b""

    steps = [
        Step("detect", 1, (), True, note),
        whole("court", (), court),
        Step("camera", 1, ("court", "detect"), True, camera),
    ]
    run_game(game, steps, ctx, noop)
    assert (CHUNK_S, OVERLAP_S) == (30.0, 2.0)
    assert order[:5] == ["court", "0:0-32", "camera0", "1:30-62", "camera1"]
    assert order[-2] == "4:120-150"  # the last chunk stops where the video does


def test_astra_is_waited_for_beside_detection(game: int, ctx: Context) -> None:
    looked = {chunk: threading.Event() for chunk in range(6)}

    def look(c: Context) -> bytes:
        looked[c.chunk or 0].set()
        return b""

    def ask(c: Context) -> bytes:
        # The next chunk is looked at while this one waits for its answer.
        assert c.chunk == 4 or looked[(c.chunk or 0) + 1].wait(10)
        return b""

    steps = [
        Step("detect", 1, (), True, look, lane="detect"),
        Step("anchors", 1, ("detect",), True, ask, lane="astra"),
    ]
    run_game(game, steps, ctx, noop)
    assert set(states(ctx, "anchors").values()) == {"done"}


@pytest.mark.parametrize("problem", [PlanLimit("used up"), SignedOut("sign in")])
def test_waiting_for_astra_is_not_a_failure(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch, problem: Exception
) -> None:
    monkeypatch.setattr(waiting, "SOON", timedelta(seconds=0.05))
    monkeypatch.setattr(waiting, "PLAN_WAIT", timedelta(seconds=0.05))
    problems = [problem] * 5  # more than the tries a failure gets
    calls: list[int] = []
    seen: list[tuple[str | None, list[int]]] = []

    def ask(c: Context) -> bytes:
        if problems:
            raise problems.pop()
        return b""

    def watch(name: str, chunk: int | None, state: str) -> None:
        if state == "waiting":
            with Session(ctx.db) as session:
                row = session.scalars(select(Run).where(Run.state == "waiting")).first()
                seen.append((row.error if row else None, list(calls)))

    steps = [Step("log", 1, (), True, ask, lane="astra"), step(calls)]
    run_game(game, steps, ctx, watch)
    assert seen[0][0] == str(problem)
    assert set(states(ctx, "log").values()) == {"done"}
    assert calls == [0, 1, 2, 3, 4]  # the other work went on, once


def test_refused_chunks_come_back_in_their_order(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "SOON", timedelta(seconds=0.05))
    monkeypatch.setattr(waiting, "PLAN_WAIT", timedelta(seconds=0.5))
    calls: list[int] = []

    def camera(c: Context) -> bytes:
        calls.append(c.chunk or 0)
        if len(calls) <= 5:
            raise PlanLimit("used up")
        return b""

    run_game(game, [Step("camera", 1, (), True, camera)], ctx, noop)
    assert calls == [0, 1, 2, 3, 4] * 2


def test_an_outage_is_waited_out(game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.1))
    lock = threading.Lock()
    now: list[int] = []  # asking at this moment
    most: list[int] = []  # the most at once, for each request
    waits: list[str | None] = []

    def ask(c: Context) -> bytes:
        with lock:
            now.append(1)
            most.append(len(now))
            down = len(most) <= 6
        time.sleep(0.02)
        with lock:
            now.pop()
        if down:
            raise NoAnswer("Astra gives no answer")
        c.answered.set()
        return b""

    def watch(name: str, chunk: int | None, state: str) -> None:
        if state == "waiting":
            with Session(ctx.db) as session:
                waits.append(session.scalars(select(Run.error).where(Run.error != "")).first())

    began = time.monotonic()
    run_game(game, [Step("log", 1, (), True, ask, lane="astra")], ctx, watch)
    assert set(states(ctx, "log").values()) == {"done"}
    assert waits[0] == "Astra gives no answer"
    # Four at once found it down, then one at a time tried again, after waits that double.
    assert most[4:7] == [1, 1, 1]
    assert time.monotonic() - began > 0.1 + 0.2 + 0.4


def test_one_chunk_that_astra_never_answers_fails_alone(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    monkeypatch.setitem(runner.LANES, "astra", 1)

    def ask(c: Context) -> bytes:
        if c.chunk == 1:
            raise NoAnswer("Astra gives no answer")
        c.answered.set()
        return b""

    run_game(game, [Step("log", 1, (), True, ask, lane="astra")], ctx, noop)
    assert states(ctx, "log") == {0: "done", 1: "failed", 2: "done", 3: "done", 4: "done"}


def test_after_an_outage_the_earliest_chunks_go_first(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    with Session(ctx.db) as session, session.begin():
        session.get_one(Game, game).duration_s = 30.0 * 20
    asked: list[int] = []
    answered: list[int] = []

    def ask(c: Context) -> bytes:
        asked.append(c.chunk or 0)
        if len(asked) <= 4:
            time.sleep(0.05)
            raise NoAnswer("Astra gives no answer")
        time.sleep(0.02)
        answered.append(c.chunk or 0)
        c.answered.set()
        return b""

    run_game(game, [Step("log", 1, (), True, ask, lane="astra")], ctx, noop)
    assert sorted(answered) == list(range(20))
    assert max(answered.index(chunk) for chunk in range(4)) < 8


def test_a_game_without_answers_steps_aside_and_comes_back(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    monkeypatch.setattr(waiting, "LONGEST_OUTAGE_WAIT", timedelta(seconds=0.5))
    monkeypatch.setattr(runner, "FIRST_PLAYS", 9)
    second = add_game(ctx.db, start_s=0.0, duration_s=30.0)
    down = True
    asked: list[tuple[int, int | None]] = []
    shown: list[tuple[int, list[int], int]] = []  # game, its chunks, and requests by then
    ended = {game: threading.Event(), second: threading.Event()}
    page: list[tuple[str, str | None]] = []

    def ask(c: Context) -> bytes:
        asked.append((c.game_id, c.chunk))
        if c.game_id == game and c.chunk in (3, 4) and down:
            time.sleep(0.3)  # until the others have their answers
            raise NoAnswer("Astra gives no answer")
        c.answered.set()
        return b""

    def tail(c: Context) -> bytes:
        shown.append((c.game_id, sorted(c.read_chunks("log")), len(asked)))
        if len(shown) == 1:
            assert c.settled == {0, 1, 2, 3, 4}  # it does not wait for the last ones
        if c.game_id == second or len(c.read_chunks("log")) == 5:
            with Session(ctx.db) as session:
                rows = session.scalars(select(Run).where(Run.game_id == game, Run.chunk == 4))
                page.extend((row.state, row.error) for row in rows)
            ended[c.game_id].set()
        return b""

    steps = [Step("log", 1, (), True, ask, lane="astra"), whole("game", ("log",), tail)]
    monkeypatch.setattr(command, "STEPS", steps)
    start = command._worker(ctx)
    start(game)
    start(second)
    assert ended[second].wait(30)
    assert page[0] == ("waiting", "Astra gives no answer")  # the page keeps saying so
    assert shown[0][:2] == (game, [0, 1, 2]) and shown[0][2] == 5  # before the first wait
    turn = asked.index((second, 0))
    # Two found it down, then one request after each of three waits.
    assert len([one for one in asked[:turn] if one[1] in (3, 4)]) == 2 + 3
    time.sleep(2.5)
    down = False
    assert ended[game].wait(30)  # by itself
    later = [one for one in asked[turn + 1 :]]
    assert 3 <= len(later) <= 9  # one request each time, and then the two that were open
    assert len([one for one in shown if one[0] == game]) == 2
    # They took turns, so that one question alone cannot keep the others from being asked.
    assert later[0] != later[1]


def test_a_used_up_plan_shows_what_is_finished(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "PLAN_WAIT", timedelta(seconds=0.05))
    monkeypatch.setitem(runner.LANES, "astra", 1)
    asked: list[int] = []
    shown: list[tuple[list[int], bool]] = []
    back = False

    def ask(c: Context) -> bytes:
        if c.chunk in (2, 3, 4) and not back:
            raise PlanLimit("used up")
        asked.append(c.chunk or 0)
        return b""

    def check(c: Context) -> bytes:
        nonlocal back
        shown.append((sorted(c.read_chunks("log")), c.shut))
        if c.shut:
            back = True
            raise Partial(b"some", "events without an answer: 3", again=False)
        return b"all"

    steps = [
        Step("log", 1, (), True, ask, lane="astra"),
        Step("checks", 1, ("log",), False, check, lane="astra"),
    ]
    run_game(game, steps, ctx, noop)
    assert shown[0] == ([0, 1], True)
    assert shown[-1] == ([0, 1, 2, 3, 4], False)
    assert sorted(asked) == [0, 1, 2, 3, 4]
    with Session(ctx.db) as session:
        assert not session.scalars(select(Run).where(Run.error.is_not(None))).all()


def test_second_looks_go_before_a_refused_step_that_others_need(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.05))
    monkeypatch.setattr(runner, "FIRST_PLAYS", 9)
    asked: list[str] = []

    def live(c: Context) -> bytes:
        asked.append(f"live {c.chunk}")
        if c.chunk == 4:
            time.sleep(0.2)  # the last to be asked
            raise NoAnswer("Astra gives no answer")
        c.answered.set()
        return b""

    def check(c: Context) -> bytes:
        if c.shut:
            raise Partial(b"some", "events without an answer: 3", again=False)
        asked.append("checks")
        c.answered.set()
        return b"all"

    steps = [
        Step("live", 1, (), True, live, lane="astra"),
        step([], needs=("live",)),
        Step("checks", 1, ("detect",), False, check, lane="astra"),
    ]
    with pytest.raises(runner.Unanswered, match="live chunk 4$"):
        run_game(game, steps, ctx, noop)
    assert asked[5:7] == ["checks", "live 4"]
    assert asked.count("checks") == 1


def test_missing_answers_are_asked_for_at_the_next_start(game: int, ctx: Context) -> None:
    asked: list[int] = []
    tracked: list[int] = []
    there = b"some"

    def ask(c: Context) -> bytes:
        asked.append(c.chunk or 0)
        if c.chunk == 1 and there != b"all":
            raise Partial(there, "1 of 6 questions had no answer")
        return b"all"

    def track(c: Context) -> bytes:
        tracked.append(c.chunk or 0)
        return c.read("anchors")

    steps = [
        Step("anchors", 1, (), True, ask),
        Step("track", 1, ("anchors",), True, track),
    ]
    run_game(game, steps, ctx, noop)
    assert asked.count(1) == 3 and asked.count(0) == 1
    assert set(states(ctx, "track").values()) == {"done"}  # with what there is
    run_game(game, steps, ctx, noop, span=(60.0, 90.0))  # not in this span: used as it is
    assert asked.count(1) == 3 and states(ctx, "track")[1] == "done"
    run_game(game, steps, ctx, noop)
    assert asked.count(1) == 6 and asked.count(0) == 1
    assert tracked.count(1) == 1  # nothing new came
    there = b"all"
    run_game(game, steps, ctx, noop)
    run_game(game, steps, ctx, noop)
    assert asked.count(1) == 7 and tracked.count(1) == 2 and tracked.count(0) == 1


def test_only_the_part_that_is_used_counts(game: int, ctx: Context) -> None:
    calls: list[int] = []
    live = {str(chunk): True for chunk in range(5)}

    def plays(c: Context) -> bytes:
        return json.dumps(live).encode()

    def mine(c: Context) -> object:
        return json.loads(c.read("plays"))[str(c.chunk)]

    def steps(version: int) -> list[Step]:
        detect = replace(step(calls, needs=("plays",)), also=mine, partly=("plays",))
        return [Step("plays", version, (), False, plays), detect]

    run_game(game, steps(1), ctx, noop)
    live["3"] = False
    run_game(game, steps(2), ctx, noop)
    assert calls == [0, 1, 2, 3, 4, 3]


def test_plays_that_were_shown_stay(game: int, ctx: Context) -> None:
    with Session(ctx.db) as session, session.begin():
        session.get_one(Game, game).duration_s = 30.0 * 9
    seen: list[list[int]] = []

    def tail(c: Context) -> bytes:
        seen.append(sorted(c.read_chunks("detect")))
        return b""

    def steps(fail_at: int | None = None) -> list[Step]:
        return [step([], fail_at=fail_at), whole("game", ("detect",), tail)]

    run_game(game, steps(), ctx, noop, span=(180.0, 270.0))
    assert seen == [[6, 7, 8]]
    run_game(game, steps(fail_at=4), ctx, noop)
    assert seen[1:] == [[0, 1, 2, 3, 5, 6, 7, 8]]  # not first with 0 to 2 alone
    run_game(game, steps(), ctx, noop)  # nor while the failed chunk is tried again
    assert seen[2:] == [[0, 1, 2, 3, 4, 5, 6, 7, 8]]


def test_whole_game_steps_run_on_what_is_finished(game: int, ctx: Context) -> None:
    with Session(ctx.db) as session, session.begin():
        session.get_one(Game, game).duration_s = 30.0 * 26
    seen: list[list[int]] = []
    after: list[list[int]] = []

    def tail(c: Context) -> bytes:
        seen.append(sorted(c.read_chunks("detect")))
        return b""

    def last(c: Context) -> bytes:
        after.append(sorted(c.read_chunks("detect")))
        return b""

    steps = [step([]), whole("game", ("detect",), tail), whole("end", ("game", "detect"), last)]
    run_game(game, steps, ctx, noop)
    assert [len(chunks) for chunks in seen] == [3, 23, 26]
    assert after == seen  # all of them saw the same chunks


def test_whole_game_steps_leave_no_gap_behind(
    game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "FIRST_PLAYS", 1)
    monkeypatch.setattr(runner, "MORE_PLAYS", 1)
    others = threading.Semaphore(0)
    seen: list[list[int]] = []

    def ask(c: Context) -> bytes:
        if c.chunk == 0:  # the first answer comes last
            assert all(others.acquire(timeout=10) for _ in range(3))
        else:
            others.release()
        return b""

    def tail(c: Context) -> bytes:
        seen.append(sorted(c.settled))
        return b""

    steps = [Step("log", 1, (), True, ask, lane="astra"), whole("game", ("log",), tail)]
    run_game(game, steps, ctx, noop)
    assert all(chunks == list(range(len(chunks))) for chunks in seen)
    assert seen[-1] == [0, 1, 2, 3, 4]


def test_a_range_runs_only_its_chunks(game: int, ctx: Context) -> None:
    calls: list[int] = []
    seen: list[list[int]] = []

    def tail(c: Context) -> bytes:
        seen.append(sorted(c.read_chunks("detect")))
        return b""

    steps = [step(calls), whole("game", ("detect",), tail)]
    run_game(game, steps, ctx, noop, span=(60.0, 90.0))
    assert calls == [2] and seen == [[2]]
    run_game(game, steps, ctx, noop, span=(0.0, 31.0))
    assert calls == [2, 0, 1] and seen[-1] == [0, 1, 2]  # with what was there before
    run_game(game, steps, ctx, noop)
    assert calls == [2, 0, 1, 3, 4]


def test_no_chunks_leave_the_events_alone(game: int, ctx: Context) -> None:
    def save(c: Context) -> bytes:
        c.save_events([shot(10.0, 7)] if c.read_chunks("detect") else [])
        return b""

    run_game(game, [step([]), whole("events", ("detect",), save)], ctx, noop)

    def broken(c: Context) -> bytes:
        raise ValueError("no")

    steps = [Step("detect", 2, (), True, broken), whole("events", ("detect",), save)]
    run_game(game, steps, ctx, noop)
    assert events(ctx) == [(10.0, "light", 7, "auto")]


def test_rows_a_step_reads_are_part_of_its_input(game: int, ctx: Context) -> None:
    calls: list[int] = []
    roster = ["12"]

    def run(c: Context) -> bytes:
        calls.append(1)
        return b""

    steps = [Step("game", 1, (), False, run, also=lambda c: roster)]
    run_game(game, steps, ctx, noop)
    run_game(game, steps, ctx, noop)
    assert len(calls) == 1
    roster.append("13")
    run_game(game, steps, ctx, noop)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "steps",
    [
        [whole("a", ("b",), lambda c: b""), whole("b", (), lambda c: b"")],
        [whole("a", (), lambda c: b""), whole("a", (), lambda c: b"")],
    ],
)
def test_bad_step_list_is_refused(game: int, ctx: Context, steps: list[Step]) -> None:
    with pytest.raises(ValueError):
        run_game(game, steps, ctx, noop)


def event_step(version: int, *rows: dict[str, Any], chunked: bool = False) -> Step:
    def run(c: Context) -> bytes:
        c.save_events(list(rows))
        return b""

    return Step("events", version, (), chunked, run)


def shot(t: float, track: int, side: str = "light") -> dict[str, Any]:
    return {"t": t, "type": "shot", "side": side, "track": track, "status": "auto"}


def events(ctx: Context) -> list[tuple[float, str | None, int | None, str]]:
    with Session(ctx.db) as session:
        rows = session.scalars(select(Event).order_by(Event.t))
        return [(e.t, e.side, e.track, e.status) for e in rows]


def fix(ctx: Context, t: float, field: str, value: object) -> None:
    with Session(ctx.db) as session, session.begin():
        fix_event(session, session.scalars(select(Event).where(Event.t == t)).one(), field, value)


@pytest.mark.parametrize("chunked", [False, True])
def test_fixes_survive_a_rerun(game: int, ctx: Context, chunked: bool) -> None:
    run_game(game, [event_step(1, shot(10.0, 7), shot(40.0, 8), chunked=chunked)], ctx, noop)
    fix(ctx, 10.0, "track", 11)
    fix(ctx, 10.0, "side", "dark")  # a second fix still matches what the step will say again
    rerun = event_step(2, shot(11.2, 7), shot(40.0, 8), chunked=chunked)
    run_game(game, [rerun], ctx, noop)
    assert events(ctx) == [(11.2, "dark", 11, "fixed"), (40.0, "light", 8, "auto")]
    with Session(ctx.db) as session:
        old_new = session.execute(select(Fix.field, Fix.old_value, Fix.new_value)).all()
    assert old_new == [("track", 7, 11), ("side", "light", "dark")]


def test_a_fix_the_rerun_misses_is_kept_until_it_is_found_again(game: int, ctx: Context) -> None:
    run_game(game, [event_step(1, shot(10.0, 7))], ctx, noop)
    fix(ctx, 10.0, "track", 11)
    run_game(game, [event_step(2, shot(12.0, 7))], ctx, noop)  # too far off to be the same
    assert events(ctx) == [(10.0, "light", 11, "fixed"), (12.0, "light", 7, "auto")]
    run_game(game, [event_step(3, shot(10.5, 7))], ctx, noop)
    assert events(ctx) == [(10.5, "light", 11, "fixed")]


def test_a_fix_on_a_chunk_edge_is_not_doubled(game: int, ctx: Context) -> None:
    def per_chunk(version: int, t: float) -> Step:
        return event_step(version, shot(t, 7), chunked=True)

    run_game(game, [per_chunk(1, 29.5)], ctx, noop)
    fix(ctx, 29.5, "track", 11)
    run_game(game, [per_chunk(2, 30.4)], ctx, noop)  # now belongs to the next chunk
    assert events(ctx) == [(30.4, "light", 11, "fixed")]
    run_game(game, [per_chunk(3, 29.6)], ctx, noop)
    # Chunk 0 saw the next chunk's fixed row still there and dropped its copy, so it comes
    # back from the fix, at the time it was fixed at.
    assert events(ctx) == [(29.5, "light", 11, "fixed")]


def rerun_chunk(game: int, ctx: Context, step: Step, chunk: int) -> None:
    """Forget one chunk's run, so only that chunk is done again."""
    with Session(ctx.db) as session, session.begin():
        session.execute(delete(Run).where(Run.chunk == chunk))
    run_game(game, [step], ctx, noop)


def test_rerunning_only_the_logging_chunk_does_not_double_a_moved_event(
    game: int, ctx: Context
) -> None:
    other = shot(30.6, 8)  # already stored by the next chunk, so it is not the rerun's to remove
    step = event_step(1, shot(29.5, 7), other, chunked=True)
    run_game(game, [step], ctx, noop)
    fix(ctx, 29.5, "t", 30.5)
    rerun_chunk(game, ctx, step, 0)
    assert events(ctx) == [(30.5, "light", 7, "fixed"), (30.6, "light", 8, "auto")]


def test_an_event_relogged_across_the_edge_is_not_doubled(game: int, ctx: Context) -> None:
    logged = shot(30.2, 7)
    step = event_step(1, logged, chunked=True)
    run_game(game, [step], ctx, noop)
    fix(ctx, 30.2, "track", 11)
    logged["t"] = 29.9  # now chunk 0's, while chunk 1's result is reused
    rerun_chunk(game, ctx, step, 0)
    assert events(ctx) == [(30.2, "light", 11, "fixed")]


@pytest.mark.parametrize("fixed_t", [29.4, 30.5])
@pytest.mark.parametrize("only", [None, 0, 1])
def test_a_rerun_never_removes_a_different_event_nearby(
    game: int, ctx: Context, fixed_t: float, only: int | None
) -> None:
    step = event_step(1, shot(29.4, 7), shot(30.5, 9), chunked=True)  # a miss and its putback
    run_game(game, [step], ctx, noop)
    fix(ctx, fixed_t, "track", 11)
    expected = [
        (t, "light", 11, "fixed") if t == fixed_t else (t, "light", track, "auto")
        for t, track in ((29.4, 7), (30.5, 9))
    ]
    for _ in range(2):
        if only is None:
            with Session(ctx.db) as session, session.begin():
                session.execute(delete(Run))
            run_game(game, [step], ctx, noop)
        else:
            rerun_chunk(game, ctx, step, only)
        assert events(ctx) == expected


def test_a_missed_fixed_event_does_not_take_over_its_neighbour(game: int, ctx: Context) -> None:
    run_game(game, [event_step(1, shot(29.4, 7), shot(30.5, 9), chunked=True)], ctx, noop)
    fix(ctx, 30.5, "track", 11)
    run_game(game, [event_step(2, shot(29.4, 7), chunked=True)], ctx, noop)  # putback not seen
    assert events(ctx) == [(29.4, "light", 7, "auto"), (30.5, "light", 11, "fixed")]


def test_only_event_fields_can_be_fixed(game: int, ctx: Context) -> None:
    run_game(game, [event_step(1, shot(10.0, 7))], ctx, noop)
    with pytest.raises(ValueError):
        fix(ctx, 10.0, "team_id", 2)


@pytest.mark.parametrize(
    "key",
    ["", "../x", "a/../../x", "/etc/x", "C:/x", "c:x", "a\\b", "..\\x", "a//b", "./a", "a/.. /x"],
)
def test_keys_cannot_leave_the_store(tmp_path: Path, key: str) -> None:
    store = LocalStore(tmp_path)
    with pytest.raises(ValueError):
        store.put(key, b"x")
    with pytest.raises(ValueError):
        store.get(key)


def test_put_replaces_whole_files_and_leaves_no_temporary(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    assert not store.exists("a/b.bin")
    store.put("a/b.bin", b"one")
    store.put("a/b.bin", b"two")
    assert store.get("a/b.bin") == b"two" and store.exists("a/b.bin")
    assert [p.name for p in (tmp_path / "a").iterdir()] == ["b.bin"]


def test_put_waits_out_a_file_that_is_briefly_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, refused = os.replace, [True, True]

    def busy(source: Path, target: Path) -> None:  # what Windows does while a reader has it
        if refused:
            refused.pop()
            raise PermissionError
        real(source, target)

    monkeypatch.setattr(os, "replace", busy)
    store = LocalStore(tmp_path)
    store.put("a", b"x")
    assert store.get("a") == b"x" and not refused


def test_database_is_migrated_with_wal_and_foreign_keys(tmp_path: Path) -> None:
    path = tmp_path / "a b %#" / "film.db"
    open_db(path).dispose()
    db = open_db(path)  # opening again changes nothing
    with db.connect() as connection:
        assert connection.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert connection.execute(text("PRAGMA foreign_keys")).scalar() == 1
        # The migrations must build exactly what the code describes.
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
    assert all("team_id" in table.columns for table in Base.metadata.tables.values())


def test_video_length_is_read_when_the_game_has_none(ctx: Context) -> None:
    path = ctx.store.path("videos/a.mp4")
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=1)
        encoder = stream.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = 16, 16, "yuv420p"
        for i in range(40):
            frame = av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), format="bgr24")
            frame.pts, frame.time_base = i, Fraction(1, 1)
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    calls: list[int] = []
    run_game(add_game(ctx.db), [step(calls)], ctx, noop)
    assert calls == [0, 1]
