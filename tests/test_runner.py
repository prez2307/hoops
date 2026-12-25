"""Saved results and restarts: a killed or sleeping PC must never lose or double data."""

import itertools
import json
import os
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import Engine, delete, select, text
from sqlalchemy.orm import Session

from film import __main__ as command
from film.api.app import create_app
from film.models.codex import NoAnswer, PlanLimit, SignedOut
from film.pipeline import astra, checks, runner, waiting
from film.pipeline.db import Base, Event, Fix, Game, Run, Team, fix_event, open_db
from film.pipeline.runner import CHUNK_S, OVERLAP_S, Context, Partial, Step, run_game
from film.pipeline.store import LocalStore
from film.pipeline.waiting import Again, Shut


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


def ask(c: Context, reply: Callable[[], bytes | None], question: str = "") -> bytes:
    """One question to a made-up Astra, as a step asks it."""
    answer = c.gate.ask(c.asker, question, reply)
    if answer is None:
        raise NoAnswer("Astra gives no answer")
    return answer


def finish(
    game: int, steps: list[Step], ctx: Context, watch: Callable[..., None] = noop
) -> list[Again]:
    """Runs the game again whenever it says, as `film run` does."""
    waits = []
    while again := run_game(game, steps, ctx, watch):
        waits.append(again)
        time.sleep(max(0.0, (again.at - datetime.now(UTC)).total_seconds()))
    return waits


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OUTAGE_WAIT", "PLAN_WAIT", "SOON"):
        monkeypatch.setattr(waiting, name, timedelta(seconds=0.05))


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
    game: int, ctx: Context, quick: None, problem: Exception
) -> None:
    problems = [problem] * 5  # more than the tries a failure gets
    calls: list[int] = []
    seen: list[str | None] = []

    def reply() -> bytes:
        if problems:
            raise problems.pop()
        return b""

    def watch(name: str, chunk: int | None, state: str) -> None:
        if state == "waiting":
            with Session(ctx.db) as session:
                seen.append(
                    session.scalars(select(Run.error).where(Run.state == "waiting")).first()
                )

    steps = [Step("log", 1, (), True, lambda c: ask(c, reply), lane="astra"), step(calls)]
    waits = finish(game, steps, ctx, watch)
    assert seen[0] == str(problem) and {again.why for again in waits} == {str(problem)}
    assert set(states(ctx, "log").values()) == {"done"}
    assert calls == [0, 1, 2, 3, 4]  # the other work went on, once


def test_refused_chunks_come_back_in_their_order(
    game: int, ctx: Context, quick: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "PLAN_WAIT", timedelta(seconds=0.5))
    calls: list[int] = []
    sent: list[int] = []

    def camera(c: Context) -> bytes:
        def reply() -> bytes:
            sent.append(c.chunk or 0)
            if len(sent) == 1:
                raise PlanLimit("used up")
            return b""

        calls.append(c.chunk or 0)
        return ask(c, reply)

    finish(game, [Step("camera", 1, (), True, camera)], ctx)
    assert calls == [0, 1, 2, 3, 4] * 2
    assert sent == [0, 0, 1, 2, 3, 4]  # one request found the plan used up


def test_an_outage_is_waited_out(game: int, ctx: Context, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(waiting, "OUTAGE_WAIT", timedelta(seconds=0.1))
    lock = threading.Lock()
    now: list[int] = []  # asking at this moment
    alone: list[int] = []  # the most at once, for each request after it was found down
    waits: list[str | None] = []

    def reply() -> bytes | None:
        with lock:
            now.append(1)
            if waits:
                alone.append(len(now))
            down = len(alone) <= 2
        time.sleep(0.05)
        with lock:
            now.pop()
        return None if down else b""

    def watch(name: str, chunk: int | None, state: str) -> None:
        if state == "waiting":
            with Session(ctx.db) as session:
                waits.append(session.scalars(select(Run.error).where(Run.error != "")).first())

    began = time.monotonic()
    finish(game, [Step("log", 1, (), True, lambda c: ask(c, reply), lane="astra")], ctx, watch)
    assert set(states(ctx, "log").values()) == {"done"}
    assert waits[0] == "Astra gives no answer"
    # Then one at a time tried again, after waits that double.
    assert alone[:3] == [1, 1, 1]
    assert time.monotonic() - began > 0.1 + 0.2 + 0.4


def test_one_chunk_that_astra_never_answers_is_left_open_alone(
    game: int, ctx: Context, quick: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(runner.LANES, "astra", 1)
    asked: list[int] = []

    def log(c: Context) -> bytes:
        def reply() -> bytes | None:
            asked.append(c.chunk or 0)
            return None if c.chunk == 1 else b""

        return ask(c, reply)

    steps = [Step("log", 1, (), True, log, lane="astra")]
    again = run_game(game, steps, ctx, noop)
    assert again and again.why == "Astra gives no answer to: log chunk 1"
    assert states(ctx, "log") == {0: "done", 1: "waiting", 2: "done", 3: "done", 4: "done"}
    assert asked == [0, 1, 1, 1, 2, 3, 4]


def test_a_question_never_answered_does_not_keep_others_from_being_tried(
    game: int, ctx: Context, quick: None
) -> None:
    down = True

    def log(c: Context) -> bytes:
        return ask(c, lambda: None if down or c.chunk == 0 else b"")

    steps = [Step("log", 1, (), True, log, lane="astra")]
    assert run_game(game, steps, ctx, noop)
    down = False
    for _ in range(3):  # each time another one goes alone
        time.sleep(0.5)
        run_game(game, steps, ctx, noop)
    assert states(ctx, "log") == {0: "waiting", 1: "done", 2: "done", 3: "done", 4: "done"}


def test_after_an_outage_the_earliest_chunks_go_first(game: int, ctx: Context, quick: None) -> None:
    with Session(ctx.db) as session, session.begin():
        session.get_one(Game, game).duration_s = 30.0 * 20
    asked: list[int] = []
    answered: list[int] = []

    def log(c: Context) -> bytes:
        def reply() -> bytes | None:
            asked.append(c.chunk or 0)
            if len(asked) <= 4:
                time.sleep(0.05)
                return None
            time.sleep(0.02)
            answered.append(c.chunk or 0)
            return b""

        return ask(c, reply)

    finish(game, [Step("log", 1, (), True, log, lane="astra")], ctx)
    assert sorted(answered) == list(range(20))
    assert max(answered.index(chunk) for chunk in range(4)) < 8


def test_a_game_without_answers_steps_aside_and_comes_back(
    game: int, ctx: Context, quick: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(waiting, "LONGEST_OUTAGE_WAIT", timedelta(seconds=0.2))
    monkeypatch.setattr(runner, "FIRST_PLAYS", 9)
    second = add_game(ctx.db, start_s=0.0, duration_s=30.0)
    down = True
    asked: list[tuple[int, int | None]] = []
    shown: list[tuple[int, list[int]]] = []  # game, and its chunks
    ended = {game: threading.Event(), second: threading.Event()}
    page: list[tuple[str, str | None]] = []

    def log(c: Context) -> bytes:
        def reply() -> bytes | None:
            asked.append((c.game_id, c.chunk))
            return None if c.game_id == game and c.chunk in (3, 4) and down else b""

        return ask(c, reply)

    def tail(c: Context) -> bytes:
        shown.append((c.game_id, sorted(c.read_chunks("log"))))
        if len(shown) == 1:
            assert c.settled == {0, 1, 2, 3, 4}  # it does not wait for the last ones
        if c.game_id == second or len(c.read_chunks("log")) == 5:
            with Session(ctx.db) as session:
                rows = session.scalars(select(Run).where(Run.game_id == game, Run.chunk == 4))
                page.extend((row.state, row.error) for row in rows)
            ended[c.game_id].set()
        return b""

    steps = [Step("log", 1, (), True, log, lane="astra"), whole("game", ("log",), tail)]
    monkeypatch.setattr(command, "STEPS", steps)
    start = command._worker(ctx)
    start(game)
    start(second)
    assert ended[second].wait(30)
    assert page[0] == ("waiting", "Astra gives no answer")  # the page keeps saying so
    assert shown[0] == (game, [0, 1, 2])
    turn = asked.index((second, 0))
    assert len([one for one in asked[:turn] if one[1] in (3, 4)]) == 2 * 3
    time.sleep(1.5)
    assert len(shown) == 2  # nothing new, so nothing is shown again
    down = False
    assert ended[game].wait(30)  # by itself
    assert {chunk for _, chunk in asked[turn + 1 :]} == {3, 4}
    assert len([one for one in shown if one[0] == game]) == 2


def test_a_used_up_plan_shows_what_is_finished(
    game: int, ctx: Context, quick: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(runner.LANES, "astra", 1)
    asked: list[int] = []
    shown: list[tuple[list[int], bool]] = []
    back = False

    def log(c: Context) -> bytes:
        def reply() -> bytes:
            if c.chunk in (2, 3, 4) and not back:
                raise PlanLimit("used up")
            asked.append(c.chunk or 0)
            return b""

        return ask(c, reply)

    def check(c: Context) -> bytes:
        try:
            ask(c, lambda: b"")
        except Shut as why:
            shown.append((sorted(c.read_chunks("log")), False))
            raise Partial(b"some", "events without an answer: 3") from why
        shown.append((sorted(c.read_chunks("log")), True))
        return b"all"

    steps = [
        Step("log", 1, (), True, log, lane="astra"),
        Step("checks", 1, ("log",), False, check, lane="astra"),
    ]
    monkeypatch.setattr(waiting, "PLAN_WAIT", timedelta(seconds=0.5))
    again = run_game(game, steps, ctx, noop)
    assert again and again.why == "used up"
    assert shown == [([0, 1], False)]
    back = True
    finish(game, steps, ctx)
    assert shown[-1] == ([0, 1, 2, 3, 4], True)
    assert sorted(asked) == [0, 1, 2, 3, 4]
    with Session(ctx.db) as session:
        assert not session.scalars(select(Run).where(Run.error.is_not(None))).all()


def test_a_refused_step_that_others_need_does_not_hold_the_second_looks_back(
    game: int, ctx: Context, quick: None
) -> None:
    asked: list[str] = []

    def request(c: Context) -> bytes:
        def reply() -> bytes | None:
            asked.append(c.step if c.chunk is None else f"{c.step} {c.chunk}")
            return None if c.chunk == 4 else b""

        return ask(c, reply)

    steps = [
        Step("live", 1, (), True, request, lane="astra"),
        step([], needs=("live",)),
        Step("checks", 1, ("detect",), False, request, lane="astra"),
    ]
    again = run_game(game, steps, ctx, noop)
    assert again and again.why.endswith(": live chunk 4")
    assert "checks" in asked and asked.count("live 4") == 3


def test_missing_answers_are_asked_for_at_the_next_start(game: int, ctx: Context) -> None:
    asked: list[int] = []
    tracked: list[int] = []
    there = b"some"

    def anchors(c: Context) -> bytes:
        def reply() -> bytes | None:
            asked.append(c.chunk or 0)
            return None if c.chunk == 1 and there != b"all" else b"all"

        try:
            return ask(c, reply)
        except NoAnswer as why:
            raise Partial(there, "1 of 6 questions had no answer") from why

    def track(c: Context) -> bytes:
        tracked.append(c.chunk or 0)
        return c.read("anchors")

    steps = [
        Step("anchors", 1, (), True, anchors),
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


def test_a_long_outage_never_shrinks_what_is_shown(game: int, ctx: Context, quick: None) -> None:
    """Chunk 0 is shown with an answer missing. It is asked for again while nothing is answered."""
    silent: set[object] = {("anchors", 0), ("log", 4), "checks"}
    shown: list[list[int]] = []
    ended: list[frozenset[int]] = []  # an end of play that was shown stays one

    def request(c: Context, name: str) -> bytes:
        try:
            return ask(c, lambda: None if silent & {"all", name, (name, c.chunk)} else b"all")
        except (NoAnswer, Shut) as why:
            if name == "checks" or (name == "anchors" and "all" not in silent):
                raise Partial(b"some", "1 of 6 questions had no answer") from why
            raise

    def tail(c: Context) -> bytes:
        shown.append(sorted(c.read_chunks("track")))
        ended.append(c.settled)
        return b""

    steps = [
        Step("anchors", 1, (), True, lambda c: request(c, "anchors"), lane="astra"),
        Step("log", 1, (), True, lambda c: request(c, "log"), lane="astra"),
        step([], name="track", needs=("anchors",)),
        whole("game", ("track", "log"), tail),
        Step("checks", 1, ("game",), False, lambda c: request(c, "checks"), lane="astra"),
    ]
    assert run_game(game, steps, ctx, noop)
    assert shown and shown[-1] == [0, 1, 2, 3]
    silent.add("all")
    for start in (ctx, replace(ctx, gate=waiting.Gate()), replace(ctx, gate=waiting.Gate())):
        for _ in range(3):
            assert run_game(game, steps, start, noop)
            time.sleep(0.1)
    silent.clear()
    finish(game, steps, ctx)
    assert all(set(a) <= set(b) for a, b in itertools.pairwise(shown))
    assert all(a <= b for a, b in itertools.pairwise(ended))
    assert shown[-1] == [0, 1, 2, 3, 4]


def test_a_shown_chunk_that_fails_later_does_not_hold_back_the_rest(
    game: int, ctx: Context, quick: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "FIRST_PLAYS", 9)  # only when nothing else is left
    silent, broken = {("anchors", 0), ("log", 3), ("log", 4)}, False
    shown: list[list[int]] = []

    def request(c: Context) -> bytes:
        try:
            return ask(c, lambda: None if (c.step, c.chunk) in silent else b"all")
        except NoAnswer as why:
            if c.step == "anchors":
                raise Partial(b"some", "1 of 6 questions had no answer") from why
            raise

    def track(c: Context) -> bytes:
        if broken and c.chunk == 0:
            raise RuntimeError("bad chunk")
        return b""

    def tail(c: Context) -> bytes:
        shown.append(sorted(c.read_chunks("track")))
        return b""

    steps = [
        Step("anchors", 1, (), True, request, lane="astra"),
        Step("log", 1, (), True, request, lane="astra"),
        Step("track", 1, ("anchors",), True, track),
        whole("replay", ("track", "log"), tail),
    ]
    assert run_game(game, steps, ctx, noop)
    assert shown == [[0, 1, 2]]
    broken = True
    silent.remove(("anchors", 0))
    silent.remove(("log", 3))
    assert run_game(game, steps, ctx, noop)  # a question is still open: what is shown stays
    assert shown == [[0, 1, 2]] and states(ctx, "track")[0] == "failed"
    silent.clear()
    finish(game, steps, ctx)
    assert shown[1:] == [[1, 2, 3, 4]]
    page = create_app(ctx.store, ctx.db, team_id=1)
    seen = TestClient(page, base_url="http://127.0.0.1:8000").get(f"/api/games/{game}").json()
    assert (seen["state"], seen["failed"]) == ("ready", [[0.0, 30.0]])
    broken = False
    finish(game, steps, ctx)
    assert shown[2:] == [[0, 1, 2, 3, 4]]


def test_a_stop_right_after_the_replays_does_not_forget_them(game: int, ctx: Context) -> None:
    shown: list[list[int]] = []
    stop = True

    def log(c: Context) -> bytes:
        return ask(c, lambda: None if c.chunk == 0 and not stop else b"")

    def tail(c: Context) -> bytes:
        shown.append(sorted(c.read_chunks("log")))
        if stop:
            raise KeyboardInterrupt
        return b""

    def steps(version: int) -> list[Step]:
        log_ = Step("log", version, (), True, log, lane="astra")
        return [log_, whole("replay", ("log",), tail)]

    with pytest.raises(KeyboardInterrupt):
        run_game(game, steps(1), ctx, noop)
    stop = False
    assert run_game(game, steps(2), ctx, noop)
    assert all(set(a) <= set(b) for a, b in itertools.pairwise(shown))


def test_a_range_that_shows_nothing_new_says_why(game: int, ctx: Context) -> None:
    told: list[tuple[str, int | None, str]] = []
    shown: list[int] = []

    def steps(version: int) -> list[Step]:
        def tail(c: Context) -> bytes:
            shown.append(len(c.read_chunks("detect")))
            return b""

        return [step([], version=version), whole("replay", ("detect",), tail)]

    run_game(game, steps(1), ctx, noop)
    before = len(shown)
    run_game(game, steps(2), ctx, lambda *a: told.append(a), span=(0.0, 60.0))
    assert len(shown) == before
    (line,) = [state for name, _, state in told if name == "replay"]
    assert "outside this range" in line and "\n" not in line
    told.clear()
    run_game(game, steps(2), ctx, lambda *a: told.append(a))
    assert [state for name, _, state in told if name == "replay"][-1] == "done"


class Word(BaseModel):
    text: str


class MoodyAstra:
    """Answers, stays silent or refuses at random, until it is `calm`."""

    def __init__(self, seed: int) -> None:
        self.random, self.lock, self.calm = random.Random(seed), threading.Lock(), False
        self.never: dict[str, bool] = {}  # questions that get no answer before it is calm
        self.answers: Counter[str] = Counter()
        self.broken: set[int] = set()  # chunks that fail in this pass
        self.wrong = False  # plays went that had to stay

    def ask(self, prompt: str, images: list[Path], schema: type[BaseModel]) -> BaseModel | None:
        about = re.findall(r"<(.+?)>", prompt)
        with self.lock:
            never = [self.never.setdefault(one, self.random.random() < 0.15) for one in about]
            mood = 0.0 if self.calm else self.random.random()
            if mood > 0.9:
                raise PlanLimit("used up", self.random.choice([None, datetime.now(UTC)]))
            if mood > 0.85:
                raise SignedOut("sign in")
            if mood > 0.6 or (any(never) and not self.calm):
                return None
            self.answers.update(about)
        if schema is Word:
            return Word(text=about[0])
        facts = {"shooter": "A", "made": True, "value": 2, "passer": None, "sure": True}
        return schema.model_validate({"events": [{"event": i, **facts} for i in range(len(about))]})


def moody_steps(moody: MoodyAstra, shown: list[tuple[set[str], set[str], str]]) -> list[Step]:
    def words(c: Context, count: int) -> bytes:
        answers = astra.ask(c, [(f"<{c.step} {c.chunk} {i}>", []) for i in range(count)], Word)
        text = json.dumps([answer and answer.text for answer in answers]).encode()
        return astra.whole(text, answers.count(None), count)

    def second_looks(c: Context) -> bytes:
        events = [f"<look {chunk} {i}>" for chunk in json.loads(c.read("game")) for i in range(2)]
        found = checks._look(c, [(event, []) for event in events])
        result = json.dumps([event for i, event in enumerate(events) if i in found]).encode()
        if len(found) < len(events):
            raise Partial(result, "events without an answer")
        return result

    def game_(c: Context) -> bytes:
        both = c.read_chunks("track"), c.read_chunks("log")
        return json.dumps({n: [part[n].decode() for part in both] for n in both[0]}).encode()

    def replay(c: Context) -> bytes:
        plays, settled = json.loads(c.read("game")), json.loads(c.read("checks"))
        lost = shown[-1][0] - set(plays) if shown else set()
        if lost:  # only what failed, and only when there is nothing left to do
            with Session(c.db) as session:
                runs = session.scalars(select(Run).where(Run.game_id == c.game_id)).all()
            chunks = [run for run in runs if run.chunk >= 0]
            busy = [run for run in chunks if run.state in ("running", "waiting")]
            still_open = [run for run in chunks if run.state == "done" and run.error]
            failed = {str(run.chunk) for run in chunks if run.state == "failed"}
            moody.wrong |= bool(busy or still_open or lost - failed)
        shown.append((set(plays), set(settled), json.dumps([plays, settled])))
        return b""

    def track(c: Context) -> bytes:
        if c.chunk in moody.broken:
            raise RuntimeError("bad chunk")
        return c.read("anchors")

    return [
        Step("plays", 1, (), False, lambda c: words(c, 1), lane="astra"),
        step([], needs=("plays",)),
        Step("anchors", 1, ("detect",), True, lambda c: words(c, 3), lane="astra"),
        Step("log", 1, ("detect",), True, lambda c: words(c, 1), lane="astra"),
        Step("track", 1, ("anchors",), True, track),
        whole("game", ("track", "log"), game_),
        Step("checks", 1, ("game",), False, second_looks, lane="astra"),
        whole("replay", ("game", "checks"), replay),
    ]


@pytest.mark.parametrize("part", range(4))
def test_whatever_astra_does_nothing_shown_is_lost_or_asked_twice(
    ctx: Context, monkeypatch: pytest.MonkeyPatch, part: int
) -> None:
    ctx.store.put("videos/a.mp4", b"made-up video")
    for name in ("OUTAGE_WAIT", "PLAN_WAIT", "SOON"):
        monkeypatch.setattr(waiting, name, timedelta(seconds=0.003))
    monkeypatch.setattr(runner, "FIRST_PLAYS", 1)
    monkeypatch.setattr(runner, "MORE_PLAYS", 1)

    def play(seed: int, passes: int) -> list[tuple[set[str], set[str], str]]:
        moody, shown = MoodyAstra(seed), []
        monkeypatch.setattr(astra.codex, "ask", moody.ask)
        game = add_game(ctx.db, start_s=0.0, duration_s=120.0)
        steps, now = moody_steps(moody, shown), replace(ctx, gate=waiting.Gate())
        for _ in range(passes):
            moody.broken = {chunk for chunk in range(4) if moody.random.random() < 0.2}
            run_game(game, steps, now, noop)
            if moody.random.random() < 0.3:  # stopped, and started again
                now = replace(ctx, gate=waiting.Gate())
            time.sleep(moody.random.choice([0, 0.004]))
        moody.calm, moody.broken = True, set()
        finish(game, steps, now)
        assert set(moody.answers.values()) == {1} and not moody.wrong, seed
        for before, after in itertools.pairwise(shown):
            lost = before[0] - after[0]
            assert {event.split()[1] for event in before[1] - after[1]} <= lost, seed
        with Session(ctx.db) as session:
            failed = select(Run.error).where(Run.game_id == game, Run.state == "failed")
            assert not session.scalars(failed).all()
        return shown

    whole_game = play(-1, 0)[-1]
    assert len(whole_game[0]) == 4 and len(whole_game[1]) == 8
    for seed in range(part * 50, part * 50 + 50):
        assert play(seed, 1 + seed % 6)[-1] == whole_game, seed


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


def test_a_step_nobody_needs_holds_nothing_back(game: int, ctx: Context) -> None:
    seen: list[list[int]] = []

    def steps(version: int) -> list[Step]:
        def tail(c: Context) -> bytes:
            seen.append(sorted(c.read_chunks("detect")))
            return b""

        return [step([]), Step("game", version, ("detect",), False, tail)]

    run_game(game, steps(1), ctx, noop)
    seen.clear()
    # Added later, and run on the first chunk only: the others are as finished as before.
    extra = step([], name="quick", needs=("detect",))
    run_game(game, [*steps(2), extra], ctx, noop, span=(0.0, 30.0))
    assert seen == [[0, 1, 2, 3, 4]]
    assert states(ctx, "quick") == {0: "done"}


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
