"""Runs a game's steps in 30-second chunks, keeping every result so a restart carries on.

A result is reused when its input hash matches: the step's name and version, the video, the chunk
and the hashes of what it needs. A chunked step needs the same chunk of a chunked step; a
whole-game step needs all of its chunks.

Work goes on in lanes side by side, so that nothing on this computer waits for Astra's answers.
Whole-game steps that need chunks run on the chunks that are finished: early on, now and then, and
at the end. That is how the first plays show up while the rest is still being worked on.

A chunk that fails three times is skipped by the chunked steps that need it, whole-game steps run
on the chunks that exist, and the game finishes. The next run tries it again. A used-up plan, a
missing sign-in or no answer to anything is not a failure: what asks Astra waits, and the rest goes
on. When nothing else is left, whole-game steps show what is finished. When Astra still answers
nothing after some waits, the game steps aside for another (`Unanswered`).
"""

import hashlib
import json
import math
import queue
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from film.models.codex import NoAnswer, PlanLimit, SignedOut
from film.pipeline.db import Game, Run, save_events
from film.pipeline.store import Store
from film.pipeline.waiting import Refusal, Task, Waiting
from film.vision.video import probe

CHUNK_S = 30.0
OVERLAP_S = 2.0
TRIES = 3
WHOLE = -1  # the "chunk" of a whole-game step
FIRST_PLAYS, MORE_PLAYS = 3, 20  # finished chunks before whole-game steps run, and run again

Lane = Literal["local", "detect", "copy", "astra"]
# How many steps each lane works on at once. Detection cannot share the graphics card with itself.
LANES: dict[Lane, int] = {"local": 1, "detect": 1, "copy": 1, "astra": 4}


@dataclass(frozen=True)
class Context:
    """What a step is told. The caller gives store and db; run_game fills in the rest."""

    store: Store
    db: Engine
    game_id: int = 0
    team_id: int = 0
    video: Path = Path()
    chunk: int | None = None  # None for a whole-game step
    start_s: float = 0.0  # what to process, in video time, overlap included
    end_s: float = 0.0
    own_s: tuple[float, float] = (-math.inf, math.inf)  # events here are this run's to save
    inputs: dict[str, dict[int, str]] = field(default_factory=dict)  # step -> chunk -> key
    # For a whole-game step, the chunks that are finished. One without a result failed.
    settled: frozenset[int] = frozenset()
    answered: threading.Event = field(default_factory=threading.Event)  # set by every answer
    careful: bool = False  # Astra may be out of reach: ask one question, then the rest
    shut: bool = False  # Astra cannot be asked now: use the answers there are

    def read(self, step: str, chunk: int | None = None) -> bytes:
        """A needed step's result: the whole-game one, or the one for this chunk or the given one."""
        keys = self.inputs[step]
        wanted = self.chunk if chunk is None else chunk
        return self.store.get(keys[WHOLE if WHOLE in keys or wanted is None else wanted])

    def read_chunks(self, step: str) -> dict[int, bytes]:
        """Every chunk of a needed step that exists, for a whole-game step."""
        return {chunk: self.store.get(key) for chunk, key in self.inputs[step].items()}

    def save_events(self, rows: list[dict[str, Any]]) -> None:
        """Replace this chunk's (or the game's) events. The owner's fixes stay on top."""
        with Session(self.db) as session, session.begin():
            save_events(session, self.game_id, self.team_id, rows, *self.own_s)


@dataclass
class Step:
    name: str
    version: int
    needs: tuple[str, ...]
    chunked: bool
    run: Callable[[Context], bytes]
    lane: Lane = "local"
    # Database rows it reads, as JSON, so that a change to them runs it again.
    also: Callable[[Context], Any] | None = None
    # Needs of which it uses only what `also` gives. Other changes to them do not run it again.
    partly: tuple[str, ...] = ()


class Partial(Exception):
    """Raised by a step with its result when some of its questions had no answer. It is tried
    again, then the result is used, and the next start asks for the rest."""

    def __init__(self, result: bytes, why: str, again: bool = True) -> None:
        super().__init__(why)
        self.result, self.again = result, again


class Unanswered(Exception):
    """Astra has answered nothing for some time, and there is nothing else to do. Run the game
    again later, giving back `refused`, which says how often each had no answer."""

    def __init__(self, refused: dict[Task, int]) -> None:
        names = (step if chunk == WHOLE else f"{step} chunk {chunk}" for step, chunk in refused)
        super().__init__(f"Astra gives no answer to: {', '.join(names)}")
        self.refused = refused


Progress = Callable[[str, int | None, str], None]  # step, chunk, done/failed/skipped/waiting


def run_game(
    game_id: int,
    steps: list[Step],
    ctx: Context,
    on_progress: Progress,
    span: tuple[float, float] | None = None,
    refused: dict[Task, int] | None = None,
) -> None:
    """Steps must be listed after everything they need. With a span, in video time, only the
    chunks that touch it are worked on; whole-game steps also use what other chunks have saved.
    `refused` is from the Unanswered of the time before: then one question is tried first."""
    seen: set[str] = set()
    for step in steps:
        if step.name in seen or not set(step.needs) <= seen:
            raise ValueError(f"Step {step.name!r} is repeated or listed before what it needs")
        seen.add(step.name)
    _Job(game_id, steps, ctx, on_progress, span, refused or {}).run()


@dataclass
class _Work:
    step: Step
    chunk: int
    ctx: Context
    digest: str
    key: str


class _Job:
    """Only the thread that calls `run` changes anything here. Steps run in threads of their own
    and hand their outcome back through `results`."""

    def __init__(
        self,
        game_id: int,
        steps: list[Step],
        ctx: Context,
        on_progress: Progress,
        span: tuple[float, float] | None,
        refused: dict[Task, int],
    ):
        self.on_progress = on_progress
        self.steps = {step.name: step for step in steps}
        self.late: list[str] = []  # whole-game steps that need chunks, directly or not
        for step in steps:
            if any(self.steps[name].chunked or name in self.late for name in step.needs):
                if not step.chunked:
                    self.late.append(step.name)
                elif set(step.needs) & set(self.late):
                    raise ValueError(f"Step {step.name!r} would need the whole game first")
        with Session(ctx.db) as session, session.begin():
            game = session.get_one(Game, game_id)
            path = ctx.store.path(game.video)
            if game.start_s is None or game.duration_s is None:
                video = probe(path)
                game.start_s, game.duration_s = video.start_s, video.duration_s
            self.start_s, self.duration_s = game.start_s, game.duration_s
            self.ctx = replace(ctx, game_id=game_id, team_id=game.team_id, video=path)
            self.video = _fingerprint(ctx.store, game.video)
        self.chunks = range(math.ceil(self.duration_s / CHUNK_S - 1e-9))
        starts = {chunk: self.start_s + chunk * CHUNK_S for chunk in self.chunks}
        low, high = span or (-math.inf, math.inf)
        self.wanted = {c for c, start in starts.items() if start < high and start + CHUNK_S > low}
        self.hashes: dict[Task, str] = {}
        self.keys: dict[Task, str] = {}  # results that exist
        # done, failed or skipped, or absent for a chunk outside the span with nothing saved
        self.state: dict[Task, str] = {}
        self.finished: list[int] = []  # the chunks whole-game steps are to use
        self.settled: list[int] = []  # and those with what they need not wait for
        self.ready: dict[Task, _Work] = {}
        self.busy: Counter[Lane] = Counter()
        self.results: queue.SimpleQueue[tuple[_Work, str | BaseException]] = queue.SimpleQueue()
        self.order: dict[Task, int] = {}  # the place of each task in the list of work
        self.astra = Waiting(self.ctx.answered, refused)
        self.shut = False  # whole-game steps are to do without Astra
        self.looks_next = self.looks_first()  # what else was refused waits for second looks
        # What the last replays were made from. Without one of them its plays would go away again.
        self.shown_key = f"games/{game_id}/shown.json"
        there = ctx.store.exists(self.shown_key)
        self.shown = set(json.loads(ctx.store.get(self.shown_key))) if there else set()

    def run(self) -> None:
        chunked = [name for name, step in self.steps.items() if step.chunked]
        early = [n for n, step in self.steps.items() if not step.chunked and n not in self.late]
        # A chunk at a time, so that the first possessions are finished first.
        todo = [(name, WHOLE) for name in early] + [(n, c) for c in self.chunks for n in chunked]
        late = [(name, WHOLE) for name in self.late]
        self.order = {task: i for i, task in enumerate([*late, *todo])}
        ran: tuple[list[int], bool] | None = None  # whole-game steps: on what, and if shut
        next_plays = FIRST_PLAYS
        while True:
            todo = [task for task in sorted(todo, key=self.place) if not self.start(task)]
            before, self.looks_next = self.looks_next, self.looks_first()
            if before and not self.looks_next:
                continue  # what waited for them may start
            working = self.busy.total() > 0
            stuck = bool(todo or self.owed()) and not working  # all that is left has to wait
            finished, settled = self.done(chunked, stuck)
            shut = stuck and not (self.looks_next and self.astra.may_ask())
            if stuck and not shut:
                go = True
            elif stuck:
                new = self.used(finished) - self.shown
                go = bool(new) and self.shown <= set(finished) and ran != (finished, True)
            elif any(task in todo or task in self.ready for task in late):
                go = False
            elif todo or working:
                go = len(finished) >= next_plays and self.shown <= set(finished)
            else:
                go = ran is None or finished != ran[0]
            if late and go:
                self.finished, self.settled, self.shut = finished, settled, shut
                ran = finished, shut
                next_plays = len(finished) + MORE_PLAYS
                for task in late:
                    self.state.pop(task, None)
                    self.ready.pop(task, None)
                todo = [task for task in todo if task not in late] + late
            elif stuck and self.astra.given_up():
                raise Unanswered({task: self.astra.held[task] for task in self.astra.silent()})
            elif stuck or working:
                self.wait(todo)
            else:
                return

    def place(self, task: Task) -> tuple[bool, int]:
        """While nothing is answered, what was refused last goes last: it may be the question."""
        silent = self.astra.silent() if self.astra.quiet else []
        if task in silent:
            return True, silent.index(task)
        return False, self.order[task]

    def owed(self) -> Task | None:
        """The whole-game step that still lacks answers. What it has is shown meanwhile."""
        return next((task for task in self.astra.held if task[0] in self.late), None)

    def looks_first(self) -> bool:
        """Whether that step goes before the other refused ones. Not while there is new work, and
        while nothing is answered they take turns."""
        owed = self.owed()
        turn = not (self.astra.quiet and owed in self.astra.silent()[1:])
        return owed is not None and turn and not self.new_work()

    def new_work(self) -> bool:
        """Chunks at work or free to be, other than what was refused and what needs that."""
        return any(t not in self.astra.held and t[0] not in self.late for t in self.ready)

    def done(self, chunked: list[str], gaps: bool) -> tuple[list[int], list[int]]:
        """The finished chunks, and those with the ones that are taken as missing. Without gaps,
        up to the first one still to come: one after that could show a possession that began
        before it. Chunks outside the span are not to come."""
        finished, settled = [], []
        for chunk in self.chunks:
            states = [self.state.get((name, chunk)) for name in chunked]
            if None in states and not gaps:
                break
            if "absent" not in states:
                settled.append(chunk)
                if None not in states:
                    finished.append(chunk)
        return finished, settled

    def used(self, finished: list[int]) -> set[int]:
        """The chunks among these that whole-game steps have something from."""
        needs = {name for late in self.late for name in self.steps[late].needs}
        return {chunk for chunk in finished if any((name, chunk) in self.keys for name in needs)}

    def start(self, task: Task) -> bool:
        """Settle a task that needs no work, or start it if it can go now. False: not yet."""
        name, chunk = task
        step = self.steps[name]
        if task not in self.ready:
            for need in step.needs:
                if self.steps[need].chunked and not step.chunked:
                    continue  # it uses the chunks that are finished
                if (need, chunk if self.steps[need].chunked else WHOLE) not in self.state:
                    return False
            work = self.look(step, chunk)
            if work is None:
                return True
            self.ready[task] = work
        shut = self.shut and name in self.late
        asks = (step.lane == "astra" or task in self.astra.held) and not shut
        if asks and not self.astra.may_ask():
            return False
        first = self.looks_next or self.shut
        if first and task in self.astra.held and name not in self.late:
            return False
        if self.busy[step.lane] >= LANES[step.lane]:
            return False
        self.busy[step.lane] += 1
        if asks:
            self.astra.asking.add(task)
        work = self.ready[task]
        work.ctx = replace(work.ctx, careful=self.astra.quiet and not shut, shut=shut)
        # Daemons: a stop must not wait minutes for what is in hand. It is redone.
        threading.Thread(target=self.work, args=(work,), name=f"film-{name}", daemon=True).start()
        return True

    def work(self, work: _Work) -> None:
        outcome: str | BaseException
        try:
            outcome = self.attempt(work)
        except BaseException as problem:  # noqa: BLE001 (handed to the thread that runs the game)
            outcome = problem
        self.results.put((work, outcome))

    def wait(self, todo: list[Task]) -> None:
        """Until something finishes or Astra may be asked again."""
        while True:
            # Never long: on Windows Ctrl-C waits for this, and a computer that slept does not
            # count the time.
            try:
                work, outcome = self.results.get(timeout=1.0)
                break
            except queue.Empty:
                if self.astra.over():
                    return
        self.astra.over()
        task = work.step.name, work.chunk
        self.busy[work.step.lane] -= 1
        self.astra.asking.discard(task)
        if isinstance(outcome, NoAnswer) and self.astra.at_fault(task):
            self.record(work, "failed", error="".join(traceback.format_exception(outcome)))
            self.settle(work, "failed")
        elif isinstance(outcome, Refusal):
            self.astra.refuse(task, outcome)
            todo.append(task)
            self.tell(task, "waiting")
        elif isinstance(outcome, BaseException):
            raise outcome
        else:
            self.settle(work, outcome)
            if outcome == "partial" and task[0] in self.late:
                self.missing(work)

    def missing(self, work: _Work) -> None:
        """A whole-game step lacks answers. They are asked for after a wait, unless new work brings
        a run of its own, or others get answers and these do not."""
        task = work.step.name, work.chunk
        if work.ctx.shut:
            self.astra.held.setdefault(task, 0)
        elif self.astra.at_fault(task):
            self.astra.held.pop(task)
        elif not self.astra.asking and not self.new_work():
            self.astra.refuse(task, NoAnswer(work.step.name))

    def settle(self, work: _Work, state: str) -> None:
        task = work.step.name, work.chunk
        self.ready.pop(task, None)
        if state != "partial" or work.step.name not in self.late:
            self.astra.held.pop(task, None)
        if state == "partial":
            # Its hash is of what there is, so that what needs it runs again when more comes.
            some = work.digest.encode() + self.ctx.store.get(work.key)
            self.hashes[task] = hashlib.sha256(some).hexdigest()[:32]
            state = "done"
        self.state[task] = state
        if self.late and task == (self.late[-1], WHOLE):
            self.shut = False
            if state == "done":
                self.shown = self.used(self.finished)
                self.ctx.store.put(self.shown_key, json.dumps(sorted(self.shown)).encode())
        if state == "done":
            self.keys[task] = work.key
        else:
            self.keys.pop(task, None)
        if state != "absent":
            self.tell(task, state)

    def tell(self, task: Task, state: str) -> None:
        name, chunk = task
        self.on_progress(name, None if chunk == WHOLE else chunk, state)

    def look(self, step: Step, chunk: int) -> _Work | None:
        """What there is to do, or None when the task is settled already."""
        inputs: dict[str, dict[int, str]] = {}
        hashes: list[list[str | None]] = []
        for name in step.needs:
            wanted = [chunk] if step.chunked and self.steps[name].chunked else [WHOLE]
            if self.steps[name].chunked and not step.chunked:
                wanted = list(self.chunks)
            there = {c for c in wanted if (name, c) in self.keys}
            if not step.chunked and self.steps[name].chunked:
                there &= set(self.finished)
            inputs[name] = {c: self.keys[name, c] for c in wanted if c in there}
            # When a missing chunk turns up, or turns out to have failed, they run again.
            gone = {c: "failed" if c in self.settled else None for c in wanted}
            if name not in step.partly:
                hashes.append([self.hashes[name, c] if c in there else gone[c] for c in wanted])
        blocked = [name for name in step.needs if not inputs[name]]

        number = None if chunk == WHOLE else chunk
        ctx = self.context(number, inputs)
        parts = [step.name, step.version, self.video, chunk, hashes]
        if step.also and not blocked:
            parts.append(step.also(ctx))
        digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
        self.hashes[step.name, chunk] = digest
        part = "all" if number is None else number
        # ponytail: the results of earlier whole-game runs stay, about ten a game. Delete them
        # when disk space matters.
        key = f"games/{self.ctx.game_id}/{step.name}/v{step.version}/{digest}/{part}.bin"
        work = _Work(step, chunk, ctx, digest, key)

        outside = chunk != WHOLE and chunk not in self.wanted
        saved = (
            self.saved(step, chunk, digest) if not blocked and self.ctx.store.exists(key) else None
        )
        if saved == "done" or (saved == "partial" and outside):
            self.settle(work, saved)
        elif outside:
            self.settle(work, "absent")
        elif blocked:
            self.record(work, "skipped", error=f"needs {', '.join(blocked)}")
            self.settle(work, "skipped")
        else:
            return work
        return None

    def attempt(self, work: _Work) -> str:
        # Marked first: if the PC stops now, the chunk is left unfinished and is redone.
        self.record(work, "running")
        began = time.monotonic()
        state, error = "failed", None
        for _ in range(TRIES):
            again = False
            try:
                try:
                    result, state, error = work.step.run(work.ctx), "done", None
                except Partial as some:
                    result, state, error = some.result, "partial", str(some)
                    again = some.again
                self.ctx.store.put(work.key, result)
            except (PlanLimit, SignedOut, NoAnswer) as problem:
                self.record(work, "waiting", error=str(problem))
                raise
            except Exception:  # noqa: BLE001 (any step error; not Ctrl-C)
                state, error, again = "failed", traceback.format_exc(), True
            if not again:
                break
        # What has a result is done for everybody else; the error says that some is missing.
        done = "failed" if state == "failed" else "done"
        self.record(work, done, time.monotonic() - began, error)
        return state

    def context(self, chunk: int | None, inputs: dict[str, dict[int, str]]) -> Context:
        end = self.start_s + self.duration_s
        if chunk is None:
            return replace(
                self.ctx,
                start_s=self.start_s,
                end_s=end,
                inputs=inputs,
                settled=frozenset(self.settled),
            )
        start = self.start_s + chunk * CHUNK_S
        # The overlap belongs to the next chunk, so nothing is logged twice.
        own = (
            start if chunk > 0 else -math.inf,
            start + CHUNK_S if chunk < len(self.chunks) - 1 else math.inf,
        )
        return replace(
            self.ctx,
            chunk=chunk,
            start_s=start,
            end_s=min(start + CHUNK_S + OVERLAP_S, end),
            own_s=own,
            inputs=inputs,
        )

    def row(self, session: Session, step: Step, chunk: int) -> Run | None:
        return session.scalars(
            select(Run).where(
                Run.game_id == self.ctx.game_id, Run.step == step.name, Run.chunk == chunk
            )
        ).one_or_none()

    def saved(self, step: Step, chunk: int, digest: str) -> str | None:
        """done, partial, or None when it has to run."""
        with Session(self.ctx.db) as session:
            run = self.row(session, step, chunk)
            if run is None or run.state != "done" or run.input_hash != digest:
                return None
            return "partial" if run.error else "done"

    def record(
        self, work: _Work, state: str, seconds: float | None = None, error: str | None = None
    ) -> None:
        step, chunk = work.step, work.chunk
        with Session(self.ctx.db) as session, session.begin():
            run = self.row(session, step, chunk)
            if run is None:
                run = Run(
                    team_id=self.ctx.team_id,
                    game_id=self.ctx.game_id,
                    step=step.name,
                    chunk=chunk,
                )
                session.add(run)
            run.version, run.input_hash, run.state = step.version, work.digest, state
            run.seconds, run.error = seconds, error


def _fingerprint(store: Store, key: str) -> str:
    """Which video this is, without reading all of a multi-gigabyte file on every start."""
    # ponytail: size plus first and last MiB; store a full hash at upload if that ever collides.
    with store.path(key).open("rb") as file:
        head = file.read(1 << 20)
        size = file.seek(0, 2)
        file.seek(max(0, size - (1 << 20)))
        return hashlib.sha256(f"{size}:".encode() + head + file.read()).hexdigest()
