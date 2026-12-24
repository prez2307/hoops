"""Runs a game's steps in 30-second chunks, keeping every result so a restart carries on.

A result is reused when its input hash matches: the step's name and version, the video, the chunk
and the hashes of what it needs. A chunked step needs the same chunk of a chunked step; a
whole-game step needs all of its chunks.

A chunk that fails three times is skipped by the chunked steps that need it, whole-game steps run
on the chunks that exist, and the game finishes. The next run tries it again.
"""

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from film.pipeline.db import Game, Run, save_events
from film.pipeline.store import Store
from film.vision.video import probe

CHUNK_S = 30.0
OVERLAP_S = 2.0
TRIES = 3
WHOLE = -1  # the "chunk" of a whole-game step


@dataclass(frozen=True)
class Context:
    """What a step is told. The caller gives store and db; run_game fills in the rest."""

    store: Store
    db: Engine
    game_id: int = 0
    team_id: int = 0
    chunk: int | None = None  # None for a whole-game step
    start_s: float = 0.0  # what to process, in video time, overlap included
    end_s: float = 0.0
    own_s: tuple[float, float] = (-math.inf, math.inf)  # events here are this run's to save
    inputs: dict[str, dict[int, str]] = field(default_factory=dict)  # step -> chunk -> key

    def read(self, step: str) -> bytes:
        """A needed step's result: the whole-game one, or the one for this chunk."""
        keys = self.inputs[step]
        return self.store.get(keys[WHOLE if WHOLE in keys or self.chunk is None else self.chunk])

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


Progress = Callable[[str, int | None, str], None]  # step, chunk, done / failed / skipped


def run_game(game_id: int, steps: list[Step], ctx: Context, on_progress: Progress) -> None:
    """Steps must be listed after everything they need."""
    seen: set[str] = set()
    for step in steps:
        if step.name in seen or not set(step.needs) <= seen:
            raise ValueError(f"Step {step.name!r} is repeated or listed before what it needs")
        seen.add(step.name)
    _Job(game_id, steps, ctx, on_progress).run(steps)


class _Job:
    def __init__(self, game_id: int, steps: list[Step], ctx: Context, on_progress: Progress):
        self.on_progress = on_progress
        self.steps = {step.name: step for step in steps}
        with Session(ctx.db) as session, session.begin():
            game = session.get_one(Game, game_id)
            if game.start_s is None or game.duration_s is None:
                video = probe(ctx.store.path(game.video))
                game.start_s, game.duration_s = video.start_s, video.duration_s
            self.start_s, self.duration_s = game.start_s, game.duration_s
            self.ctx = replace(ctx, game_id=game_id, team_id=game.team_id)
            self.video = _fingerprint(ctx.store, game.video)
        self.chunks = math.ceil(self.duration_s / CHUNK_S - 1e-9)
        self.hashes: dict[tuple[str, int], str] = {}
        self.results: dict[str, dict[int, str]] = {step.name: {} for step in steps}

    def run(self, pending: list[Step]) -> None:
        done: set[str] = set()
        while pending:
            now = [s for s in pending if not s.chunked and set(s.needs) <= done]
            if now:
                for step in now:
                    self.one(step, WHOLE)
            else:
                # Every chunked step that can go now, taken a chunk at a time so that the
                # first possessions are finished first.
                ready = set(done)
                for step in pending:
                    if step.chunked and set(step.needs) <= ready:
                        now.append(step)
                        ready.add(step.name)
                for chunk in range(self.chunks):
                    for step in now:
                        self.one(step, chunk)
            done |= {s.name for s in now}
            pending = [s for s in pending if s.name not in done]

    def one(self, step: Step, chunk: int) -> None:
        inputs: dict[str, dict[int, str]] = {}
        hashes: list[list[str | None]] = []
        blocked = []
        for name in step.needs:
            results = self.results[name]
            if not self.steps[name].chunked:
                wanted = [WHOLE]
            elif step.chunked:
                wanted = [chunk]
            else:
                wanted = list(range(self.chunks))
            inputs[name] = {c: results[c] for c in wanted if c in results}
            # None for a missing chunk: when it turns up, whole-game steps run again.
            hashes.append([self.hashes[name, c] if c in results else None for c in wanted])
            if (step.chunked or not self.steps[name].chunked) and not inputs[name]:
                blocked.append(name)

        parts = [step.name, step.version, self.video, chunk, hashes]
        digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]
        self.hashes[step.name, chunk] = digest
        number = None if chunk == WHOLE else chunk
        part = "all" if number is None else number
        key = f"games/{self.ctx.game_id}/{step.name}/v{step.version}/{digest}/{part}.bin"

        if blocked:
            state = "skipped"
            self.record(step, chunk, digest, state, error=f"needs {', '.join(blocked)}")
        elif self.saved(step, chunk, digest) and self.ctx.store.exists(key):
            state = "done"
        else:
            state = self.attempt(step, self.context(number, inputs), chunk, digest, key)
        if state == "done":
            self.results[step.name][chunk] = key
        self.on_progress(step.name, number, state)

    def attempt(self, step: Step, ctx: Context, chunk: int, digest: str, key: str) -> str:
        # Marked first: if the PC stops now, the chunk is left unfinished and is redone.
        self.record(step, chunk, digest, "running")
        began = time.monotonic()
        error = None
        for _ in range(TRIES):
            try:
                self.ctx.store.put(key, step.run(ctx))
                error = None
                break
            except Exception as problem:  # noqa: BLE001 (any step error; not Ctrl-C)
                error = f"{type(problem).__name__}: {problem}"
        state = "failed" if error else "done"
        self.record(step, chunk, digest, state, time.monotonic() - began, error)
        return state

    def context(self, chunk: int | None, inputs: dict[str, dict[int, str]]) -> Context:
        end = self.start_s + self.duration_s
        if chunk is None:
            return replace(self.ctx, start_s=self.start_s, end_s=end, inputs=inputs)
        start = self.start_s + chunk * CHUNK_S
        # The overlap belongs to the next chunk, so nothing is logged twice.
        own = (
            start if chunk > 0 else -math.inf,
            start + CHUNK_S if chunk < self.chunks - 1 else math.inf,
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

    def saved(self, step: Step, chunk: int, digest: str) -> bool:
        with Session(self.ctx.db) as session:
            run = self.row(session, step, chunk)
            return run is not None and run.state == "done" and run.input_hash == digest

    def record(
        self,
        step: Step,
        chunk: int,
        digest: str,
        state: str,
        seconds: float | None = None,
        error: str | None = None,
    ) -> None:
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
            run.version, run.input_hash, run.state = step.version, digest, state
            run.seconds, run.error = seconds, error


def _fingerprint(store: Store, key: str) -> str:
    """Which video this is, without reading all of a multi-gigabyte file on every start."""
    # ponytail: size plus first and last MiB; store a full hash at upload if that ever collides.
    with store.path(key).open("rb") as file:
        head = file.read(1 << 20)
        size = file.seek(0, 2)
        file.seek(max(0, size - (1 << 20)))
        return hashlib.sha256(f"{size}:".encode() + head + file.read()).hexdigest()
