"""Asking Astra through the `codex` program, signed in with ChatGPT.

This is the only way the product talks to Astra, and it must never spend API money: keys and
other addresses are taken out of the environment, the owner's config file is not loaded, and
nothing is asked unless Codex says it is signed in with ChatGPT.
"""

import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ValidationError

MODEL = "gpt-6.3-astra"  # named every time: the owner's default is another model
TIMEOUT_S = 180.0
LOGIN_TIMEOUT_S = 60.0  # `login status` asks no model, but a slow PC takes a while
MOST_AT_ONCE = 8
CLIMB_AFTER = 10  # successes since the last pushback before the limit doubles
MOST_PUSHBACKS = 3  # waits on a busy service before handing the wait to the job runner
BACKOFF_S = 5.0  # first wait after a pushback; doubles each time

# What Codex prints on its error stream, matched only when it failed. Everything above a
# "guessed" line was copied from the codex 0.178.0 program; what is below it was not found there.
PLAN_LIMIT = re.compile(
    r"hit your usage limit|usage limit reached|reached your usage limit|out of credits"
    r"|hit your spend cap|reached your spend limit|reached its spend limit"
    r"|reached your workspace credit limit|quota exceeded\. check your plan"
    # guessed
    r"|insufficient_quota|usage_limit_reached",
    re.IGNORECASE,
)
SIGNED_OUT = re.compile(
    r"not logged in|sign in again|could not be refreshed|codex login|no codex credentials"
    # guessed
    r"|not signed in|log in again|401 unauthorized",
    re.IGNORECASE,
)
PUSHBACK = re.compile(
    r"rate.?limit|overloaded|server_overloaded|at capacity"
    r"|capacity (is )?unavailable|experiencing high (demand|load)"
    # guessed
    r"|too many requests",
    re.IGNORECASE,
)
# "Try again at 3:05 PM." or "... at Dec 27th, 2026 3:05 PM.", in local time.
RETRY_AT = re.compile(
    r"try again at (?:([A-Z][a-z]{2} \d{1,2})[a-z]{2}, (\d{4}) )?(\d{1,2}:\d{2}\s[AP]M)",
    re.IGNORECASE,
)


class PlanLimit(Exception):
    """The plan is used up, or the service stayed busy. Wait, then ask again."""

    def __init__(self, message: str, retry_at: datetime | None = None) -> None:
        super().__init__(message)
        self.retry_at = retry_at  # with a time zone; None when Codex did not say


class SignedOut(Exception):
    """Codex cannot be used until the owner signs in with ChatGPT."""


class NoAnswer(Exception):
    """Nothing asked was answered: the internet is down, or Astra refuses the question."""


class Point(BaseModel):
    x: float
    y: float


class AnchorPlayer(BaseModel):
    id: str
    team: Literal["light", "dark"]
    number: str | None
    foot_x: float
    foot_y: float
    sure: bool


class AnchorFrame(BaseModel):
    frame: int
    ball: Point | None
    holder: str | None
    players: list[AnchorPlayer]


class Anchors(BaseModel):
    frames: list[AnchorFrame]


class LoggedEvent(BaseModel):
    frame: int
    type: Literal["pass", "steal", "shot", "rebound", "turnover", "whistle"]
    team: Literal["light", "dark"] | None
    player: str | None
    to_player: str | None
    result: Literal["make", "miss"] | None
    value: Literal[1, 2, 3] | None
    sure: bool


class PlayLog(BaseModel):
    events: list[LoggedEvent]


class CourtPoint(BaseModel):
    name: str
    x: float
    y: float
    sure: bool


class CourtPoints(BaseModel):
    points: list[CourtPoint]


class Scoreboard(BaseModel):
    home: str | None
    away: str | None
    home_score: int | None
    away_score: int | None


class ShotCheck(BaseModel):
    shooter: str | None
    made: bool | None
    value: Literal[1, 2, 3] | None
    passer: str | None
    sure: bool


class EventCheck(ShotCheck):
    event: int


class Checks(BaseModel):
    events: list[EventCheck]


class PlayFrame(BaseModel):
    frame: int
    state: Literal["live", "dead", "unclear"]


class PlaySheet(BaseModel):
    frames: list[PlayFrame]
    scoreboard: Scoreboard | None


LABEL_PX = 28


def sheet(images: list[tuple[str, npt.NDArray[np.uint8]]], columns: int) -> npt.NDArray[np.uint8]:
    """One BGR picture of all the images in a grid, each under its label."""
    height = max(image.shape[0] for _, image in images)
    width = max(image.shape[1] for _, image in images)
    cell = height + LABEL_PX
    out = np.zeros((math.ceil(len(images) / columns) * cell, columns * width, 3), np.uint8)
    for i, (label, image) in enumerate(images):
        row, column = divmod(i, columns)
        y, x = row * cell, column * width
        bar = np.zeros((LABEL_PX, width, 3), np.uint8)
        (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
        scale = 0.7 * min(1.0, (width - 8) / max(text_width, 1))  # long labels shrink to fit
        cv2.putText(bar, label, (4, LABEL_PX - 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255))
        out[y : y + LABEL_PX, x : x + width] = bar
        if image.ndim == 2:
            image = np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), np.uint8)
        out[y + LABEL_PX : y + LABEL_PX + image.shape[0], x : x + image.shape[1]] = image
    return out


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema with every object closed and every property required."""

    def close(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                close(item)
        elif isinstance(node, dict):
            if node.get("type") == "object":
                if "properties" not in node:
                    raise ValueError(f"{model.__name__}: strict schemas have no free-form dicts")
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            node.pop("default", None)
            for key, value in node.items():
                # Under these keys the names are fields and models, not schema keywords.
                close(list(value.values()) if key in ("properties", "$defs") else value)

    schema = model.model_json_schema()
    close(schema)
    return schema


class _Gate:
    """How many calls may run at once: halved on pushback, doubled back after successes."""

    def __init__(self) -> None:
        self.free = threading.Condition()
        self.limit = MOST_AT_ONCE
        self.running = 0
        self.wins = 0
        self.wave = 0  # counts limit changes

    @contextmanager
    def slot(self) -> Iterator[int]:
        with self.free:
            self.free.wait_for(lambda: self.running < self.limit)
            self.running += 1
            wave = self.wave
        try:
            yield wave
        finally:
            with self.free:
                self.running -= 1
                self.free.notify_all()

    def push_back(self, wave: int) -> None:
        with self.free:
            self.wins = 0
            # Calls sent together are refused together: drop once for all of them.
            if wave == self.wave and self.limit > 1:
                self.limit //= 2
                self.wave += 1

    def success(self) -> None:
        with self.free:
            self.wins += 1
            if self.wins >= CLIMB_AFTER and self.limit < MOST_AT_ONCE:
                self.limit *= 2
                self.wins = 0
                self.wave += 1
                self.free.notify_all()


_gate = _Gate()  # one for the whole process


def _environment() -> dict[str, str]:
    """Ours, minus anything that could point Codex at a paid key or another address.

    CODEX_HOME stays: it is where the owner's sign-in lives.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if name.upper() == "CODEX_HOME"
        or not name.upper().startswith(("OPENAI_", "CODEX_", "AZURE_OPENAI_"))
    }


def _kill(process: subprocess.Popen[bytes]) -> None:
    """The process and everything it started (on Windows codex.cmd starts node, then codex)."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)  # it leads its own group
        except ProcessLookupError:
            pass
    process.kill()
    process.wait()


def _run(args: list[str], folder: Path, timeout: float, prompt: str = "") -> tuple[int | None, str]:
    """Exit code (None on timeout) and what was printed. Files, not pipes, so nothing blocks."""
    (folder / "stdin").write_text(prompt, encoding="utf-8")
    log = folder / "log"
    with (folder / "stdin").open("rb") as stdin, log.open("wb") as output:
        # `exec` prints its errors on stderr; `login status` prints its answer there too.
        process = subprocess.Popen(
            args,
            cwd=folder,
            env=_environment(),
            stdin=stdin,
            stdout=subprocess.DEVNULL,
            stderr=output,
            start_new_session=True,
        )
        try:
            code: int | None = process.wait(timeout)
        except subprocess.TimeoutExpired:
            _kill(process)
            code = None
        except BaseException:  # Ctrl-C does not reach a child in its own session
            _kill(process)
            raise
    return code, log.read_text(encoding="utf-8", errors="replace")


def _retry_at(printed: str) -> datetime | None:
    found = RETRY_AT.search(printed)
    if not found:
        return None
    day, year, clock = found.groups()
    now = datetime.now()
    clock = " ".join(clock.split())
    try:
        if day:
            when = datetime.strptime(f"{day} {year} {clock}", "%b %d %Y %I:%M %p")
        else:
            when = datetime.combine(now.date(), datetime.strptime(clock, "%I:%M %p").time())
            if when < now - timedelta(minutes=1):
                when += timedelta(days=1)
        return when.astimezone()
    except (ValueError, OverflowError, OSError):  # not a time, or one no clock can hold
        return None


def _attempt(
    program: str, prompt: str, images: list[Path], schema: type[BaseModel]
) -> tuple[int | None, bytes, str]:
    """One run in an empty folder: exit code, the answer file, the error stream."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        folder = Path(name)
        code, status = _run([program, "login", "status"], folder, LOGIN_TIMEOUT_S)
        if code is None:
            return None, b"", status
        if code != 0 or "Logged in using ChatGPT" not in status:
            # Never an API key: that would be billed. The status line is safe (keys are masked).
            raise SignedOut(f"Codex is not signed in with ChatGPT: {status.strip()[-300:]}")
        (folder / "schema.json").write_text(json.dumps(strict_schema(schema)), encoding="utf-8")
        # Only fixed names reach the command line: codex.cmd would let cmd.exe read a path.
        args = [program, "exec", "-m", MODEL, "--ephemeral", "--skip-git-repo-check"]
        args += ["-s", "read-only", "--ignore-user-config"]
        args += ["--output-schema", "schema.json", "-o", "answer.json"]
        for i, image in enumerate(images):
            copy = f"{i}{'.jpg' if image.suffix.lower() in ('.jpg', '.jpeg') else '.png'}"
            shutil.copyfile(image, folder / copy)
            args += ["-i", copy]
        code, printed = _run(args, folder, TIMEOUT_S, prompt)
        answer = folder / "answer.json"
        return code, answer.read_bytes() if answer.exists() else b"", printed


def ask[T: BaseModel](prompt: str, images: list[Path], schema: type[T]) -> T | None:
    """Astra's answer, or None after two failed tries.

    Raises PlanLimit or SignedOut when trying again now cannot help, or when it could cost money.
    """
    for home in {
        Path.home() / ".codex",
        Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex"),
    }:
        # Codex reads it at every start, whatever _environment leaves out.
        if (home / ".env").exists():
            raise SignedOut(f"{home / '.env'} exists and could hold a paid API key")
    program = shutil.which("codex")  # codex.cmd on Windows
    if program is None:
        raise SignedOut("the codex program was not found")
    program = os.path.abspath(program)  # it runs from another folder
    failures = pushbacks = 0
    while failures < 2:
        with _gate.slot() as wave:
            code, answer, printed = _attempt(program, prompt, images, schema)
        if code == 0:
            try:
                result = schema.model_validate_json(answer)
            except ValidationError:
                failures += 1
                continue
            _gate.success()
            return result
        if code is None:
            failures += 1
            continue
        # Codex echoes the prompt there, and words in it are not an error.
        echoed = set(prompt.splitlines())
        printed = "\n".join(line for line in printed.splitlines() if line not in echoed)
        if PLAN_LIMIT.search(printed):
            raise PlanLimit("the ChatGPT plan is used up", _retry_at(printed))
        if SIGNED_OUT.search(printed):
            raise SignedOut("Codex says to sign in with ChatGPT again")
        if PUSHBACK.search(printed):
            _gate.push_back(wave)
            pushbacks += 1
            if pushbacks > MOST_PUSHBACKS:
                # Not None: that would record a busy service as an answer nobody could give.
                raise PlanLimit("Codex stayed busy")
            time.sleep(BACKOFF_S * 2 ** (pushbacks - 1))
        else:
            failures += 1
    return None
