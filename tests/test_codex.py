"""A fake `codex` on PATH stands in for the real one. No test ever calls the real program."""

import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from film.models import codex
from film.models.codex import PlanLimit, Scoreboard, ShotCheck, SignedOut, ask, sheet

GOOD = '{"shooter":"B","made":true,"value":2,"passer":null,"sure":true}'

FAKE = r"""
import json, os, subprocess, sys, time
from pathlib import Path

here = Path(__file__).parent
plan = json.loads((here / "plan.json").read_text())
args = sys.argv[1:]
if args[:2] == ["login", "status"]:
    print(plan["login"], file=sys.stderr)
    sys.exit(0 if plan["login"].startswith("Logged in") else 1)

log = here / "calls.jsonl"
done = len(log.read_text().splitlines()) if log.exists() else 0
step = plan["steps"][min(done, len(plan["steps"]) - 1)]
prompt = sys.stdin.read()
call = {"args": args, "env": dict(os.environ), "prompt": prompt, "files": os.listdir(".")}
call["schema"] = json.loads(Path(args[args.index("--output-schema") + 1]).read_text())
with log.open("a") as f:
    f.write(json.dumps(call) + "\n")

if step.get("hang"):
    # A grandchild, as codex.cmd -> node -> codex has on Windows.
    mark = f"import time,pathlib; time.sleep(2); pathlib.Path({str(here / 'alive')!r}).touch()"
    subprocess.Popen([sys.executable, "-c", mark])
    time.sleep(30)
print("user\n" + prompt, file=sys.stderr)  # the real program echoes the prompt
print(step.get("err", ""), file=sys.stderr)
if "out" in step:
    Path(args[args.index("-o") + 1]).write_text(step["out"])
sys.exit(step.get("code", 0))
"""


class Fake:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.answer()

    def answer(self, *steps: dict[str, Any], login: str = "Logged in using ChatGPT") -> None:
        """What each `exec` does, in order; the last step repeats."""
        plan = {"login": login, "steps": list(steps) or [{"out": GOOD}]}
        (self.folder / "plan.json").write_text(json.dumps(plan))

    @property
    def calls(self) -> list[dict[str, Any]]:
        log = self.folder / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    @property
    def last_env(self) -> dict[str, str]:
        env: dict[str, str] = self.calls[-1]["env"]
        return env


@pytest.fixture
def fake_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Fake]:
    folder = tmp_path / "bin"
    folder.mkdir()
    (folder / "fake.py").write_text(FAKE)
    if os.name == "nt":
        (folder / "codex.cmd").write_text(f'@"{sys.executable}" "%~dp0fake.py" %*\n')
    else:
        shim = folder / "codex"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$(dirname "$0")/fake.py" "$@"\n')
        shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(codex, "_gate", codex._Gate())
    monkeypatch.setattr(codex, "BACKOFF_S", 0.0)
    yield Fake(folder)


def test_reads_a_good_answer(fake_codex: Fake) -> None:
    answer = ask("who shot?", [], ShotCheck)
    assert answer is not None and answer.shooter == "B" and answer.value == 2
    assert fake_codex.calls[0]["prompt"].strip() == "who shot?"


def test_images_go_in_under_safe_names(fake_codex: Fake, tmp_path: Path) -> None:
    image = tmp_path / "a & echo %PATH%.png"
    image.write_bytes(b"png")
    ask("hi", [image, image], ShotCheck)
    call = fake_codex.calls[0]
    assert [call["args"][i + 1] for i, a in enumerate(call["args"]) if a == "-i"] == [
        "0.png",
        "1.png",
    ]
    assert {"0.png", "1.png", "schema.json"} <= set(call["files"])


@pytest.mark.parametrize(
    "step",
    [
        {"out": "not json"},
        {"out": '{"kind":"dunk"}'},
        {},
        {"out": GOOD, "code": 1, "err": "ERROR: something broke"},
    ],
)
def test_malformed_answer_is_retried_once_then_none(fake_codex: Fake, step: dict[str, Any]) -> None:
    fake_codex.answer(step)
    assert ask("hi", [], Scoreboard) is None
    assert len(fake_codex.calls) == 2


def test_a_retry_can_succeed(fake_codex: Fake) -> None:
    fake_codex.answer({"out": "{"}, {"out": GOOD})
    assert ask("hi", [], ShotCheck) is not None


def test_plan_limit_raises_with_retry_time(fake_codex: Fake) -> None:
    later = datetime.now().astimezone() + timedelta(days=3)
    when = f"{later:%b} {later.day}th, {later.year} 3:05 PM"
    err = f"ERROR: You\u2019ve hit your usage limit. Try again at {when}."
    fake_codex.answer({"code": 1, "err": err})
    with pytest.raises(PlanLimit) as limit:
        ask("hi", [], Scoreboard)
    assert limit.value.retry_at is not None
    assert limit.value.retry_at.date() == later.date()
    assert (limit.value.retry_at.hour, limit.value.retry_at.minute) == (15, 5)
    assert limit.value.retry_at.tzinfo is not None
    assert len(fake_codex.calls) == 1


def test_retry_time_without_a_date_is_the_next_such_time() -> None:
    now = datetime.now().astimezone()
    soon = codex._retry_at(f"or try again at {now + timedelta(hours=2):%I:%M %p}.")
    assert soon is not None and timedelta(hours=1) < soon - now <= timedelta(hours=3)
    assert codex._retry_at("You've hit your usage limit. Try again later.") is None


@pytest.mark.parametrize(
    "when",
    ["0:00 PM", "Abc 3rd, 2026 3:05 PM", "Feb 30th, 2026 3:05 PM", "Dec 31st, 9999 11:59 PM"],
)
def test_a_retry_time_that_makes_no_sense_is_left_out(fake_codex: Fake, when: str) -> None:
    err = f"ERROR: You've hit your usage limit. Try again at {when}."
    fake_codex.answer({"code": 1, "err": err})
    with pytest.raises(PlanLimit) as limit:
        ask("hi", [], Scoreboard)
    if "9999" not in when:  # a real date: some systems can place it, some cannot
        assert limit.value.retry_at is None


@pytest.mark.parametrize(
    "login",
    ["Not logged in", "Logged in using an API key - sk-proj-***ABCDE"],
)
def test_only_a_chatgpt_sign_in_is_used(fake_codex: Fake, login: str) -> None:
    fake_codex.answer(login=login)
    with pytest.raises(SignedOut):
        ask("hi", [], Scoreboard)
    assert fake_codex.calls == []


def test_signed_out_raises(fake_codex: Fake) -> None:
    err = "ERROR: Your access token could not be refreshed. Please log out and sign in again."
    fake_codex.answer({"code": 1, "err": err})
    with pytest.raises(SignedOut):
        ask("hi", [], Scoreboard)


def test_a_missing_program_is_signed_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SignedOut):
        ask("hi", [], Scoreboard)


def test_words_in_the_echoed_prompt_are_not_an_error(fake_codex: Fake) -> None:
    fake_codex.answer({"code": 1})
    assert ask("Did the crowd hit your usage limit or sign in again?", [], Scoreboard) is None


def test_words_on_a_successful_run_are_not_an_error(fake_codex: Fake) -> None:
    fake_codex.answer({"out": GOOD, "err": "rate limit reached, usage limit reached"})
    assert ask("hi", [], ShotCheck) is not None
    assert codex._gate.limit == 8


def test_api_keys_are_never_passed(fake_codex: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    removed = ["OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_ACCESS_TOKEN"]
    removed.append("AZURE_OPENAI_API_KEY")
    for name in removed:
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("CODEX_HOME", "/somewhere")
    ask("hi", [], Scoreboard)
    assert not set(removed) & set(fake_codex.last_env)
    assert fake_codex.last_env["CODEX_HOME"] == "/somewhere"


@pytest.mark.parametrize("moved", [False, True])
def test_a_file_that_could_hold_a_paid_key_stops_it(
    fake_codex: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moved: bool
) -> None:
    folder = tmp_path / ("elsewhere" if moved else ".codex")
    folder.mkdir()
    if moved:
        monkeypatch.setenv("CODEX_HOME", str(folder))
    (folder / ".env").write_text("OPENAI_API_KEY=x")
    with pytest.raises(SignedOut, match=r"\.env"):
        ask("hi", [], ShotCheck)
    assert fake_codex.calls == []
    (folder / ".env").unlink()
    assert ask("hi", [], ShotCheck) is not None


def test_astra_is_named_every_time(fake_codex: Fake) -> None:
    fake_codex.answer({"out": "{"})
    ask("hi", [], Scoreboard)
    for call in fake_codex.calls:
        args = call["args"]
        assert args[args.index("-m") + 1] == "gpt-6.3-astra"
        assert args[0] == "exec" and "--ephemeral" in args and "--ignore-user-config" in args
        assert args[args.index("-s") + 1] == "read-only"
        assert call["schema"] == codex.strict_schema(Scoreboard)


def test_a_timeout_kills_every_process_and_counts_as_a_try(
    fake_codex: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(codex, "TIMEOUT_S", 0.8)
    fake_codex.answer({"hang": True})
    assert ask("hi", [], Scoreboard) is None
    assert len(fake_codex.calls) == 2
    time.sleep(2)
    assert not (fake_codex.folder / "alive").exists()


def test_push_back_lowers_the_limit_and_tries_again(fake_codex: Fake) -> None:
    busy = {"code": 1, "err": "ERROR: Selected model is at capacity. Please try a different model."}
    fake_codex.answer(busy, busy, busy, {"out": GOOD})
    assert ask("hi", [], ShotCheck) is not None
    assert codex._gate.limit == 1


def test_push_back_that_never_ends_is_a_plan_limit(fake_codex: Fake) -> None:
    err = "ERROR: exceeded retry limit, last status: 429 Too Many Requests"
    fake_codex.answer({"code": 1, "err": err})
    with pytest.raises(PlanLimit) as limit:
        ask("hi", [], Scoreboard)
    assert limit.value.retry_at is None
    assert len(fake_codex.calls) == 4


def test_the_limit_drops_once_per_wave_and_climbs_back() -> None:
    gate = codex._Gate()
    with gate.slot() as first, gate.slot() as second:
        gate.push_back(first)
        gate.push_back(second)  # sent before the drop, so it says nothing new
    assert gate.limit == 4
    for _ in range(codex.CLIMB_AFTER):
        gate.success()
    assert gate.limit == 8


def test_no_more_calls_run_than_the_limit() -> None:
    gate = codex._Gate()
    gate.limit = 2
    running: list[int] = []

    def call() -> None:
        with gate.slot():
            running.append(gate.running)
            time.sleep(0.02)

    threads = [threading.Thread(target=call) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(running) == 6 and max(running) == 2


SCHEMAS: list[type[BaseModel]] = [
    codex.Anchors,
    codex.PlayLog,
    codex.CourtPoints,
    codex.Scoreboard,
    codex.Checks,
    codex.PlaySheet,
]


def _objects(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from _objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _objects(value)


def test_every_schema_is_strict() -> None:
    for schema in SCHEMAS:
        objects = list(_objects(codex.strict_schema(schema)))
        assert objects
        for node in objects:
            assert node["additionalProperties"] is False, schema
            assert node["required"] == list(node["properties"]), schema


def test_free_form_dicts_are_refused() -> None:
    class Loose(BaseModel):
        extra: dict[str, int]

    with pytest.raises(ValueError):
        codex.strict_schema(Loose)


def test_sheet_lays_out_labelled_cells() -> None:
    red = np.zeros((40, 60, 3), np.uint8)
    red[:, :, 2] = 255
    grey = np.full((30, 50), 128, np.uint8)
    out = sheet([("one", red), ("a very long label " * 5, grey), ("three", red)], columns=2)
    cell = 40 + codex.LABEL_PX
    assert out.shape == (2 * cell, 120, 3) and out.dtype == np.uint8
    assert out[: codex.LABEL_PX, :60].max() > 0  # the label
    assert tuple(out[codex.LABEL_PX, 0]) == (0, 0, 255)
    assert tuple(out[codex.LABEL_PX, 60]) == (128, 128, 128)
    assert out[cell:, 60:].max() == 0  # the empty last place
