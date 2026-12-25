"""The gate to Astra. It is open, or shut until a time because the plan is used up, nobody is signed
in or nothing is answered. When the time comes one request goes alone, and its answer opens it.

One gate serves the whole program, so that a game knows what the one before it found out.
"""

import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from film.models.codex import NoAnswer, PlanLimit, SignedOut

PLAN_WAIT = timedelta(minutes=15)  # when Codex does not say when to come back
SOON = timedelta(minutes=1)  # Codex names the minute, which may have begun already
OUTAGE_WAIT, LONGEST_OUTAGE_WAIT = timedelta(minutes=5), timedelta(hours=1)  # it doubles
NOTHING = "Astra gives no answer"
TRIES = 3  # for a question in one pass, while others are answered
OUTAGE = 3  # different questions without an answer, and none with one: nothing is answered

Asker = tuple[int, str, int]  # game, step and chunk
Key = tuple[Asker, str]


class Shut(Exception):
    """Astra cannot be asked now. Nothing was sent, or what was sent did not count."""


@dataclass(frozen=True)
class Again:
    """When to run a game again, and why it is not finished."""

    at: datetime
    why: str


class Gate:
    def __init__(self) -> None:
        self.lock = threading.RLock()  # for what is below
        self.lone = threading.Lock()  # held while one request goes alone, and the others wait
        self.until: datetime | None = None  # shut; when that has passed, one may try
        self.why: Exception = NoAnswer(NOTHING)
        self.outages = 0  # waits since the last answer
        # Questions without an answer since the last answer to anything, the longest ago first.
        self.silent: dict[Key, int] = {}
        self.refused: Counter[Key] = Counter()  # in this pass, as others had answers

    def new_pass(self) -> None:
        with self.lock:
            self.refused.clear()
            self.silent = dict.fromkeys(self.silent, 1)

    def shut(self) -> bool:
        return datetime.now(UTC) < (self.until or datetime.min.replace(tzinfo=UTC))

    def again(self, open_questions: str) -> Again:
        with self.lock:
            if self.until:
                return Again(self.until, str(self.why))
            return Again(self._after_outage(), open_questions)

    def turn(self, asker: Asker, question: str | None = None) -> int:
        """Smaller goes first. What had no answer goes last until something is answered, or one
        question that never gets one would be the only one tried."""
        with self.lock:
            places = enumerate(self.silent, 1)
            mine = [i for i, (a, q) in places if a == asker and question in (None, q)]
            return max(mine, default=0)

    def ask[T](
        self, asker: Asker, question: str, send: Callable[[], T | None], tries: int = TRIES
    ) -> T | None:
        """The answer, or None when the question is left open for this pass."""
        key = asker, question
        while self.refused[key] + self.silent.get(key, 0) < tries:
            self.lone.acquire()
            alone = self.until is not None
            if not alone:
                self.lone.release()
            try:
                if self.shut():
                    raise Shut(str(self.why))
                answer = send()
                with self.lock:
                    if answer is None:
                        self._unanswered(key, alone)
                        continue
                    # One sent before the plan was used up says nothing about the plan.
                    if alone or isinstance(self.why, NoAnswer):
                        self.until = None
                    self.outages = 0
                    self.refused.update(self.silent)
                    self.silent.clear()
                    return answer
            except (PlanLimit, SignedOut) as why:
                with self.lock:
                    now = datetime.now(UTC)
                    named = getattr(why, "retry_at", None)
                    at = max(named, now + SOON) if named else now + PLAN_WAIT
                    self.until, self.why = max(at, self.until or at), why
                raise Shut(str(why)) from why
            finally:
                if alone:
                    self.lone.release()
        return None

    def _unanswered(self, key: Key, alone: bool) -> None:
        self.silent[key] = self.silent.pop(key, 0) + 1  # to the end
        if alone or (self.until is None and len(self.silent) >= OUTAGE):
            self.until, self.why = self._after_outage(), NoAnswer(NOTHING)
            # However long it lasts, an outage counts as one try.
            self.silent = dict.fromkeys(self.silent, 1)
        if self.until:
            raise Shut(NOTHING)

    def _after_outage(self) -> datetime:
        wait = min(OUTAGE_WAIT * 2**self.outages, LONGEST_OUTAGE_WAIT)
        self.outages += 1
        return datetime.now(UTC) + wait
