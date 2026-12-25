"""When Astra may be asked: not while the plan is used up, nobody is signed in, or nothing is
answered. Only the thread that runs the game uses this."""

import threading
from datetime import UTC, datetime, timedelta

from film.models.codex import NoAnswer, PlanLimit, SignedOut

Task = tuple[str, int]  # step and chunk
Refusal = PlanLimit | SignedOut | NoAnswer

PLAN_WAIT = timedelta(minutes=15)  # when Codex does not say when the plan is back
SOON = timedelta(minutes=1)  # between looks for a sign-in, and the least wait for the plan
OUTAGE_WAIT, LONGEST_OUTAGE_WAIT = timedelta(minutes=5), timedelta(hours=1)  # it doubles
OUTAGES = 3  # such waits in a row before a game with nothing else to do steps aside
REFUSED = 3  # times without an answer, while others get one, before it is the question's fault


class Waiting:
    def __init__(self, answered: threading.Event, refused: tuple[Task, ...]) -> None:
        self.answered = answered  # set by every answer
        # Refused and still to be done, the longest ago first: how often without any answer.
        self.held = dict.fromkeys(refused, 1)
        self.asking: set[Task] = set()  # at work, and likely to ask
        self.until: datetime | None = None
        self.quiet = bool(refused)  # nothing has been answered since a step had no answer at all
        self.outages = OUTAGES if refused else 0  # waits in a row for that
        if refused:
            answered.clear()

    def may_ask(self) -> bool:
        """During an outage one step at a time tries."""
        return not self.until and not (self.quiet and self.asking)

    def given_up(self) -> bool:
        return self.quiet and self.outages > OUTAGES

    def silent(self) -> list[Task]:
        return [task for task, times in self.held.items() if times]

    def at_fault(self, task: Task) -> bool:
        """Whether it is this question that gets no answer, as others do."""
        return not self.quiet and self.held.get(task, 0) >= REFUSED

    def over(self) -> bool:
        """Whether a wait has just ended, by an answer or by the clock."""
        if self.quiet and self.answered.is_set():
            self.quiet, self.outages, self.until = False, 0, None
            return True
        if self.until and datetime.now(UTC) >= self.until:
            self.until = None
            return True
        return False

    def refuse(self, task: Task, why: Refusal) -> None:
        now = datetime.now(UTC)
        silent = isinstance(why, NoAnswer)
        self.held[task] = self.held.pop(task, 0) + silent  # it goes to the end
        if silent:
            if self.until is None:  # not one that was still at work when the wait began
                self.until = now + min(OUTAGE_WAIT * 2**self.outages, LONGEST_OUTAGE_WAIT)
                self.outages += 1
            self.quiet = True
            self.answered.clear()
            return
        until = now + (PLAN_WAIT if isinstance(why, PlanLimit) else SOON)
        if isinstance(why, PlanLimit) and why.retry_at:
            # Codex names the minute, which may have begun already.
            until = max(why.retry_at, now + SOON)
        self.until = until if self.quiet or not self.until else max(until, self.until)
        self.quiet, self.outages = False, 0  # that was an answer of a kind
