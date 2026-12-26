"""Cuts a game's events into possessions."""

from collections.abc import Mapping

from film.domain.types import BallPoint, Event, Position, Possession, Side

_OTHER: dict[Side, Side] = {"home": "away", "away": "home"}
_TRAIL_S = 1.0  # ball seen this long after the last change starts a possession of its own
_RELEASE_S = 1.0  # Astra may write a shot down this long before the ball leaves the hand
_REPEAT_S = 1.5  # a turnover this soon after a steal is the same loss, logged late


def possessions(
    events: list[Event], people: Mapping[int, list[Position]], ball: list[BallPoint]
) -> list[Possession]:
    """Unchecked (needs_review) events are listed but decide nothing."""
    times = sorted(b.t for b in ball) or sorted(p.t for rows in people.values() for p in rows)
    held = sorted(b.t for b in ball if b.holder is not None)
    air = sorted(b.t for b in ball if b.holder is None)
    out: list[Possession] = []
    offense: Side | None = None
    start = times[0] if times else 0.0
    ids: list[int] = []
    result: str | None = None
    last = start

    def close(end: float) -> None:
        nonlocal offense, start, ids, result
        if offense is not None:
            out.append(Possession(len(out) + 1, start, end, offense, _OTHER[offense], ids, result))
            start, ids, result, offense = end, [], None, None

    next_up: Side | None = None  # who has it next, before any event says so
    scored: Side | None = None  # just made a basket, so a free throw now is its bonus
    robbed: dict[Side, tuple[float, Possession]] = {}  # last loss to a steal, by who lost it
    freed = start  # when the ball was next held after the latest shot
    for e in sorted(events, key=lambda e: e.t):
        decides = e.status != "needs_review" and e.side in _OTHER and e.type != "whistle"
        if not decides:
            ids.append(e.id)
            last = max(last, e.t)
            continue
        if e.type == "turnover" and e.side in robbed and e.t - robbed[e.side][0] <= _REPEAT_S:
            robbed.pop(e.side)[1].event_ids.append(e.id)
            continue
        bonus = e.type == "shot" and e.value == 1 and e.side == scored and offense is None
        if bonus:
            made = out.pop()
            offense, start, result = made.offense, made.start, made.result
            ids = [*made.event_ids, *ids]
        scored = None
        # A steal proves the other side had it, even with nothing else to show for that. Not
        # when its turnover already closed their possession.
        if offense is None and e.type == "steal" and next_up != e.side:
            offense = _OTHER[e.side]
        # A turnover names the team that lost it; everything else, the team with the ball.
        if offense is not None and e.side != offense:
            loser = offense
            if e.type == "steal":
                result = "turnover"
            # After a free throw the ball was free before the turnover, unless more happened.
            freed_last = e.type == "turnover" and freed > start and freed >= last
            close(min(freed, e.t) if freed_last else e.t)
            if e.type == "steal":
                robbed[loser] = (e.t, out[-1])
        if offense is None:
            offense, next_up = e.side, None
        ids.append(e.id)
        last = max(last, e.t)
        if e.type == "shot":
            result = "make" if result == "make" else e.result
            let_go = next((t for t in air if e.t < t <= e.t + _RELEASE_S), e.t)
            freed = next((t for t in held if t > let_go), times[-1] if times else e.t)
            # A free throw may be followed by another, so it never ends the possession itself.
            if e.result == "make" and e.value != 1:
                scored, next_up = e.side, _OTHER[e.side]
                close(freed)
                last = freed
        elif e.type == "turnover":
            result, next_up = "turnover", _OTHER[e.side]
            close(e.t)
        elif e.type == "steal":
            result = None

    final = max(times[-1] if times else last, last)
    if offense is None and next_up and final - start > _TRAIL_S:
        offense = next_up
    if offense is None and ids and out:
        out[-1].event_ids.extend(ids)
    close(final)
    return out
