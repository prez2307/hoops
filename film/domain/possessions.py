"""Cuts a game's events into possessions."""

from collections.abc import Mapping

from film.domain.types import BallPoint, Event, Position, Possession, Side

_OTHER: dict[Side, Side] = {"home": "away", "away": "home"}
_TRAIL_S = 1.0  # ball seen this long after the last change starts a possession of its own


def possessions(
    events: list[Event], people: Mapping[int, list[Position]], ball: list[BallPoint]
) -> list[Possession]:
    """Unchecked (needs_review) events are listed but decide nothing."""
    times = sorted(b.t for b in ball) or sorted(p.t for rows in people.values() for p in rows)
    held = sorted(b.t for b in ball if b.holder is not None)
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
    robbed: Side | None = None  # just lost it to a steal, which its turnover only repeats
    freed = start  # when the ball was next held after the latest shot
    for e in sorted(events, key=lambda e: e.t):
        decides = e.status != "needs_review" and e.side in _OTHER and e.type != "whistle"
        if not decides:
            ids.append(e.id)
            last = max(last, e.t)
            continue
        if e.type == "turnover" and e.side == robbed and out:
            out[-1].event_ids.append(e.id)
            robbed = None
            continue
        bonus = e.type == "shot" and e.value == 1 and e.side == scored and offense is None
        if bonus:
            made = out.pop()
            offense, start, result = made.offense, made.start, made.result
            ids = [*made.event_ids, *ids]
        scored = robbed = None
        # A steal proves the other side had it, even with nothing else to show for that. Not
        # when its turnover already closed their possession.
        if offense is None and e.type == "steal" and next_up != e.side:
            offense = _OTHER[e.side]
        # A turnover names the team that lost it; everything else, the team with the ball.
        if offense is not None and e.side != offense:
            if e.type == "steal":
                result, robbed = "turnover", offense
            close(min(freed, e.t) if e.type == "turnover" and freed > start else e.t)
        if offense is None:
            offense, next_up = e.side, None
        ids.append(e.id)
        last = max(last, e.t)
        if e.type == "shot":
            result = "make" if result == "make" else e.result
            freed = next((t for t in held if t > e.t), times[-1] if times else e.t)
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
