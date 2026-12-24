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
    for e in sorted(events, key=lambda e: e.t):
        decides = e.status != "needs_review" and e.side in _OTHER and e.type != "whistle"
        if decides:
            # A turnover names the team that lost it; everything else, the team with the ball.
            if offense is not None and e.side != offense and e.type != "turnover":
                if e.type == "steal":
                    result = "turnover"
                close(e.t)
            if offense is None:
                offense, next_up = e.side, None
        ids.append(e.id)
        last = max(last, e.t)
        if not decides:
            continue
        if e.type == "shot":
            result = e.result
            # A free throw may be followed by another, so it never ends the possession itself.
            if e.result == "make" and e.value != 1:
                end = next((t for t in held if t > e.t), times[-1] if times else e.t)
                next_up = _OTHER[e.side]
                close(end)
                last = end
        elif e.type == "turnover" and e.side == offense:
            result, next_up = "turnover", _OTHER[e.side]
            close(e.t)
        elif e.type in ("steal", "turnover"):
            result = None

    final = max(times[-1] if times else last, last)
    if offense is None and next_up and final - start > _TRAIL_S:
        offense = next_up
    if offense is None and ids and out:
        out[-1].event_ids.extend(ids)
    close(final)
    return out
