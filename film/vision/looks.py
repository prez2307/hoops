"""What Astra's looks say: when to ask for them, one set of ids over all of them, and the side
and number of each id. identity.py puts the local tracks under these ids.

The rules for believing a number are ported from ClutchMetrics
(https://github.com/raghav1210gupta/ClutchMetrics, model/jersey_numbers.py, decide_numbers, MIT,
see THIRD_PARTY.md).
"""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from film.domain.types import Anchor, AnchorPoint

GROUP = 4  # frames in one request
STEP_S = 1.5
CROWDED_STEP_S = 0.3
SAME_S = 0.02  # two looks this close in time are at one frame

# Shares of the picture's width. Astra's marks are off by about 11 px at 1708.
MARK = 11 / 1708
SAME_PLACE = 0.035

# How unlikely things are when two marks on one picture are compared, as log odds.
NEW_PLAYER = 9.0
OTHER_SIDE = 6.0
OTHER_NUMBER = 3.0  # for each read, up to two
CLEARLY = 5.0

UNSURE = 0.5  # what a mark or a read counts that Astra was not sure of

SIDES = {"light": "home", "dark": "away"}
READS = 5  # agreeing reads needed without a roster, since Astra repeats a misread
ROSTER_READS = 3
MARGIN = 2.0  # times the votes of the runner-up


def anchor_times(
    start_s: float, end_s: float, crowded: list[tuple[float, float]]
) -> list[list[float]]:
    """When to ask Astra, start_s <= time < end_s. Each group begins with the last time of the
    one before."""
    times = []
    t = start_s
    while t < end_s:
        times.append(round(t, 3))
        if any(a <= t < b for a, b in crowded):
            t += CROWDED_STEP_S
        else:
            soon = min((a for a, _ in crowded if a > t), default=math.inf)
            t = max(t + CROWDED_STEP_S, min(t + STEP_S, soon))
    if len(times) < 2:
        return [times] if times else []
    return [times[i : i + GROUP] for i in range(0, len(times) - 1, GROUP - 1)]


# --- Votes


def votes_for(points: Iterable[AnchorPoint], what: str) -> dict[str, float]:
    """Astra's reads of a side or a number; an unsure one counts half."""
    votes: dict[str, float] = defaultdict(float)
    for p in points:
        value = getattr(p, what)
        if value and (what == "side" or value.isdecimal()):
            votes[value] += 1 if p.sure else UNSURE
    return votes


def winner(votes: Mapping[str, float]) -> tuple[str, float] | None:
    """What was read MARGIN times as often as anything else, and how often."""
    ranked = sorted(votes.items(), key=lambda item: -item[1])
    if not ranked or (len(ranked) > 1 and ranked[0][1] < MARGIN * ranked[1][1]):
        return None
    return ranked[0]


# --- One set of ids


def _clear_pairs(cost: list[list[float]]) -> list[tuple[int, int]]:
    """The likeliest pairing of two readings of one picture, only where every pairing without
    that pair is clearly less likely. Anybody may also be new."""
    if not cost or not cost[0]:
        return []
    a, b = len(cost), len(cost[0])
    table = np.full((a + b, a + b), 1e6)
    table[:a, :b] = cost
    table[range(a), range(b, a + b)] = NEW_PLAYER / 2
    table[range(a, a + b), range(b)] = NEW_PLAYER / 2
    table[a:, b:] = 0
    rows, columns = linear_sum_assignment(table)
    best = table[rows, columns].sum()
    out = []
    for i, j in zip(rows, columns, strict=True):
        if i < a and j < b:
            without = table.copy()
            without[i, j] = 1e6
            if without[linear_sum_assignment(without)].sum() - best >= CLEARLY:
                out.append((int(i), int(j)))
    return out


def _same_ids(before: list[Anchor], group: list[Anchor], width: int) -> dict[str, str]:
    """The ids of `group` that are clearly somebody of `before`, by the frames they share."""

    def reads(looks: list[Anchor], name: str, what: str) -> tuple[str, float] | None:
        return winner(votes_for((p for a in looks for p in a.players if p.id == name), what))

    def unlike(p: AnchorPoint, q: AnchorPoint) -> float:
        # Both marks are off, each by MARK.
        cost = (math.dist(p.px, q.px) / (MARK * width)) ** 2 / 2
        one, two = reads(before, p.id, "side"), reads(group, q.id, "side")
        if one and two and one[0] != two[0]:
            cost += OTHER_SIDE
        one, two = reads(before, p.id, "number"), reads(group, q.id, "number")
        if one and two:
            weight = OTHER_NUMBER * min(one[1], two[1], 2)
            cost += -weight if one[0] == two[0] else weight
        return cost

    names: dict[str, str] = {}
    for a in before:
        for b in group:
            if abs(a.t - b.t) <= SAME_S:
                cost = [[unlike(p, q) for q in b.players] for p in a.players]
                for i, j in _clear_pairs(cost):
                    if a.players[i].id not in names.values():
                        names.setdefault(b.players[j].id, a.players[i].id)
    return names


def _agreed(a: Anchor, b: Anchor, width: int) -> Anchor:
    """Two readings of one picture, with the ids already the same. It stays one look."""
    first, second = {p.id for p in a.players}, {p.id for p in b.players}
    # Somebody new who stands on a player whom only the first reading marked is most likely him.
    alone = [q.px for q in a.players if q.id not in second]
    apart = SAME_PLACE * width
    new = [
        p
        for p in b.players
        if p.id not in first and all(math.dist(p.px, px) > apart for px in alone)
    ]
    # A number that only the second reading has still counts.
    read = {p.id: p.number for p in b.players}
    old = [replace(p, number=p.number or read.get(p.id)) for p in a.players]
    # Two answers on who holds the ball are no answer: a wrong holder is worse than none.
    holder = None if a.holder and b.holder and a.holder != b.holder else a.holder or b.holder
    return Anchor(a.t, old + new, a.ball or b.ball, holder)


def chain(groups: list[list[Anchor]], width: int) -> list[Anchor]:
    """One set of ids across requests, matched on the frame each shares with the one before.

    `width` is the picture's, in the pixels of the marks. Who is not clearly the same player
    gets a new id: `pull` and `join` can still connect him, but nothing undoes a wrong match.
    """
    out: list[Anchor] = []
    for n, group in enumerate(groups):
        looks = [
            # Were an id used twice in one frame, only one of the two can be right.
            replace(a, players=list({p.id: p for p in reversed(a.players)}.values())[::-1])
            for a in sorted(group, key=lambda a: a.t)
        ]
        same = _same_ids(out, looks, width)
        ids = {p.id for a in looks for p in a.players} | {a.holder for a in looks if a.holder}
        names = {i: same.get(i, f"{n}:{i}" if n else i) for i in ids}
        for look in looks:
            renamed = replace(
                look,
                players=[replace(p, id=names[p.id]) for p in look.players],
                holder=names[look.holder] if look.holder else None,
            )
            old = next((i for i, a in enumerate(out) if abs(a.t - look.t) <= SAME_S), None)
            if old is None:
                out.append(renamed)
            else:
                out[old] = _agreed(out[old], renamed, width)
        out.sort(key=lambda a: a.t)
    return out


# --- Sides and numbers


def _by_id(anchors: list[Anchor]) -> dict[str, list[AnchorPoint]]:
    out: dict[str, list[AnchorPoint]] = defaultdict(list)
    for look in anchors:
        for p in look.players:
            out[p.id].append(p)
    return out


def sides(anchors: list[Anchor]) -> dict[str, str]:
    """home for the lighter shirts and away for the darker; other when the looks are split."""
    out = {}
    for name, points in _by_id(anchors).items():
        votes = votes_for(points, "side")
        light, dark = votes.get("light", 0), votes.get("dark", 0)
        out[name] = "other" if light == dark else SIDES["light" if light > dark else "dark"]
    return out


def numbers(
    anchors: list[Anchor],
    sides: Mapping[str, str],
    roster: Mapping[str, set[str]] | None,
) -> dict[str, str | None]:
    """The jersey number of each player, None when the looks do not settle it.

    `roster` has the numbers of each side. A side that is not in it is read as if there were
    no roster.
    """
    players = _by_id(anchors)
    won: dict[str, tuple[str, float]] = {}
    for name, points in players.items():
        listed = (roster or {}).get(sides.get(name, "other"))
        best = winner(votes_for(points, "number"))
        enough = best and best[1] >= (ROSTER_READS if listed else READS)
        if best and enough and (not listed or best[0] in listed):
            won[name] = best
    # Two players of one side in one picture cannot share a number.
    beaten = set()
    for look in anchors:
        here = [p.id for p in look.players if p.id in won]
        for a in here:
            for b in here:
                same = won[a][0] == won[b][0] and sides.get(a) == sides.get(b)
                if a != b and same and won[a][1] < MARGIN * won[b][1]:
                    beaten.add(a)
    return {name: won[name][0] if name in won and name not in beaten else None for name in players}
