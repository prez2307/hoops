"""Every number on the Stats, Shots and player pages, counted from a game's saved plays.

Plays that still wait in Review count for nothing. They are only counted as `to_check`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from film.domain.court import End, Zone, zone
from film.domain.types import Event, Side

TEAMS: tuple[Side, Side] = ("home", "away")
_OTHER: dict[Side, Side] = {"home": "away", "away": "home"}
_ASSIST_S = 5.0  # a basket this long after the catch is still the passer's
_REPEAT_S = 1.5  # a steal and a turnover this close together are the same loss
_HALF = 42.0
# Fewer than these say nothing about how a team plays.
_SHOTS = 10
_POINTS = 10
_RUN = 6


@dataclass
class Line:
    points: int = 0
    fg: int = 0
    fg_tried: int = 0
    threes: int = 0
    threes_tried: int = 0
    ft: int = 0
    ft_tried: int = 0
    off_rebounds: int = 0
    def_rebounds: int = 0
    assists: int = 0
    steals: int = 0
    turnovers: int = 0


@dataclass(kw_only=True)
class PlayerLine(Line):
    number: str | None  # None: plays whose player isn't known


@dataclass(kw_only=True)
class TeamLine(Line):
    side: Side
    possessions: int
    players: list[PlayerLine]


@dataclass(frozen=True)
class Play:
    """A play that counts, with what the event itself does not say."""

    event: Event
    number: str | None
    to_number: str | None
    zone: Zone | None  # of a shot from the floor whose place is known
    assist: str | None  # the shirt that passed it to the scorer


@dataclass(frozen=True)
class Finding:
    title: str
    text: str
    events: list[int]  # the plays behind it


@dataclass(frozen=True)
class Stats:
    teams: list[TeamLine]
    plays: list[Play]
    findings: list[Finding]
    to_check: int


def _zone(event: Event) -> Zone | None:
    """The place says which part of the floor, and the value which side of the line."""
    if event.type != "shot" or event.value == 1 or event.x is None or event.y is None:
        return None
    end: End = "left" if event.x < _HALF else "right"
    found = zone(event.x, event.y, end)
    if event.value == 3 and found not in ("corner3", "arc3"):
        return "arc3"
    if event.value == 2 and found in ("corner3", "arc3"):
        return "midrange"
    return found


def _clear(event: Event) -> bool:
    known = event.type != "shot" or (event.result is not None and event.value is not None)
    return event.status != "needs_review" and event.side in TEAMS and known


def stats(
    events: Sequence[Event], shirts: Mapping[int, str | None], offenses: Sequence[str | None]
) -> Stats:
    """`shirts`: the number each track wears, for events where Astra read none. `offenses`: who had
    the ball, once per possession."""
    listed = sorted((e for e in events if e.type != "whistle"), key=lambda e: e.t)
    clear = [e for e in listed if _clear(e)]
    teams = {
        side: TeamLine(side=side, possessions=sum(o == side for o in offenses), players=[])
        for side in TEAMS
    }
    lines: dict[tuple[Side, str | None], PlayerLine] = {}
    plays: list[Play] = []
    shot: Event | None = None  # the latest one, for whose rebound it is
    lost: list[Event] = []  # steals and turnovers already counted

    def add(side: Side, number: str | None, **more: int) -> None:
        player = lines.setdefault((side, number), PlayerLine(number=number))
        for line in (teams[side], player):
            for name, by in more.items():
                setattr(line, name, getattr(line, name) + by)

    def shirt(number: str | None, track: int | None) -> str | None:
        return number or (None if track is None else shirts.get(track))

    for i, e in enumerate(clear):
        who, to = shirt(e.number, e.track), shirt(e.to_number, e.to_track)
        assist = None
        if e.type == "shot":
            shot, made, value = e, int(e.result == "make"), e.value or 0
            if value == 1:
                add(e.side, who, points=made, ft=made, ft_tried=1)
            else:
                three = int(value == 3)
                add(e.side, who, points=made * value, fg=made, fg_tried=1)
                add(e.side, who, threes=made * three, threes_tried=three)
                before = clear[i - 1] if i else None
                if made and before and before.type == "pass" and before.side == e.side:
                    passer = shirt(before.number, before.track)
                    caught = shirt(before.to_number, before.to_track)
                    if who and caught == who and passer and e.t - before.t <= _ASSIST_S:
                        assist = passer
                        add(e.side, passer, assists=1)
        elif e.type == "rebound":
            own = shot is not None and shot.side == e.side
            add(e.side, who, **{"off_rebounds" if own else "def_rebounds": 1})
        elif e.type in ("steal", "turnover"):
            loser = e.side if e.type == "turnover" else _OTHER[e.side]
            twin = next(
                (
                    one
                    for one in reversed(lost)
                    if one.type != e.type
                    and (one.side == loser if one.type == "turnover" else one.side != loser)
                    and e.t - one.t <= _REPEAT_S
                ),
                None,
            )
            if e.type == "steal":
                add(e.side, who, steals=1)
                if twin is None:
                    add(loser, None, turnovers=1)
            else:
                if twin is not None:  # counted with the steal, before it was known whose it was
                    add(loser, None, turnovers=-1)
                add(loser, who, turnovers=1)
            lost.append(e)
        plays.append(Play(e, who, to, _zone(e), assist))

    for (side, _), line in lines.items():
        if any(value for name, value in vars(line).items() if name != "number"):
            teams[side].players.append(line)
    for team in teams.values():
        team.players.sort(key=lambda p: (p.number is None, -p.points, -p.fg_tried, p.number or ""))
    found = _findings(teams, plays)
    return Stats(list(teams.values()), plays, found, len(listed) - len(clear))


_NAMES = {"home": "Light shirts", "away": "Dark shirts"}
_PLACES: dict[Zone, str] = {
    "rim": "at the rim",
    "paint": "in the paint",
    "midrange": "from midrange",
    "corner3": "from the corner three",
    "arc3": "from three",
}


def _findings(teams: Mapping[Side, TeamLine], plays: Sequence[Play]) -> list[Finding]:
    """What a coach would want pointed out. Every one names its numbers and its plays."""
    out: list[Finding] = []
    makes = [p for p in plays if p.event.type == "shot" and p.event.result == "make"]
    if run := _run(makes):
        side = run[0].event.side
        points = sum(p.event.value or 0 for p in run)
        out.append(
            Finding(
                f"{_NAMES[side]} went on a {points}-0 run",
                f"{len(run)} scores in a row without an answer.",
                [p.event.id for p in run],
            )
        )
    for side, team in teams.items():
        name = _NAMES[side]
        best = max((p for p in team.players if p.number), key=lambda p: p.points, default=None)
        if best and team.points >= _POINTS and best.points * 3 >= team.points:
            mine = [p.event.id for p in makes if p.event.side == side and p.number == best.number]
            out.append(
                Finding(
                    f"{name}: the scoring runs through #{best.number}",
                    f"{best.points} of their {team.points} points.",
                    mine,
                )
            )
        shots = [p for p in plays if p.event.side == side and p.zone]
        if len(shots) >= _SHOTS:
            where: Zone = max(_PLACES, key=lambda z: sum(p.zone == z for p in shots))
            there = [p for p in shots if p.zone == where]
            made = sum(p.event.result == "make" for p in there)
            out.append(
                Finding(
                    f"{name} shoot mostly {_PLACES[where]}",
                    f"{len(there)} of the {len(shots)} shots we could place. They made {made}.",
                    [p.event.id for p in there],
                )
            )
        again = _second_chances(plays, side)
        points = sum(p.event.value or 0 for p in again)
        if points >= _RUN:
            out.append(
                Finding(
                    f"{name} score on second chances",
                    f"{points} points after their own rebounds.",
                    [p.event.id for p in again],
                )
            )
    return out


def _run(makes: Sequence[Play]) -> list[Play]:
    """The most points in a row by one team, when that is enough to mention."""
    runs: list[list[Play]] = []
    for play in makes:
        if runs and runs[-1][0].event.side == play.event.side:
            runs[-1].append(play)
        else:
            runs.append([play])
    best = max(runs, key=lambda run: sum(p.event.value or 0 for p in run), default=[])
    return best if sum(p.event.value or 0 for p in best) >= _RUN else []


def _second_chances(plays: Sequence[Play], side: Side) -> list[Play]:
    """Baskets after an offensive rebound, before the other team has the ball."""
    out: list[Play] = []
    again, missed = False, False
    for play in plays:
        e = play.event
        if e.side != side:
            again = missed = False
        elif e.type == "rebound":
            again = again or missed
        elif e.type == "turnover":
            again = missed = False
        elif e.type == "shot":
            if e.result == "make" and again:
                out.append(play)
            missed = e.result == "miss"
            again = again and missed
    return out
