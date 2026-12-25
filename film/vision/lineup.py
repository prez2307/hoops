"""Which player each piece of a track is, once it is known who is on the court.

A piece lasts a few seconds, so Astra may read its shirt once or not at all. All pieces of a side
together are read often, and the numbers of the five who play stand out clearly from the misreads.
So first the numbers in play are found, and then each piece is given one of them. The surest come
first, because each one rules out others: a player is in one place at a time, and runs no faster
than TOP_SPEED. A piece that could well be somebody else stays without a number.
"""

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

from film.domain.types import Anchor, AnchorPoint, Position
from film.vision.looks import SIDES, votes_for
from film.vision.track import TOP_SPEED

AROUND_S = 30.0  # reads this long before and after a piece say who is in play
PLAYS = 0.3  # of the reads of the number read most: fewer are misreads, or somebody on the bench
READS = 5.0  # and at least this many
OVERLAP_S = 0.3  # two pieces of one player may overlap this long
ANYWHERE_S = 5.0  # by then he can be anywhere on the court
CLEAR = 0.5  # reads by which a number must beat what else it could be; an unsure read is half


@dataclass(frozen=True)
class _Piece:
    track: int
    side: str
    points: list[Position]  # where he was seen, without guesses
    votes: Mapping[str, float]

    @property
    def start(self) -> Position:
        return self.points[0]

    @property
    def end(self) -> Position:
        return self.points[-1]


class _Reads:
    """Every number that was read of a side, and when."""

    def __init__(self, looks: Iterable[Anchor], sides: Mapping[str, str]) -> None:
        self.all: dict[str, list[tuple[float, str, float]]] = defaultdict(list)
        for look in looks:
            for p in look.players:
                side = sides.get(p.id, SIDES.get(p.side or "", "other"))
                for number, count in votes_for([p], "number").items():
                    self.all[side].append((look.t, number, count))
        for rows in self.all.values():
            rows.sort()

    def in_play(self, side: str, start: float, end: float) -> set[str]:
        rows = self.all[side]
        first = bisect_left(rows, (start - AROUND_S,))
        count: dict[str, float] = defaultdict(float)
        for _, number, one in rows[first : bisect_left(rows, (end + AROUND_S,))]:
            count[number] += one
        least = max(READS, PLAYS * max(count.values(), default=0))
        return {number for number, times in count.items() if times >= least}


def _fits(a: _Piece, b: _Piece) -> bool:
    """Whether one player can be on both. `a` begins first."""
    if min(a.end.t, b.end.t) - b.start.t > OVERLAP_S:
        return False
    apart = math.dist((a.end.x, a.end.y), (b.start.x, b.start.y)) - a.end.err_ft - b.start.err_ft
    return apart <= TOP_SPEED * max(b.start.t - a.end.t, OVERLAP_S)


def name_pieces(
    tracks: Mapping[int, list[Position]],
    sides: Mapping[int, str],
    looks: list[Anchor],
    roster: Mapping[str, Collection[str]] | None,
) -> dict[int, str]:
    """The number of every track that is clearly one player in play.

    The marks in `looks` have the track they are on as their id. Tracks with one side and number
    are one player: they are never there at the same time, but for OVERLAP_S.
    """
    reads = _Reads(looks, {str(i): side for i, side in sides.items()})
    marks: dict[str, list[AnchorPoint]] = defaultdict(list)
    for look in looks:
        for p in look.players:
            marks[p.id].append(p)
    out: dict[int, str] = {}
    for side in ("home", "away"):
        listed = (roster or {}).get(side)
        pieces, may = [], {}
        for track, path in tracks.items():
            points = [p for p in path if p.seen] or path  # all doubtful is still somewhere
            if sides.get(track) == side and points:
                piece = _Piece(track, side, points, votes_for(marks[str(track)], "number"))
                pieces.append(piece)
                playing = reads.in_play(side, points[0].t, points[-1].t)
                may[track] = {n for n in playing if not listed or n in listed}
        out |= _name(pieces, may)
    return out


def _name(pieces: list[_Piece], may: dict[int, set[str]]) -> dict[int, str]:
    crossed = _crossed(pieces)
    left = {p.track for p in pieces}
    score = {
        p.track: {n: 2 * p.votes.get(n, 0) - sum(p.votes.values()) for n in may[p.track]}
        for p in pieces
    }

    def surest(track: int) -> tuple[float, str]:
        """By how much its best number beats what else it could be, and who else may wear it."""
        best = (-math.inf, "")
        for n in may[track]:
            rivals = [score[track][m] for m in may[track] if m != n]
            rivals += [score[q][n] for q in crossed[track] if q in left and n in may[q]]
            best = max(best, (score[track][n] - max([0.0, *rivals]), n))
        return best

    out: dict[int, str] = {}
    lead = {track: surest(track) for track in left}
    while left:
        track = max(left, key=lambda i: lead[i][0])
        if lead[track][0] < CLEAR:
            break
        out[track] = number = lead[track][1]
        left.remove(track)
        near = crossed[track] & left
        for i in near:
            may[i].discard(number)
        for i in near.union(*(crossed[i] for i in near)) & left:
            lead[i] = surest(i)
    return out


def _crossed(pieces: list[_Piece]) -> dict[int, set[int]]:
    """The pieces that cannot be the same player, for each piece."""
    out: dict[int, set[int]] = {p.track: set() for p in pieces}
    running: list[_Piece] = []
    for piece in sorted(pieces, key=lambda p: p.start.t):
        running = [p for p in running if piece.start.t - p.end.t < ANYWHERE_S]
        for other in running:
            if not _fits(other, piece):
                out[piece.track].add(other.track)
                out[other.track].add(piece.track)
        running.append(piece)
    return out
