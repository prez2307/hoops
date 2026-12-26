"""Second looks at Astra's log, and the possessions its events make."""

from dataclasses import replace

from film.domain.checks import ShotAnswer, apply_check, doubtful, once
from film.domain.possessions import possessions
from film.domain.types import BallPoint, Event, Side, Track

TRACKS = [
    Track(1, "home", "1", None),
    Track(2, "home", "2", None),
    Track(3, "away", "3", None),
    Track(4, "away", None, None),
]


def ev(
    t: float,
    type: str = "shot",
    side: Side = "home",
    *,
    i: int = 0,
    track: int | None = 1,
    number: str | None = "1",
    result: str | None = None,
    value: int | None = None,
    confidence: float = 0.8,
    status: str = "auto",
) -> Event:
    return Event(  # type: ignore[arg-type]
        *(i, t, type, side, track, result, value, None, None, None, confidence, status, number)
    )


def held(*spans: tuple[int, float, float]) -> list[BallPoint]:
    """Ten times a second: who has the ball, from when to when. In between it is in the air."""
    last = round(spans[-1][2] * 10)
    who = {k: track for track, a, b in spans for k in range(round(a * 10), round(b * 10) + 1)}
    return [
        BallPoint(k / 10, 20, 20, 3.5, 0, "held" if k in who else "shot", who.get(k), True)
        for k in range(last + 1)
    ]


# --- Second looks


def test_only_what_astra_was_not_sure_of_or_left_out_gets_a_second_look() -> None:
    shot = ev(1, result="make", value=2)
    assert doubtful(shot) is None
    # Sure of the shirt, though no circle carries it.
    assert doubtful(replace(shot, track=None)) is None
    for less in ({"number": None}, {"result": None}, {"value": None}, {"confidence": 0.4}):
        assert doubtful(replace(shot, **less)) == "Who shot, and did it go in?"  # type: ignore[arg-type]
    assert doubtful(replace(shot, confidence=0.4, status="fixed")) is None
    pass_ = ev(1, "pass")
    assert doubtful(pass_) == "Who passed to whom?"
    assert doubtful(replace(pass_, to_number="2")) is None
    assert doubtful(ev(1, "whistle", "other", track=None, number=None)) is None


def test_a_second_look_that_settles_nothing_keeps_what_astra_wrote() -> None:
    shot = ev(1, result="make", value=2, confidence=0.4)
    letters = {"B": TRACKS[1]}
    for answer in (
        ShotAnswer("B", True, 2, None, sure=False),
        ShotAnswer("Z", True, 3, None, True),
        ShotAnswer(None, True, 2, None, True),
        ShotAnswer("B", None, 2, None, True),
    ):
        after = apply_check(shot, answer, letters)
        assert after == replace(shot, status="needs_review")
        assert doubtful(after) is None


def test_a_second_look_names_the_player_it_points_at() -> None:
    shot = ev(1, track=None, number=None, side="other", confidence=0.4)
    letters = {"B": TRACKS[2], "C": TRACKS[3]}
    after = apply_check(shot, ShotAnswer("B", True, 3, None, True), letters)
    assert (after.status, after.track, after.number, after.side) == ("rewatched", 3, "3", "away")
    assert (after.result, after.value) == ("make", 3)
    # A circle without a number takes the one Astra read, unless that was somebody else's.
    dark = ShotAnswer("C", None, None, None, True)
    for before, number in (
        (ev(1, "steal", "away", track=None, number="30"), "30"),
        (ev(1, "steal", "away", track=3, number="3"), None),
        (ev(1, "steal", "home", track=None, number="30"), None),
    ):
        after = apply_check(before, dark, letters)
        assert (after.track, after.number, after.side) == (4, number, "away")


def test_a_second_look_gives_no_basket_to_the_other_team() -> None:
    shot = ev(1, side="away", track=3, number="3", confidence=0.4)
    after = apply_check(shot, ShotAnswer("B", True, 2, "A", True), {"B": TRACKS[0]})
    assert (after.status, after.side, after.track, after.number) == ("needs_review", "away", 3, "3")
    assert (after.result, after.value) == ("make", 2)


def test_what_the_owner_fixed_is_never_changed() -> None:
    fixed = ev(1, result="miss", value=2, status="fixed", confidence=0.1)
    letters = {"B": TRACKS[1]}
    assert apply_check(fixed, ShotAnswer("B", True, 3, None, True), letters) == fixed


def test_a_pass_check_takes_passer_and_receiver() -> None:
    letters = {"A": TRACKS[0], "B": TRACKS[1]}
    pass_ = replace(ev(1, "pass", track=2, number="2", confidence=0.4), to_track=1, to_number="1")
    after = apply_check(pass_, ShotAnswer("B", None, None, "A", True), letters)
    assert (after.status, after.track, after.to_track) == ("rewatched", 1, 2)
    assert (after.number, after.to_number) == ("1", "2")
    for shooter, passer in (("B", None), (None, "A"), ("A", "A"), ("B", "Z")):
        answer = ShotAnswer(shooter, None, None, passer, True)
        assert apply_check(pass_, answer, letters).status == "needs_review"


# --- Possessions


def test_offensive_rebound_keeps_the_possession() -> None:
    events = [ev(1, result="miss", i=1), ev(3, "rebound", i=2)]
    result = possessions(events, {}, held((1, 0, 1), (2, 3, 4)))
    assert [(p.offense, len(p.event_ids)) for p in result] == [("home", 2)]


def test_make_ends_the_possession_and_flips_offense() -> None:
    events = [ev(1, result="make", value=2, i=1)]
    first, second = possessions(events, {}, held((1, 0, 1), (3, 2.2, 4)))
    assert (first.offense, first.defense, first.result) == ("home", "away", "make")
    assert first.end == 2.2  # when the ball is next held, not at the release
    assert (second.offense, second.start, second.event_ids) == ("away", 2.2, [])
    # Astra wrote it down while he still had the ball.
    assert possessions(events, {}, held((1, 0, 1.6), (3, 2.2, 4)))[0].end == 2.2


def test_a_possession_does_not_end_before_its_own_events() -> None:
    events = [
        ev(1, result="miss", i=1),
        ev(3, "rebound", i=2),
        ev(10, "pass", i=3),
        ev(20, "turnover", "away", i=4),
    ]
    first = possessions(events, {}, held((1, 0, 25)))[0]
    assert (first.offense, first.end) == ("home", 20)


def test_defensive_rebound_and_steal_change_possession() -> None:
    events = [
        ev(1, result="miss", i=1),
        ev(3, "rebound", "away", i=2),
        ev(5, "steal", "home", i=3),
        ev(6, "turnover", "home", i=4),
        ev(8, "pass", "away", i=5),
    ]
    result = possessions(events, {}, [])
    assert [p.offense for p in result] == ["home", "away", "home", "away"]
    assert [p.result for p in result] == ["miss", "turnover", "turnover", None]
    assert [i for p in result for i in p.event_ids] == [1, 2, 3, 4, 5]


def test_an_unchecked_play_does_not_decide_possession() -> None:
    events = [ev(1, "pass", i=1), ev(2, "steal", "away", i=2, status="needs_review")]
    result = possessions(events, {}, [])
    assert [(p.offense, p.event_ids) for p in result] == [("home", [1, 2])]


def test_turnover_after_a_free_throw_is_its_own_possession() -> None:
    events = [
        ev(1, result="make", value=1, i=1),
        ev(3, "turnover", "away", i=2),
        ev(5, "pass", i=3),
    ]
    result = possessions(events, {}, [])
    assert [(p.offense, p.result) for p in result] == [
        ("home", "make"),
        ("away", "turnover"),
        ("home", None),
    ]


def test_steal_and_its_turnover_count_once() -> None:
    events = [ev(1, "pass", "away", i=1), ev(3, "steal", i=2), ev(3.5, "turnover", "away", i=3)]
    result = possessions(events, {}, [])
    assert [(p.offense, p.result, p.event_ids) for p in result] == [
        ("away", "turnover", [1, 3]),
        ("home", None, [2]),
    ]


def test_bonus_free_throw_stays_in_the_possession() -> None:
    events = [
        ev(1, result="make", value=2, i=1),
        ev(8, result="miss", value=1, i=2),
        ev(10, "rebound", "away", i=3),
    ]
    result = possessions(events, {}, [])
    assert [(p.offense, p.result, p.event_ids) for p in result] == [
        ("home", "make", [1, 2]),
        ("away", None, [3]),
    ]


def test_turnover_then_its_steal_counts_once() -> None:
    events = [ev(1, "pass", "away", i=1), ev(3, "turnover", "away", i=2), ev(3.5, "steal", i=3)]
    result = possessions(events, {}, [])
    assert [(p.offense, p.result) for p in result] == [("away", "turnover"), ("home", None)]


def test_a_turnover_logged_late_still_repeats_the_steal() -> None:
    events = [
        ev(1, "pass", "away", i=1),
        ev(5, "steal", i=2),
        ev(5.6, "pass", i=3),
        ev(6, "turnover", "away", i=4),
        ev(9, result="make", value=2, i=5),
    ]
    result = possessions(events, {}, [])
    assert [(p.offense, p.result, p.event_ids) for p in result] == [
        ("away", "turnover", [1, 4]),
        ("home", "make", [2, 3, 5]),
    ]


def test_a_turnover_long_after_a_steal_is_a_new_one() -> None:
    events = [ev(1, "pass", "away", i=1), ev(5, "steal", i=2), ev(30, "turnover", "away", i=3)]
    result = possessions(events, {}, [])
    assert [(p.offense, p.event_ids) for p in result] == [
        ("away", [1]),
        ("home", [2]),
        ("away", [3]),
    ]


def test_two_looks_at_one_pass_leave_one_pass() -> None:
    def pass_(t: float, i: int, track: int, to: int | None, status: str = "rewatched") -> Event:
        return replace(ev(t, "pass", i=i, track=track, status=status), to_track=to)

    def left(*events: Event) -> list[int]:
        return [e.id for e in once(list(events))]

    assert left(pass_(1, 1, 1, 2), pass_(1.4, 2, 1, 2), pass_(1.8, 3, 1, 2)) == [1]
    # The one that was settled stays, whichever came first.
    assert left(pass_(1, 1, 1, 2, "needs_review"), pass_(1.4, 2, 1, 2)) == [2]
    assert left(pass_(1, 1, 1, 2), pass_(2.5, 2, 1, 2, "needs_review")) == [1]
    # He got it back, or it is another pass.
    assert left(pass_(1, 1, 1, 2), pass_(1.5, 2, 2, 1), pass_(2, 3, 1, 2)) == [1, 2, 3]
    assert left(pass_(1, 1, 1, 2), pass_(1.4, 2, 1, 3)) == [1, 2]
    assert left(pass_(1, 1, 1, None), pass_(1.4, 2, 1, None)) == [1, 2]
    assert left(pass_(1, 1, 1, 2), pass_(9, 2, 1, 2)) == [1, 2]
    assert left(pass_(1, 1, 1, 2, "fixed"), pass_(1.4, 2, 1, 2, "fixed")) == [1, 2]
