"""Made-up plays at 10 ball samples a second, plus the hand-traced one."""

from dataclasses import replace

from film.domain.checks import ShotAnswer, apply_check, doubtful, once, reconcile
from film.domain.events import find_events
from film.domain.possessions import possessions
from film.domain.types import BallPoint, BallState, Event, Position, Side, Track
from tests.play import load

RIMS = {"left": (5.25, 25.0, 10.0), "right": (78.75, 25.0, 10.0)}
LEFT = (5.25, 25.0, 10.0)
RIGHT = (78.75, 25.0, 10.0)
SIDES: dict[int, Side] = {1: "home", 2: "home", 3: "away", 4: "away", 9: "ref"}
TRACKS = [Track(i, side, str(i), None) for i, side in SIDES.items()]
Spot = tuple[float, float]


def stand(
    spots: dict[int, Spot], until: float = 30.0, err: float = 0.0
) -> dict[int, list[Position]]:
    return {
        i: [Position(k / 2, i, x, y, err, True, True, None) for k in range(int(until * 2) + 1)]
        for i, (x, y) in spots.items()
    }


class Ball:
    """Appends samples; every call moves the clock on."""

    def __init__(self, people: dict[int, list[Position]]) -> None:
        self.people = people
        self.points: list[BallPoint] = []
        self.n = 0

    def add(
        self,
        x: float,
        y: float,
        z: float | None,
        state: BallState,
        holder: int | None,
        err: float = 0.0,
    ) -> None:
        self.points.append(BallPoint(self.n / 10, x, y, z, err, state, holder, True))
        self.n += 1

    def hold(self, track: int, seconds: float) -> "Ball":
        p = self.people[track][0]
        for _ in range(round(seconds * 10)):
            self.add(p.x, p.y, 3.5, "held", track)
        return self

    def fly(
        self,
        to: tuple[float, float, float],
        state: BallState = "pass",
        seconds: float = 0.5,
        arc: float = 0.0,
        height: bool = True,
    ) -> "Ball":
        a = self.points[-1]
        start = a.z if a.z is not None else 7.0
        for k in range(1, round(seconds * 10) + 1):
            f = k / round(seconds * 10)
            z = start + (to[2] - start) * f + 4 * arc * f * (1 - f)
            x, y = a.x + (to[0] - a.x) * f, a.y + (to[1] - a.y) * f
            self.add(x, y, z if height else None, state, None)
        return self

    def shoot(self, rim: tuple[float, float, float], make: bool, height: bool = True) -> "Ball":
        over = (rim[0], rim[1], 11.0) if make else (rim[0], rim[1] + 1.8, 10.5)
        self.fly(over, "shot", 1.0, arc=3.0, height=height)
        under = (rim[0], rim[1], 8.0) if make else (rim[0], rim[1] + 3.5, 8.0)
        return self.fly(under, "shot", 0.2, height=height)


def run(ball: Ball) -> list[Event]:
    return find_events(ball.people, ball.points, TRACKS, RIMS)


def kinds(events: list[Event]) -> list[str]:
    return [e.type for e in events]


FLOOR: dict[int, Spot] = {1: (15, 15), 2: (22, 32), 3: (12, 24), 4: (30, 30)}


def ev(
    t: float,
    type: str = "shot",
    side: Side = "home",
    *,
    i: int = 0,
    track: int | None = 1,
    result: str | None = None,
    value: int | None = None,
    x: float | None = None,
    y: float | None = None,
    confidence: float = 0.8,
    status: str = "auto",
) -> Event:
    return Event(i, t, type, side, track, result, value, x, y, None, confidence, status)  # type: ignore[arg-type]


def test_the_hand_traced_play() -> None:
    people, ball, tracks, rims = load("hazen_352.json")
    events = find_events(people, ball, tracks, rims)
    shot = [e for e in events if e.type == "shot"][-1]
    number = {t.id: t.number for t in tracks}
    assert shot.track is not None
    assert (shot.result, shot.value, number[shot.track]) == ("make", 2, "23")
    assert doubtful(shot)  # its whole flight was modelled, not seen


def test_a_clean_make_is_sure() -> None:
    shot = run(Ball(stand(FLOOR)).hold(1, 1).shoot(LEFT, make=True).hold(3, 1))[0]
    assert (shot.track, shot.result, shot.value, shot.side) == (1, "make", 2, "home")
    assert shot.t == 1.0
    assert doubtful(shot) is None


def test_defender_brushing_the_ball_is_not_the_shooter() -> None:
    ball = Ball(stand({**FLOOR, 3: (16, 15)})).hold(1, 1).hold(3, 0.1).shoot(LEFT, make=True)
    assert [(e.type, e.track) for e in run(ball)] == [("shot", 1)]


def test_a_longer_touch_before_release_is_doubtful() -> None:
    ball = Ball(stand({**FLOOR, 3: (19, 15)})).hold(1, 1).hold(3, 0.3).shoot(LEFT, make=True)
    shot = next(e for e in run(ball) if e.type == "shot")
    assert shot.track == 1 and doubtful(shot)


def test_two_teammates_side_by_side_is_not_a_pass() -> None:
    near = Ball(stand({1: (20, 20), 2: (20, 24)})).hold(1, 1).hold(2, 1)
    assert run(near) == []
    far = Ball(stand({1: (20, 20), 2: (20, 35)})).hold(1, 1).fly((20, 35, 3.5)).hold(2, 1)
    assert [(e.type, e.track, e.to_track) for e in run(far)] == [("pass", 1, 2)]


def test_holder_within_the_error_is_doubtful() -> None:
    people = stand({1: (20, 20), 2: (20, 35)}, err=3.0)
    ball = Ball(people).hold(1, 1).fly((20, 35, 3.5)).hold(2, 1)
    ball.points[:10] = [replace(b, x=23.0) for b in ball.points[:10]]  # 3 ft from the holder
    assert doubtful(run(ball)[0])


def test_steal_needs_the_ball_to_stay() -> None:
    kept = Ball(stand(FLOOR)).hold(1, 1).fly((12, 24, 3.5)).hold(3, 1)
    assert [(e.type, e.track, e.side) for e in run(kept)] == [("steal", 3, "away")]
    back = Ball(stand(FLOOR)).hold(1, 1).fly((12, 24, 3.5)).hold(3, 0.5)
    back.fly((15, 15, 3.5)).hold(1, 1)
    assert "steal" not in kinds(run(back))


def test_referee_holding_the_ball_breaks_the_chain() -> None:
    ball = Ball(stand({**FLOOR, 9: (40, 40)})).hold(1, 1).fly((40, 40, 3.5)).hold(9, 0.5)
    ball.fly((12, 24, 3.5)).hold(3, 1)
    assert run(ball) == []


def test_miss_then_catch_is_a_rebound_not_a_steal() -> None:
    events = run(Ball(stand(FLOOR)).hold(1, 1).shoot(LEFT, make=False).fly((12, 24, 7)).hold(3, 1))
    assert kinds(events) == ["shot", "rebound"]
    assert (events[0].result, events[1].track) == ("miss", 3)


def test_no_height_means_no_result() -> None:
    ball = Ball(stand(FLOOR)).hold(1, 1).shoot(LEFT, make=True, height=False).hold(3, 1)
    shot = run(ball)[0]
    assert shot.result is None and doubtful(shot) == "Did the shot go in?"


def test_the_basket_is_the_rim_the_ball_heads_for() -> None:
    # released 3 ft from the left rim, thrown at the right one
    shot = run(Ball(stand({1: (8, 25)})).hold(1, 1).shoot(RIGHT, make=False))[0]
    assert shot.value == 3


def test_shot_with_no_holder_has_no_player() -> None:
    ball = Ball(stand(FLOOR))
    ball.add(15, 25, 7, "shot", None)
    shot = run(ball.shoot(LEFT, make=True))[0]
    assert shot.track is None and doubtful(shot) == "Who shot the ball?"


def test_shooting_at_the_other_teams_usual_basket_is_doubtful() -> None:
    ball = Ball(stand({1: (15, 15), 3: (12, 30)}, until=60))
    for _ in range(3):
        ball.hold(1, 1).shoot(LEFT, make=True)
    ball.hold(3, 1).shoot(LEFT, make=True)
    shots = [e for e in run(ball) if e.type == "shot"]
    assert [bool(doubtful(s)) for s in shots] == [False, False, False, True]


def test_ends_swap_after_a_long_break() -> None:
    people = stand({1: (15, 15), 3: (70, 30)}, until=700)
    for track, spot in ((1, (69.0, 15.0)), (3, (15.0, 30.0))):  # they trade ends
        people[track] = [
            replace(p, x=spot[0], y=spot[1]) if p.t > 300 else p for p in people[track]
        ]
    ball = Ball(people)
    ball.hold(1, 1).shoot(LEFT, make=True).hold(3, 1).shoot(RIGHT, make=True)
    ball.n += 6000  # half-time

    def late(track: int) -> None:
        p = people[track][-1]
        for _ in range(10):
            ball.add(p.x, p.y, 3.5, "held", track)

    late(3)
    ball.shoot(LEFT, make=True)
    late(1)
    ball.shoot(RIGHT, make=True)
    second = [e for e in run(ball) if e.type == "shot" and e.t > 300]
    assert [(e.side, doubtful(e)) for e in second] == [("away", None), ("home", None)]


FT_SPOTS: dict[int, Spot] = {1: (19, 25), 2: (8, 32.5), 3: (8, 17.5), 4: (12, 32.5)}


def test_free_throw_is_worth_one() -> None:
    shot = run(Ball(stand(FT_SPOTS)).hold(1, 2).shoot(LEFT, make=True))[0]
    assert shot.value == 1 and doubtful(shot) is None


def test_open_shot_at_the_line_without_a_full_lane_is_doubtful() -> None:
    shot = run(Ball(stand({1: (19, 25), 2: (8, 32.5)})).hold(1, 2).shoot(LEFT, make=True))[0]
    assert shot.value == 2 and doubtful(shot)


def test_offensive_rebound_keeps_the_possession() -> None:
    ball = Ball(stand(FLOOR)).hold(1, 1).shoot(LEFT, make=False).fly((22, 32, 7)).hold(2, 1)
    result = possessions(run(ball), ball.people, ball.points)
    assert [(p.offense, len(p.event_ids)) for p in result] == [("home", 2)]


def test_make_ends_the_possession_and_flips_offense() -> None:
    ball = Ball(stand(FLOOR)).hold(1, 1).shoot(LEFT, make=True).hold(3, 2)
    first, second = possessions(run(ball), ball.people, ball.points)
    assert (first.offense, first.defense, first.result) == ("home", "away", "make")
    assert first.end == 2.2  # when the ball is next held, not at the release
    assert (second.offense, second.start, second.event_ids) == ("away", 2.2, [])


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


def test_shot_near_the_line_is_doubtful() -> None:
    for x, value in ((23.0, 2), (27.0, 3)):  # 2 ft either side of the line at x = 25
        shot = run(Ball(stand({1: (x, 25), 3: (x - 3, 25)})).hold(1, 1).shoot(LEFT, make=True))[0]
        assert shot.value == value and doubtful(shot) == "Was it a two or a three?"


def test_position_error_that_could_change_the_value_is_doubtful() -> None:
    shot = run(Ball(stand({1: (21, 25)}, err=4.5)).hold(1, 1).shoot(LEFT, make=True))[0]
    assert shot.confidence < 0.6


def test_unsure_check_is_left_out() -> None:
    shot = ev(1, confidence=0.4)
    after = apply_check(shot, ShotAnswer("A", True, 2, None, sure=False))
    assert after.status == "needs_review" and doubtful(after) is None


def test_sure_check_is_applied() -> None:
    letters = {"B": TRACKS[2]}
    shot = ev(1, track=None, side="other", confidence=0.4)
    after = apply_check(shot, ShotAnswer("B", True, 3, None, True), letters)
    assert (after.status, after.track, after.side, after.result, after.value) == (
        "rewatched",
        3,
        "away",
        "make",
        3,
    )
    assert doubtful(after) is None
    unknown_letter = apply_check(shot, ShotAnswer("Z", True, 3, None, True), letters)
    assert unknown_letter.status == "needs_review"
    no_result = apply_check(ev(1), ShotAnswer("B", None, 2, None, True), letters)
    assert no_result.status == "needs_review"


def test_fixed_event_is_never_changed() -> None:
    fixed = ev(1, result="miss", value=2, status="fixed", confidence=0.1)
    assert apply_check(fixed, ShotAnswer("A", True, 3, None, True)) == fixed
    assert doubtful(fixed) is None
    logged = ev(1.2, result="make", value=3)
    assert reconcile([fixed], [logged]) == [fixed]


def test_both_agree_keeps_the_exact_time() -> None:
    rule = ev(10.0, result="make", value=2, x=15, y=15, i=7)
    logged = ev(10.8, result="make", value=2)
    (merged,) = reconcile([rule], [logged])
    assert (merged.t, merged.x, merged.id) == (10.0, 15, 7)
    assert merged.confidence > rule.confidence and doubtful(merged) is None


def test_weak_evidence_or_disagreement_stays_doubtful() -> None:
    (weak,) = reconcile([ev(1, result="make", confidence=0.4)], [ev(1, result="make")])
    assert doubtful(weak)
    (differ,) = reconcile([ev(1, result="make")], [ev(1, result="miss")])
    assert doubtful(differ) and differ.result == "make"


def test_two_quick_shots_match_one_each() -> None:
    merged = reconcile([ev(10.0, i=1), ev(11.0, i=2)], [ev(10.9, result="make")])
    assert [(e.t, e.result) for e in merged] == [(10.0, None), (11.0, "make")]
    assert doubtful(merged[0]) and len({e.id for e in merged}) == 2


def test_foul_only_astra_saw_is_kept_for_a_second_look() -> None:
    (foul,) = reconcile([], [ev(4, "whistle", track=None, confidence=0.9)])
    assert foul.type == "whistle" and doubtful(foul)


def shot_of(events: list[Event]) -> Event:
    return next(e for e in events if e.type == "shot")


def unsure(event: Event) -> bool:
    return event.confidence < 0.8 and doubtful(event) is not None


def test_a_clean_catch_and_shoot_is_sure() -> None:
    ball = Ball(stand(FLOOR)).hold(2, 1).fly((15, 15, 3.5)).hold(1, 0.5).shoot(LEFT, make=True)
    shot = shot_of(run(ball))
    assert (shot.track, shot.result, shot.confidence, doubtful(shot)) == (1, "make", 0.8, None)


def test_a_quick_touch_after_a_pass_makes_the_shooter_doubtful() -> None:
    ball = Ball(stand(FLOOR)).hold(1, 1).fly((22, 32, 6)).hold(2, 0.1).shoot(LEFT, make=True)
    assert unsure(shot_of(run(ball)))


def test_a_tip_in_is_not_a_sure_make_for_the_first_shooter() -> None:
    ball = Ball(stand(FLOOR)).hold(1, 1).fly((5.25, 26.8, 11), "shot", 1.0, arc=3.0)
    ball.add(5.25, 26.8, 10.5, "held", 2)
    ball.fly((5.25, 25, 11), "shot", 0.2).fly((5.25, 25, 8), "shot", 0.2)
    assert unsure(shot_of(run(ball)))


def test_make_nobody_saw_is_doubtful() -> None:
    ball = Ball(stand({1: (30, 25), 3: (12, 24)})).hold(1, 1)
    ball.fly((5.25, 25, 11), "shot", 1.6, arc=3.0).fly((5.25, 25, 8), "shot", 0.2).hold(3, 1)
    ball.points = [replace(b, seen=False) if 2.3 <= b.t <= 3.0 else b for b in ball.points]
    shot = shot_of(run(ball))
    assert (shot.result, shot.value) == ("make", 3) and unsure(shot)


def test_a_possible_free_throw_within_the_error_is_doubtful() -> None:
    ball = Ball(stand({1: (21.6, 25)}, err=2.5)).hold(1, 2).shoot(LEFT, make=True)
    assert unsure(shot_of(run(ball)))


def test_shooter_unseen_at_release_is_doubtful() -> None:
    people = stand(FLOOR)
    people[1] = [replace(p, seen=p.t < 2) for p in people[1]]
    ball = Ball(people).hold(1, 3).shoot(LEFT, make=True)
    assert unsure(shot_of(run(ball)))


def test_receiver_unseen_makes_the_pass_doubtful() -> None:
    people = stand({1: (20, 20), 2: (20, 35)})
    people[2] = [replace(p, seen=False) for p in people[2]]
    ball = Ball(people).hold(1, 1).fly((20, 35, 3.5)).hold(2, 1)
    assert unsure(run(ball)[0])


def test_close_range_strip_is_a_doubtful_steal() -> None:
    ball = Ball(stand({1: (15, 15), 3: (18, 15)})).hold(1, 1).hold(3, 3)
    events = run(ball)
    assert [(e.type, e.track) for e in events] == [("steal", 3)] and unsure(events[0])
    result = possessions(events, ball.people, ball.points)
    assert [p.offense for p in result] == ["home", "away"]


def test_different_receivers_are_not_agreement() -> None:
    rule = replace(ev(1, "pass"), to_track=2)
    (merged,) = reconcile([rule], [replace(rule, to_track=4)])
    assert merged.to_track == 2 and unsure(merged)


def test_a_new_shooter_drops_the_old_spot() -> None:
    shot = ev(1, x=15, y=15, confidence=0.4)
    after = apply_check(shot, ShotAnswer("B", True, 2, None, True), {"B": TRACKS[1]})
    assert (after.track, after.x, after.y) == (2, None, None)


def test_one_basket_logged_for_both_teams_is_one_basket() -> None:
    # Hazen at 41 s: the ball path put it on a light track, Astra's log on dark number 24.
    rule = ev(40.7, side="home", track=1, result="make", x=5, y=25, i=9)
    logged = ev(41.0, side="away", track=4, result="make", value=2, confidence=0.8)
    (shot,) = reconcile([rule], [logged])
    assert (shot.t, shot.side, shot.track, shot.result, shot.value) == (40.7, "away", 4, "make", 2)
    assert shot.x is None and doubtful(shot)
    # The second look points at a player who is tagged as light.
    after = apply_check(shot, ShotAnswer("B", True, 2, "A", True), {"B": TRACKS[0]})
    assert (after.status, after.side, after.track) == ("needs_review", "away", 4)
    assert (after.result, after.value) == ("make", 2)


def test_an_unsure_log_does_not_move_a_shot_to_the_other_team() -> None:
    rule = ev(1, side="home", track=1, result="make", x=5, y=25)
    (shot,) = reconcile([rule], [ev(1.2, side="away", track=3, result="miss", confidence=0.4)])
    assert (shot.side, shot.track, shot.result, shot.x) == ("home", 1, "make", 5)
    assert doubtful(shot)


def test_a_shot_joins_its_own_teams_log_before_a_nearer_one() -> None:
    logs = [ev(1.1, side="away", track=3), ev(2, result="make", value=3)]
    merged = reconcile([ev(1, side="home")], logs)
    assert [(e.t, e.side, e.value) for e in merged] == [(1, "home", 3), (1.1, "away", None)]


def test_a_pass_check_takes_passer_and_receiver() -> None:
    letters = {"A": TRACKS[0], "B": TRACKS[1]}
    pass_ = replace(ev(1, "pass", track=2, x=1, y=1, confidence=0.4), to_track=1)
    after = apply_check(pass_, ShotAnswer("B", None, None, "A", True), letters)
    assert (after.status, after.track, after.to_track, after.x) == ("rewatched", 1, 2, None)
    for shooter, passer in (("B", None), (None, "A"), ("A", "A"), ("B", "Z")):
        answer = ShotAnswer(shooter, None, None, passer, True)
        assert apply_check(pass_, answer, letters).status == "needs_review"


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


def test_fixed_logged_event_takes_the_rules_id() -> None:
    (merged,) = reconcile([ev(1, i=7)], [ev(1.2, i=2, status="fixed")])
    assert (merged.id, merged.status) == (7, "fixed")


def test_turnover_then_its_steal_counts_once() -> None:
    events = [ev(1, "pass", "away", i=1), ev(3, "turnover", "away", i=2), ev(3.5, "steal", i=3)]
    result = possessions(events, {}, [])
    assert [(p.offense, p.result) for p in result] == [("away", "turnover"), ("home", None)]


def test_a_clean_airball_stays_sure() -> None:
    ball = Ball(stand(FLOOR)).hold(1, 1).fly((6, 25, 9), "shot", 1.0).hold(3, 1)
    shot = shot_of(run(ball))
    assert (shot.result, doubtful(shot)) == ("miss", None)


def test_a_handoff_then_quick_shot_is_doubtful() -> None:
    ball = Ball(stand({1: (15, 15), 2: (16, 15)})).hold(1, 1).hold(2, 0.1).shoot(LEFT, make=True)
    assert unsure(shot_of(run(ball)))


def test_a_teammates_tip_just_after_release_is_doubtful() -> None:
    ball = Ball(stand({1: (8, 25), 2: (7, 27)})).hold(1, 1)
    ball.add(7.5, 25.5, 8, "shot", None)
    ball.add(7, 27, 9, "held", 2)
    ball.fly((5.25, 25, 11), "shot", 0.5).fly((5.25, 25, 8), "shot", 0.2)
    assert unsure(shot_of(run(ball)))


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


def test_a_possession_does_not_end_before_its_own_events() -> None:
    ball = Ball(stand(FLOOR)).hold(1, 25)
    events = [
        ev(1, result="miss", i=1),
        ev(3, "rebound", i=2),
        ev(10, "pass", i=3),
        ev(20, "turnover", "away", i=4),
    ]
    first = possessions(events, ball.people, ball.points)[0]
    assert (first.offense, first.end) == ("home", 20)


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


def test_nothing_counts_between_a_whistle_and_the_restart() -> None:
    whistle = ev(10, "whistle", "other", i=1, track=None)
    throw_in = ev(28, "pass", i=2)
    rules = [
        ev(9, "steal", i=1),
        ev(21, i=2),
        ev(25, "rebound", i=3),
        ev(28.5, "pass", i=4),
        ev(31, "steal", i=5),
    ]

    def times(logged: list[Event], rules: list[Event] = rules) -> list[float]:
        return [e.t for e in reconcile(rules, logged) if e.type != "whistle"]

    assert times([whistle, throw_in]) == [9, 28.5, 31]
    # A second whistle is not a restart, and a free throw that Astra saw too is one.
    assert times([whistle, ev(20, "whistle", "other", i=3), throw_in]) == [9, 28.5, 31]
    assert times([whistle, ev(21.4, i=3), throw_in]) == [9, 21, 25, 28.5, 31]
    # Not a clear whistle, no whistle, and what the owner set.
    assert times([replace(whistle, confidence=0.4), throw_in]) == [9, 21, 25, 28.5, 31]
    assert times([throw_in]) == [9, 21, 25, 28.5, 31]
    assert times([whistle, throw_in], [replace(rules[1], status="fixed")]) == [21, 28]
    # Astra saw no restart: quiet for a while, not for good.
    assert times([whistle], [ev(39, i=1), ev(41, i=2)]) == [41]
