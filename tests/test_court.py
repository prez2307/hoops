import pytest

from film.domain.court import LANDMARKS, Court, landmarks, rim, shot_value, zone
from tests.play import load


def test_shot_values():
    assert shot_value(5.25, 25 - 19.0, "left")[0] == 2
    assert shot_value(25.5, 25, "left")[0] == 3
    assert shot_value(84 - 25.5, 25, "right")[0] == 3
    value, margin = shot_value(5.25 + 19.75, 25, "left")
    assert value == 2 and margin == pytest.approx(0, abs=0.01)  # on the line is a two


def test_zones():
    assert zone(7, 25, "left") == "rim"
    assert zone(14, 22, "left") == "paint"
    assert zone(3, 2, "left") == "corner3"
    assert zone(28, 25, "left") == "arc3"
    assert zone(15, 40, "left") == "midrange"
    assert zone(81, 48, "right") == "corner3"


def test_corner_three_is_measured_across_the_court():
    assert shot_value(2, 25 - 19.8, "left")[1] == pytest.approx(0.05)
    assert shot_value(2, 25 + 19.7, "left")[0] == 2


def test_landmarks():
    ends = "lane_far lane_near ft_far ft_near corner_far corner_near arc_top ft_circle_top rim"
    boards = "board_far_top board_far_bottom board_near_top board_near_bottom"
    names = {f"{e}_{n}" for e in ("left", "right") for n in f"{ends} {boards}".split()}
    assert set(LANDMARKS) == names | {"half_far", "half_near"}
    assert LANDMARKS["left_rim"] == rim("left") == (5.25, 25.0, 10.0)
    assert LANDMARKS["right_rim"] == rim("right") == (78.75, 25.0, 10.0)
    assert LANDMARKS["left_ft_near"] == (19.0, 31.0, 0.0)
    assert LANDMARKS["right_board_far_top"] == (80.0, 22.0, 13.0)


def test_traced_play_loads():
    people, ball, tracks, rims = load("hazen_352.json")
    assert len(people) == len(tracks) == 10
    assert set(people) == {t.id for t in tracks}
    assert sorted(t.side for t in tracks) == ["away"] * 5 + ["home"] * 5
    assert all(p.track == i for i, path in people.items() for p in path)
    assert [b.t for b in ball] == sorted(b.t for b in ball)
    assert {b.state for b in ball} == {"held", "shot", "loose"}
    shooter = next(t for t in tracks if t.side == "home" and t.number == "23")
    release = next(i for i, b in enumerate(ball) if b.state == "shot")
    assert ball[release - 1].holder == shooter.id
    assert any((b.x, b.y) == rims["left"][:2] for b in ball)


def test_landmarks_follow_the_court_given():
    small = landmarks(Court(length=74, board_bottom=9.0, board_height=4.0))
    assert small["right_rim"] == (74 - 5.25, 25, 10)
    assert small["left_board_far_bottom"] == (4, 22, 9)
    assert small["left_board_far_top"] == (4, 22, 13)
