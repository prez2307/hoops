"""What Astra is asked, in one place. Changing a word here asks the question afresh, as answers
are kept by the exact question."""

FIELD = (
    "This is a high school basketball game filmed from the near sideline. The left and right"
    " baskets are named as they appear from there. 'light' is the team in the lighter shirts,"
    " 'dark' the team in the darker shirts."
)

# The answer decides which parts of the video are worked on at all.
PLAYS = f"""{FIELD}
The picture is a sheet of frames from one video, in time order, each under its number.
For every numbered frame say whether the game is being played:
- live: play is on, or about to go on: a free throw, an inbound pass, players lined up for either.
- dead: warm-ups, time-outs, half-time, breaks between quarters, crowds, titles, an empty court.
- unclear: you cannot tell. Use it freely, because dead frames are never looked at again.
Give the scoreboard as the last frame where it can be read shows it, or null. Never guess a score.
"""

_MARKS = """\
- lane_far, lane_near: where the lane's side line meets the baseline
- ft_far, ft_near: where the free-throw line meets the lane's side line
- corner_far, corner_near: where the baseline meets the sideline
- arc_top: the three-point line at its furthest from the baseline
- ft_circle_top: the free-throw circle at its furthest from the baseline
- rim: the centre of the ring
- board_far_top, board_far_bottom, board_near_top, board_near_bottom: the backboard's corners"""


def court(width: int, height: int) -> str:
    """The answer places the camera, which turns every pixel of the game into court feet."""
    return f"""{FIELD}
Find these points of the court in the picture, which is {width} pixels wide and {height} high.
x runs right and y runs down from the top left corner. Give pixels, to a tenth if you can.
Each name starts with left_ or right_, for the basket it belongs to. "far" is the side away from
the camera and "near" the side of the camera.
{_MARKS}
- half_far, half_near (without left_ or right_): where the half-court line meets each sideline
Look for these first, and give every one that is in the picture: the rim, all four corners of the
backboard, all four corners of the lane (lane_far, lane_near, ft_far, ft_near), and any corner of the
court (corner_far, corner_near). The rim and the backboard matter most: without them the camera
cannot be proven, whatever the floor shows.
Use the lines of the high school basketball court only. Many floors also carry volleyball lines,
other three-point lines or a wider lane: the high school lane is 12 feet wide and the free-throw
line is 19 feet from the baseline.
Set sure to true only where you can see the very point, not where you work out it should be.
Leave out points that are outside the picture or that you cannot place.
"""


def anchors(count: int, width: int, height: int) -> str:
    """The answer says who each tracked player is, and who has the ball."""
    return f"""{FIELD}
The {count} pictures are frames of one play, in time order, {width} pixels wide and {height} high.
They are frames 0 to {count - 1}. x runs right and y runs down from the top left corner.
In every frame mark every player who is on the court, also those partly hidden. There are five for
each team. Leave out referees, coaches, the bench and spectators.
- id: a short name you choose for the player, such as A. The same player has the same id in all
  the frames, and no two players share one.
- team: light or dark.
- number: the shirt number as text, only if you can read it in this frame or another of these
  frames, otherwise null. Never guess one. "0" and "00" are different.
- foot_x, foot_y: the pixel on the floor midway between his feet, or below him if he is in the air.
- sure: false where he is hidden or you are guessing the place, the team or who he is.
ball: the pixel at the middle of the game ball, or null if you cannot see it.
holder: the id of the player who is holding or dribbling the ball in that frame. null while it is
passed, shot or loose, and whenever you are not sure.
"""


def log(count: int) -> str:
    """The answer is a second account of the play, set against what the code worked out."""
    return f"""{FIELD}
The pictures are sheets of {count} frames of one stretch of the game, in time order, each under its
number and its time in the video. Where the time jumps, the game was stopped.
Write down what happened, in order. Only these events:
- pass: the ball went from one player to a team-mate, who got it. player passed, to_player got it.
- steal: a player took the ball from the other team. player and team are who took it.
- shot: a try at the basket, free throws too. player shot. result is make or miss, or null if you
  cannot see it. value is 1 for a free throw, 2 or 3 otherwise, or null if you cannot tell.
  List every shot on its own. A miss that is put back up at once, even within a second, is a shot,
  a rebound and another shot.
- rebound: player got the ball after a miss.
- turnover: a team lost the ball without a steal. player and team are who lost it.
- whistle: the referee stopped play.
frame is the number of the frame where it happened: the catch of a pass, the release of a shot.
player and to_player are shirt numbers as text, only if you can read them, otherwise null.
team is light or dark, or null if you cannot tell. result, value and to_player are null for every
event they do not belong to. Set sure to false for anything you did not clearly see. Leave out
what you only suspect. An empty list is a good answer.
"""


_WHO = {
    "shot": "shooter is the player who shot. passer is the team-mate who passed to him, or null.",
    "pass": "shooter is the player who got the pass, and passer the one who threw it.",
    "steal": "shooter is the player who stole the ball.",
    "rebound": "shooter is the player who got the ball after the miss.",
    "turnover": "shooter is the player who lost the ball.",
}


def check(kind: str, question: str, frame: int, rim: bool) -> str:
    """One event that the code and the play log left in doubt; the answer settles it."""
    shot = (
        "made says whether the ball went down through the ring. value is 1 for a free throw, 2 or 3"
        " otherwise: look at where his feet were when he jumped. Give null for what the frames do"
        " not show."
        if kind == "shot"
        else "made and value are null."
    )
    close = (
        "\nIts second picture shows the ring close up, frame after frame, to tell a make from a"
        " miss. A ball that drops in front of the ring or behind it is a miss."
        if rim
        else ""
    )
    return f"""\
We think there was a {kind} at about frame {frame} of its first picture. {question}{close}
{_WHO[kind]}
{shot}"""


def checks(events: list[tuple[str, int]]) -> str:
    """Several such events in one request: what `check` says of each, and how many pictures it has.
    They are kept apart, as an answer about one must not lean on another."""
    parts, first = [], 0
    for i, (words, count) in enumerate(events):
        which = f"picture {first}" if count == 1 else f"pictures {first} and {first + 1}"
        parts.append(f"Event {i}, {which}:\n{words}")
        first += count
    return f"""{FIELD}
We need a second look at {len(events)} separate events of one game. Each has its own pictures, which
are numbered from 0 in the order given. An event's first picture is a sheet of frames around one
moment, in time order, each under its number. A letter is drawn at the feet of each player, the same
letter in all the frames of that sheet. The letters of one event mean nothing in another.
Answer for every event, by its number, with those letters. Judge each from its own pictures only.
Set sure to true only if the frames show it clearly. If it did not happen, or you cannot tell who
it was, set sure to false.

{chr(10).join(parts)}
"""
