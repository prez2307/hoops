# Handoff, 27 December 2026

Start with `README.md` for setup and commands. The full design is in
`docs/superpowers/specs/2026-12-24-film-room-design.md`. Where it differs from this note or the code,
the design is the older one.

## What it is for

A high school basketball team puts in a game video and gets every play back as a coach's clipboard
drawing timed to the video, plus stats, shot charts and insights. Later: stats across a season, and
scouting reports on opponents.

## What works

- Add a game from a file or a link on the Games page. The work stops and resumes by itself.
- Replay, Shots, Stats and player pages, with clips that open at the right moment.
- "What stands out": scoring runs, scoring through one player, shot areas, second chances.

## How well it works

It has only been run on short pieces of one public game. **No full game has been run yet.**

On two minutes of that game (`tests/fixtures/hazen_key_3720.json`), scored on saved answers:

| | |
|---|---|
| Plays found | 40 of 42, with 2 false ones |
| Right players named | 32 of 42 |
| Made or missed | 11 of 11 |
| Two or three points | 10 of 10 |
| Time the court position is known | 84% |

Treat these as a guide. It is one clip, the answer key was made by an AI and no person has checked it,
and the rule for when to take a second look was chosen after seeing this clip. The current version has
not been run on it from start to finish. `tools/compare.py` does the scoring.

## Not tried or not reviewed

- The link box with a real Hudl link. A normal hudl.com page needs a sign-in and cannot work. A coach
  or admin can choose Download in Hudl, which emails a link; that is the one to paste. It is not known
  whether that link is the file itself or a page (`film/api/links.py`).
- The new pages with a real game video, and on the Windows PC. They were tried on a Mac with saved
  results and a stand-in video.
- The web page work (commit `b519705`) and the changes after the first 11 tasks of the plan have had
  no full independent code review.

## Known problems

- **Court lost while it was right.** When players cover the lines, `follow()` in
  `film/vision/follow.py` can reject a correct court as "too faint" (`SAME_PAINT`). That leaves gaps of
  1 to 2 seconds. The same check catches a bumped tripod, so do not just lower it.
- **Fast swings.** Blur can leave too few corners to follow, so the court is lost for a few seconds.
- **Shots without a place.** 5 of the 8 counted shots in the saved results had none. Those results came
  from older code.
- **No blocks or minutes played.** The play log has no such events.
- A link that is still downloading when the app stops has to be pasted again.
- `tools/export_onnx.py`, `tools/fetch_models.py` and `scripts/setup.ps1` still set up a pose model that
  is due to be removed.

## Usage limits

A full game is estimated at 450 to 500 Astra requests. In the one measured run, 52 requests took 54%
of a ChatGPT Plus plan's 5-hour limit and 10% of its weekly limit. So a game may take most of a week's
plan. When the plan runs out the app waits and carries on later.

**Updating the code can spend requests.** Each step in `film/pipeline/steps.py` has a version. When it
goes up, `film serve` redoes that step for games already in `data/`. To avoid that, move `data/` aside
before starting.

## Rules the owner has set

- Use Astra 6.3 through Codex with a ChatGPT sign-in. No paid API and no paid services.
- Astra and small models make the judgements. Code does the geometry and the arithmetic.
- A missing name is better than a wrong one. Unsure plays stay out of the stats and are counted as
  "to check".
- The coach should not have to click or fix anything for it to work.
- Circles, X's and lines, not 3D player figures.
- Game video goes to OpenAI. Video of a team of minors needs that team's agreement first. Until then,
  use the public game below.

## What to do next

1. Set it up on a Windows 11 PC and run the full public game by pasting this link:
   <https://upload.wikimedia.org/wikipedia/commons/f/fc/Boys_Varsity_Basketball_v._Lamoille_-_December_19%2C_2025.webm>
2. Try one real Hudl download link.
3. Fix the "too faint" court check.
4. Consider making stats first and replay detail afterwards. The play log needs about 1 request per 30
   seconds of video, so stats would arrive sooner.
5. Then: pages across several games, lineups, questions in plain words, opponent scouting.

## Working on it

`film/domain` imports nothing from the rest. `film/vision` and `film/models` use it, `film/pipeline`
uses those, and `film/api` uses the pipeline. Raise a step's version when its result changes. The
checks are at the end of `README.md`; all of them passed on this version. The slowest test files take
a few minutes, so run the files side by side.
