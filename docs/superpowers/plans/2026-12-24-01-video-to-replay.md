# Video to Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a game video and, with nothing to click or set up, watch every possession as a clipboard replay in time with the video, with players, ball, passes and shots found automatically.

**Architecture:** One Python package with one-way imports (`domain` <- `vision`, `models` <- `pipeline` <- `api`) and a React web app. A game is processed in 30-second chunks whose results are saved, so a stopped job resumes. Astra places all ten players about every 1.5 seconds; a local detector and tracker fill in the motion between; code does the geometry. Astra and code rules log events separately, and a second look settles differences.

**Tech Stack:** Python 3.12, uv, PyAV, OpenCV, NumPy, SciPy, ONNX Runtime (DirectML on Windows), SQLAlchemy + Alembic on SQLite, FastAPI; TypeScript, React, Vite, Vitest.

**Spec:** `docs/superpowers/specs/2026-12-24-film-room-design.md`. Section 0 wins over the rest.

**This is plan 1 of 3.** Plan 2: stats, Shots, Players, full Review, lineups. Plan 3: insights, question box, Opponent, Film session. Each is written when the one before it works.

## Global Constraints

- **Spend nothing.** No paid API, key or cloud service. Models run only through `codex` signed in with ChatGPT and `claude` signed in with the owner's plan. If a plan limit is hit, the job waits and says so.
- Runs on Windows 11 (AMD Radeon 780M, no NVIDIA) and macOS. No CUDA-only package. `torch` is allowed only in `tools/export_onnx.py`.
- Time is seconds from the start of the original video, from each frame's own timestamp. Never frame number divided by frame rate.
- Court units are feet. x runs 0 to 84 along the court, y 0 (far sideline) to 50 (near sideline), z up from the floor. Rim centres (5.25, 25, 10) and (78.75, 25, 10). Three-point radius 19.75. Lane 12 wide, free-throw line 19 from the baseline.
- `domain` imports only the standard library and NumPy. `vision` and `models` import only `domain`. `tests/test_layers.py` enforces it.
- Every table has a `team_id`. Every saved step result is keyed by step name, step version and input hash.
- **No required user input after adding a video.** No step may wait for a click, a roster, a colour or a team name. Corrections are always optional.
- Anything uncertain is stored as uncertain: position error in feet, `seen` or `guess`, event `status` of `auto`, `rewatched`, `needs_review` or `fixed`. The owner's fixes always win.
- Ported code keeps a comment naming its source file and the MIT notice in `THIRD_PARTY.md`.
- Type-checked with `mypy --strict film`; linted with `ruff`. Both pass before each commit.
- Tests use small made-up data and finish in under a minute. No accuracy study is part of this plan.

## Review Focus

1. **Phone video with uneven frame times, or a first timestamp that is not zero:** replay stays in step. Test in Task 1.
2. **The PC sleeps or the job is killed midway:** restarting continues from the last finished chunk and never doubles data. Test in Task 3.
3. **The camera is moved to a new spot during the game:** the court is found again automatically from frames after the move. Until it is, those frames say "no map" and never show wrong positions. Test in Task 5.
4. **Both teams have the same number, or no roster was entered:** numbers stay separate per team, and an unknown number shows "?". Test in Task 7.
5. **Codex is signed out, hits its limit or returns something malformed:** the event becomes `needs_review` and the game still finishes. Test in Task 6.

## Files

```
film/domain/   court.py  types.py  events.py  possessions.py
film/vision/   video.py  detect.py  camera.py  track.py  ball.py  identity.py
film/models/   codex.py
film/pipeline/ db.py  store.py  runner.py  steps.py
film/api/      app.py
tools/         export_onnx.py  fetch_models.py
web/src/       api.ts  court.ts  clock.ts  pages/{Games,Replay,Review}.tsx
tests/         one test file per module, plus test_layers.py
```

## Order

Task 1 first. Then 2, 3 and 6 side by side. When 2 and 3 are merged, three lanes with no shared files run side by side: **A** 4 -> 7, **B** 5 -> 8, **D** 9 and 10. Each lane has its own git worktree under `.worktrees/` and merges into `build/video-to-replay` after its review. Lane B uses a made-up `read` function, so it does not wait for 6. Task 11 joins everything.

---

### Task 1: Project and video clock

**Files:** Create `pyproject.toml`, `THIRD_PARTY.md`, `film/vision/video.py`, `tests/test_video.py`, `tests/test_layers.py`

**Interfaces:**
- Produces:
  - `@dataclass Video: path: Path; width: int; height: int; start_s: float; duration_s: float; times: list[float]`
  - `probe(path: Path) -> Video` (times come from packet timestamps, rotation metadata applied to width and height)
  - `frames(path: Path, start_s: float, end_s: float, fps: float | None = None) -> Iterator[tuple[float, np.ndarray]]` (BGR; with `fps`, yields the real frame nearest each tick, never an invented one)
  - `browser_copy(src: Path, dst: Path) -> None` (H.264, 720p, same timestamps)
  - `playback_rate(path: Path, start_s: float, end_s: float) -> float` (share of frames that are not repeats of the one before)

- [ ] **Step 1:** Create the package. The repository and `.gitignore` exist. Declare every dependency of this plan now, so later lanes never edit `pyproject.toml` or `uv.lock`: `av`, `opencv-python-headless`, `numpy`, `scipy`, `sqlalchemy`, `alembic`, `fastapi`, `uvicorn`, `pydantic`, and `onnxruntime-directml` on Windows or `onnxruntime` elsewhere; dev group `pytest`, `mypy`, `ruff`, `httpx`, `scipy-stubs`. An optional `export` extra holds `rfdetr`, `onnx` and `huggingface-hub`, and is never installed on the Mac. `THIRD_PARTY.md` carries the MIT notices of ClutchMetrics and CourtIntel. Port the chunked-reading idea and the H.264 writer from CourtIntel `pipeline/video.py`, replacing its frame-count timing.
- [ ] **Step 2: Write the failing tests.** The fixture writes a 3 s video with PyAV whose frame times are `[0.5, 0.533, 0.6, 0.633, ...]` and paints the frame index into the pixels.

```python
def test_times_come_from_the_file(uneven):
    assert probe(uneven).times[:3] == pytest.approx([0.5, 0.533, 0.6], abs=0.002)

def test_browser_copy_keeps_every_time(uneven, tmp_path):
    browser_copy(uneven, tmp_path / "c.mp4")
    assert probe(tmp_path / "c.mp4").times == pytest.approx(probe(uneven).times, abs=0.002)

def test_sampling_returns_real_frames(uneven):
    real = set(np.round(probe(uneven).times, 3))
    assert all(round(t, 3) in real for t, _ in frames(uneven, 0.5, 2.5, fps=10))

def test_doubled_frames_are_noticed(doubled):
    assert playback_rate(doubled, 0, 2) == pytest.approx(0.5, abs=0.05)

def test_phone_rotation_swaps_size(rotated):      # stored 640x360 with a 90 degree flag
    assert (probe(rotated).width, probe(rotated).height) == (360, 640)
```

`test_layers.py` parses imports with `ast` and fails if `domain` imports another `film` package, or if `vision` or `models` import `pipeline` or `api`.
- [ ] **Step 3:** Run `uv run pytest tests/test_video.py tests/test_layers.py -v`. Expected: FAIL, module missing.
- [ ] **Step 4:** Implement `video.py`.
- [ ] **Step 5:** Run again. Expected: PASS. Run `uv run mypy --strict film && uv run ruff check`. Expected: clean.
- [ ] **Step 6:** Commit `feat: project and video clock`.

### Task 2: Court rules and shared types

**Files:** Create `film/domain/court.py`, `film/domain/types.py`, `tests/test_court.py`, `tests/fixtures/hazen_352.json`, `tests/play.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) Court: length=84.0; width=50.0; three=19.75; lane=12.0; ft_line=19.0; board_bottom=9.5; board_height=3.5`
  - `LANDMARKS: dict[str, tuple[float, float, float]]`: lane corners, baseline and sideline corners, half-court ends, top of each arc, rim centres and backboard corners at both ends. Names look like `left_lane_far`, `right_rim`.
  - `rim(end: Literal["left","right"]) -> tuple[float, float, float]`
  - `zone(x, y, end) -> Literal["rim","paint","midrange","corner3","arc3"]` (rim is within 4 ft)
  - `shot_value(x, y, end) -> tuple[int, float]` (2 or 3, and signed feet outside the line)
  - In `types.py`, frozen dataclasses:
    - `Box(x1, y1, x2, y2, conf, kind)`, kind in `player, referee, ball, number, rim`
    - `Position(t, track, x, y, err_ft, on_floor: bool, seen: bool, img: tuple[float, float])`
    - `BallPoint(t, x, y, z: float | None, err_ft, state, holder: int | None, seen: bool)`, state in `held, dribble, pass, shot, loose, unknown`
    - `Track(id, side: Literal["home","away","ref","other"], number: str | None, player_id: int | None)`
    - `Event(id, t, type, side, track, result, value, x, y, to_track, confidence, status)`, type in `pass, steal, shot, rebound, turnover, whistle`
    - `Possession(id, start, end, offense, defense, event_ids, result)`
    - `AnchorPoint(id: str, side: str, number: str | None, px: tuple[float, float], sure: bool)` and `Anchor(t: float, players: list[AnchorPoint], ball: tuple[float, float] | None)`
  - `tests/play.py`: `load(name) -> tuple[dict[int, list[Position]], list[BallPoint], list[Track], dict[str, tuple[float, float, float]]]` (people, ball, tracks, rims) from a fixture
  - `tests/fixtures/hazen_352.json`: the hand-traced play in `mockups/index.html`, in the shape `load` reads. Tasks 9 and 10 both use it

- [ ] **Step 1: Write the failing tests.**

```python
def test_shot_values():
    assert shot_value(5.25, 25 - 19.0, "left")[0] == 2
    assert shot_value(25.5, 25, "left")[0] == 3
    assert shot_value(84 - 25.5, 25, "right")[0] == 3
    value, margin = shot_value(5.25 + 19.75, 25, "left")
    assert value == 2 and margin == pytest.approx(0, abs=0.01)     # on the line is a two

def test_zones():
    assert zone(7, 25, "left") == "rim"
    assert zone(14, 22, "left") == "paint"
    assert zone(3, 2, "left") == "corner3"
    assert zone(28, 25, "left") == "arc3"
```

- [ ] **Step 2:** Run `uv run pytest tests/test_court.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. On a high school court the arc runs straight to the baseline beside the basket, so corner threes use the same 19.75 ft distance from the sideline-to-rim centre line for x below 5.25.
- [ ] **Step 4:** Run again. Expected: PASS. Export the traced play and add a test that it loads with ten players and a ball path. Commit `feat: court rules and shared types`.

### Task 3: Storage and resumable jobs

**Files:** Create `film/pipeline/db.py`, `store.py`, `runner.py`, `migrations/`, `tests/test_runner.py`

**Interfaces:**
- Produces:
  - Tables from section 7 of the spec, each with `team_id`: `teams, games, players, courts, court_marks, cameras, tracks, possessions, events, fixes, runs`. Positions and ball paths are files, not rows.
  - `class Store(Protocol): put(key: str, data: bytes); get(key: str) -> bytes; exists(key: str) -> bool; path(key: str) -> Path`, and `LocalStore(root: Path)`. `put` writes a temporary file and renames it.
  - `@dataclass Step: name: str; version: int; needs: tuple[str, ...]; chunked: bool; run: Callable[[Context], bytes]`
  - `run_game(game_id: int, steps: list[Step], ctx: Context, on_progress) -> None`
  - `CHUNK_S = 30.0`, `OVERLAP_S = 2.0`

- [ ] **Step 1: Write the failing tests.**

```python
def test_resume_skips_finished_chunks(game, ctx):
    calls = []
    with pytest.raises(KeyboardInterrupt):
        run_game(game, [step(calls, stop_at=3)], ctx, noop)
    run_game(game, [step(calls)], ctx, noop)
    assert calls == [0, 1, 2, 3, 3, 4]              # only the stopped chunk is repeated

def test_new_version_reruns_it_and_what_needs_it(game, ctx): ...
    # bump step "track" to version 2: "detect" is not called again, "track" and "events" are

def test_failed_chunk_is_tried_three_times_then_game_continues(game, ctx): ...
    # chunk 2 always raises: called 3 times, run marked "failed", chunks 3 and 4 still finish

def test_fixes_survive_a_rerun(game, ctx): ...
    # event with status "fixed" keeps the owner's shooter after "events" runs again
```

Fill the three named tests with the assertions written in their comments.
- [ ] **Step 2:** Run `uv run pytest tests/test_runner.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Turn on SQLite WAL mode. `runs` stores step, chunk, version, input hash, state, seconds taken and error text.
- [ ] **Step 4:** Run again. Expected: PASS. Commit `feat: storage and resumable jobs`.

### Task 4: Detectors on AMD graphics

**Files:** Create `tools/fetch_models.py`, `tools/export_onnx.py`, `film/vision/detect.py`, `tests/test_detect.py`

**Interfaces:**
- Consumes: `Box`, `frames`
- Produces:
  - `class Detector: __init__(self, people: Path, details: Path, pose: Path)`
  - `people(frame) -> list[Box]` (player, referee, ball), `details(frame) -> list[Box]` (number, rim)
  - `ball(frame, near: tuple[float, float] | None) -> list[Box]` (2x enlarged 640 px crop around `near`, or four overlapping crops when `near` is None)
  - `ankles(frame) -> list[tuple[tuple[float, float], tuple[float, float], float]]`
  - `providers() -> list[str]`: DirectML, then CoreML, then CPU, using whichever is installed

- [ ] **Step 1:** `fetch_models.py` downloads `raghav1210gupta/clutchmetrics-models` (242 MB: `rfdetr_basketball_v2/best`, `rfdetr_5class/checkpoint_best_total.pth`) and RF-DETR's pretrained person-keypoint checkpoint into `models/`, and records file hashes in `models.lock.json`. Checkpoints are loaded with `weights_only=True`, since a `.pth` file can run code. `export_onnx.py` runs once on the Windows PC and writes `people.onnx` (576 px), `details.onnx` (384 px) and `pose.onnx`.
- [ ] **Step 2: Write the failing tests** with a fake ONNX session, so no weights are needed.

```python
def test_boxes_return_to_full_frame_pixels(fake):
    fake.returns(cx=.5, cy=.5, w=.1, h=.2, kind="player", conf=.9)
    b = Detector.from_sessions(fake).people(np.zeros((1080, 1920, 3), np.uint8))[0]
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((864, 432, 1056, 648), abs=1)

def test_ball_crop_maps_back_and_stays_inside_the_frame(fake): ...
    # near=(5, 5): the crop is shifted inside the picture and the ball centre returns within 1 px

def test_same_ball_seen_in_two_crops_is_returned_once(fake): ...
```

- [ ] **Step 3:** Run `uv run pytest tests/test_detect.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement. People at 15 frames a second, ball at every frame, numbers and rims twice a second, ankles 5 times a second. Keep ball candidates down to 0.15 confidence, because the path step chooses.
- [ ] **Step 5:** Run again. Expected: PASS. The model download, the export and `uv run python -m film.vision.detect mockups/layup.jpg` (at least 6 players and 1 rim) run on the PC in Task 11, never on the Mac. Commit `feat: detectors through ONNX Runtime`.

### Task 5: Camera solve

**Files:** Create `film/vision/camera.py`, `tests/test_camera.py`

**Interfaces:**
- Consumes: `LANDMARKS`, `Court`
- Produces:
  - `find_marks(video: Path, times: list[float], read: Callable[[np.ndarray], dict[str, tuple[float, float, bool]]]) -> dict[float, dict[str, tuple[float, float]]]` (no user input; `read` returns x, y and sure, and Task 11 passes one that uses Codex)
  - `@dataclass Lens: position: np.ndarray; k1: float`
  - `@dataclass View: t: float; lens: Lens; f: float; rot: np.ndarray; ok: bool; err_ft: float` (the view carries its lens, because a camera that is moved mid-game has a second position)
  - `solve_marks(marks: dict[float, dict[str, tuple[float, float]]], size, court) -> tuple[Lens, dict[float, View]]`
  - `follow(video: Path, marked: dict[float, View], people: Callable[[float], list[Box]], start_s, end_s) -> list[View]`
  - `find_again(video: Path, views: list[View], read, people) -> list[View]` (for every stretch of 5 s or more with `ok=False`, finds marks inside it, solves a new lens and follows again)
  - `to_pixel(view, xyz) -> tuple[float, float]`
  - `to_floor(view, px, z=0.0) -> tuple[float, float]`
  - `floor_error(view, px, pixel_error=2.0) -> float` (feet)

- [ ] **Step 1: Write the failing tests** on a made-up camera at `(42, 75, 14)` with 1920x1080 frames and 1 px of random error on each mark.

```python
def test_recovers_camera_and_a_rim_it_was_not_given(cam):
    lens, views = solve_marks(cam.marks(without=["left_rim"]), cam.size, Court())
    assert np.linalg.norm(lens.position - cam.position) < 1.5
    assert feet_off_rim(views, "left_rim") < 0.5

def test_unsure_points_are_dropped(cam_video): ...     # read returns rim 17 px off with sure=False -> not in the marks

def test_one_wrong_frame_is_outvoted(cam_video): ...
    # read swaps left and right on 1 of 8 frames -> that frame is dropped, camera still within 1.5 ft

def test_court_is_found_again_after_the_camera_moves(cam_video_that_jumps): ...
    # find_again: new marks come from frames after the jump, and those views end up ok=True with a new lens

def test_no_court_means_no_positions(cam_video): ...    # read finds nothing on any frame -> every view ok=False, no error raised

def test_floor_and_pixel_are_opposites(cam): ...      # to_floor(to_pixel(p)) == p within 0.01 ft

def test_depth_error_grows_with_distance(cam): ...     # far corner floor_error > near sideline floor_error

def test_moved_camera_is_not_trusted(cam_video_that_jumps): ...
    # follow alone, before find_again: views after the jump have ok=False
```

- [ ] **Step 2:** Run `uv run pytest tests/test_camera.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `find_marks`: eight sharp frames spread over the game and both ends of the court, sent at full 1080p size. Carry every sure point to its neighbours with background matching, drop frames that disagree by more than 8 px (at 1920 wide), and move each floor point to the nearest crossing of painted edges within 8 px. If fewer than two frames per end agree, try eight more, up to three rounds. Then solve with `scipy.optimize.least_squares`: one position and `k1` shared by all marked frames; focal length and rotation per frame; soft-L1 loss, 2 px scale; several starting positions along the near sideline from 8 to 30 ft up. `follow` matches SIFT points with people masked out to the nearest marked frame, fits only pan, tilt, roll and focal length, then smooths forwards and backwards. `ok` is false when fewer than 40 points agree or projected court lines miss painted edges by more than 1.5 ft. Fill gaps up to 1 s.
- [ ] **Step 4:** Run again. Expected: PASS. Commit `feat: camera solve from floor and hoop`.

### Task 6: Codex checks on the ChatGPT plan

**Files:** Create `film/models/codex.py`, `tests/test_codex.py`

**Interfaces:**
- Produces:
  - `sheet(images: list[tuple[str, np.ndarray]], columns: int) -> np.ndarray` (labelled contact sheet)
  - `ask(prompt: str, images: list[Path], schema: type[T]) -> T | None` where `T` is a Pydantic model
  - `class PlanLimit(Exception): retry_at: datetime | None`; `class SignedOut(Exception)`
  - Schemas: `Anchors(frames: list[AnchorFrame])` with `AnchorFrame(frame, ball: Point | None, players: list[AnchorPlayer])` and `AnchorPlayer(id, team: Literal["light", "dark"], number, foot_x, foot_y, sure)`, `PlayLog(events: list[LoggedEvent])` with `LoggedEvent(frame, type, team, player, to_player, result, value, sure)`, `CourtPoints(points: list[CourtPoint])` with `CourtPoint(name, x, y, sure)`, `Scoreboard(home: str | None, away: str | None, home_score: int | None, away_score: int | None)`, `ShotCheck(shooter: str | None, made: bool | None, value: Literal[1, 2, 3] | None, passer: str | None, sure: bool)`, `Numbers(reads: list[NumberRead])` with `NumberRead(label: str, number: str | None)`, `Whistle(kind: Literal["foul","violation","out_of_bounds","timeout","unclear"])`

- [ ] **Step 1: Write the failing tests** using a fake `codex` program placed first on `PATH`.

```python
def test_reads_a_good_answer(fake_codex): ...
    # prints {"shooter":"B","made":true,"value":2,"passer":null,"sure":true} -> ShotCheck.shooter == "B"
def test_malformed_answer_is_retried_once_then_none(fake_codex): ...    # program called exactly twice
def test_plan_limit_raises_with_retry_time(fake_codex): ...
def test_signed_out_raises(fake_codex): ...
def test_api_keys_are_never_passed(fake_codex, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    ask("hi", [], Whistle)
    assert "OPENAI_API_KEY" not in fake_codex.last_env
def test_astra_is_named_every_time(fake_codex): ...    # arguments contain "-m", "gpt-6.3-astra"
def test_every_schema_is_strict(): ...                 # every object: additionalProperties false, all properties required, no free-form dicts
```

- [ ] **Step 2:** Run `uv run pytest tests/test_codex.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement with `codex exec -m gpt-6.3-astra --ephemeral --skip-git-repo-check -s read-only --output-schema <file> -o <file> -i <image>` in an empty temporary folder, prompt on standard input, 180 s limit, eight calls at a time, dropping to four, two and one whenever the plan pushes back. Name the model every time, because the owner's default is a different one. Find the program with `shutil.which`, since on Windows it is `codex.cmd`. Remove `OPENAI_API_KEY` and `CODEX_API_KEY` from its environment, so it can only use the plan. Task 11 makes the runner treat `PlanLimit` as "wait and retry" and `SignedOut` as "pause and tell the owner".
- [ ] **Step 4:** Run again. Expected: PASS. Commit `feat: Codex checks on the ChatGPT plan`.

### Task 7: Tracking and identity

**Files:** Create `film/vision/track.py`, `film/vision/identity.py`, `tests/test_track.py`, `tests/test_identity.py`

**Interfaces:**
- Consumes: `Detector` output, `View`, `to_floor`, `floor_error`, `Anchor`, `AnchorPoint`
- Produces:
  - `anchor_times(start_s, end_s, crowded: list[tuple[float, float]]) -> list[list[float]]` (groups of four, 1.5 s apart, 0.3 s in crowded spans, sharing one frame with the next group)
  - `chain(groups: list[list[Anchor]]) -> list[Anchor]` (one set of ids across groups, matched on the shared frame)
  - `pull(tracks, anchors, views) -> tuple[dict[int, list[Position]], dict[int, str]]` (joins and splits tracks so each follows one anchor id)
  - `follow_people(boxes: dict[float, list[Box]], ankles, views, colors) -> dict[int, list[Position]]`
  - `join(tracks, looks: dict[int, np.ndarray], sides, numbers) -> dict[int, int]` (old id to joined id)
  - `smooth(points: list[Position]) -> list[Position]`
  - `sides(colors, votes) -> dict[int, str]` (two shirt groups; the lighter is `home`; no colours are asked for)
  - `numbers(crops: dict[int, list[np.ndarray]], read: Callable[[list[np.ndarray]], list[str | None]], sides, roster: dict[str, set[str]] | None, spans) -> dict[int, str | None]`. `read` is passed in, so `vision` never imports `models`; Task 11 passes one that uses Codex

- [ ] **Step 1:** Port `PlayerTracker`, `referee_or_player` and `jersey_color` from ClutchMetrics `basketball_pipeline.py`, and `decide_numbers` and `split_swapped_tracks` from `jersey_numbers.py`.
- [ ] **Step 2: Write the failing tests.**

```python
def test_players_who_cross_on_screen_but_not_on_court_keep_their_ids(): ...
    # boxes overlap 80% for 10 frames while court positions stay 6 ft apart -> 2 ids, no swap
def test_jump_does_not_throw_a_player_backwards():
    # both ankles rise 60 px for 0.5 s
    assert max(moved_ft(track)) < 1.5 and any(not p.on_floor for p in track)
def test_anchor_undoes_a_swap(): ...                          # tracks swap at 3.0 s, anchors at 1.5 and 4.5 disagree -> split at 3.0 +/- 0.3 s
def test_unsure_anchor_never_overrides_a_clean_track(): ...
def test_anchor_adds_a_player_the_detector_missed(): ...       # filled between anchors as seen=False with larger error
def test_ids_carry_across_requests(): ...                      # shared frame lines up W2 in one group with W4 in the next
def test_track_works_with_no_anchors(): ...                    # Astra unavailable -> tracks still returned
def test_long_absence_joins_when_look_and_side_match(): ...       # gone 6 s, reappears 30 ft away -> joined
def test_impossible_speed_is_never_joined(): ...                  # 40 ft in 0.5 s -> not joined
def test_one_player_is_never_in_two_places(): ...                 # overlapping tracks -> not joined
def test_same_number_on_both_teams_stays_separate(): ...          # home 12 and away 12 -> two players
def test_number_not_on_the_roster_is_unknown(): ...               # reads of 84, roster {12, 23} -> None
def test_without_a_roster_three_agreeing_reads_are_needed(): ...
```

- [ ] **Step 3:** Run `uv run pytest tests/test_track.py tests/test_identity.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement. Matching cost is half box overlap and half court distance, where 6 ft apart costs the full half. The foot point is the lower ankle, or box bottom when ankles are missing, which adds 1 ft of error. A jump is both ankles rising together against the camera's motion; positions run straight from take-off to landing. Smoothing is a forward and backward Kalman filter limited to 28 ft/s. `join` uses a colour histogram of the upper body, number and side, with no distance limit except 28 ft/s. Anchor numbers count as reads too, and unsure ones as half. Number crops go to `read` 40 at a time, up to 10 sharp crops per track, tracks with a clear answer first.
- [ ] **Step 5:** Run again. Expected: PASS. Commit `feat: tracking and identity`.

**Amendment, 2026-12-24 (the owner: rely on Astra and the small models for everything). This wins over the text above.**
- Astra's anchors decide who is who: which id a player has, the side, the jersey number, and player or referee. Do not port or write shirt-colour grouping, colour-histogram looks, a referee classifier, or a separate number-reading pass over crops. The local tracker only connects one anchor to the next.
- `sides(anchors) -> dict[str, str]` and `numbers(anchors, sides, roster) -> dict[str, str | None]` are votes over the anchors' own reads per id. An unsure read counts half. The roster rule, the three-reads rule without a roster, and "same number on both teams stays two players" stay as tested.
- `join(tracks, sides, numbers) -> dict[int, int]` handles a player who left the picture, using side, number and possible speed only. Two players who cannot be told apart stay separate and unnamed, never guessed.
- Drop `looks`, `colors`, `votes`, `crops` and `read` from every signature. Rename `test_long_absence_joins_when_look_and_side_match` to `..._when_number_and_side_match`.
- `test_track_works_with_no_anchors` stays for a stretch where Astra returned nothing: tracks come back with side and number unknown.
- Kept because it is arithmetic, not judgement: court positions, matching cost, jumps, smoothing, the speed limit.

### Task 8: Ball path in 3D

**Files:** Create `film/vision/ball.py`, `tests/test_ball.py`

**Interfaces:**
- Consumes: ball and rim `Box`es, `Position`s, `View`, `to_pixel`
- Produces:
  - `choose_path(candidates, views) -> list[tuple[float, float, float, bool]]` (t, px, py, seen)
  - `segment(path, people: dict[int, list[Position]], rims) -> list[Segment]`
  - `@dataclass Segment: start: float; end: float; state: str; holder: int | None; start_at: Contact | None; end_at: Contact | None`
  - `@dataclass Contact: kind: Literal["hands","floor","board","rim"]; xyz: tuple[float, float, float]; err_ft: float`
  - `fly(points, start_at, end_at, views, rate=1.0) -> list[BallPoint]`
  - `sounds(video: Path, start_s, end_s) -> list[tuple[float, Literal["thump","whistle"]]]` (empty when there is no soundtrack)
  - `ball_track(candidates, anchors, sounds, people, rims, views, rate=1.0) -> list[BallPoint]`

- [ ] **Step 1:** Port `link_ball_path`, `fill_ball_gaps` and `printed_ball_pair` from ClutchMetrics, replacing its camera path with our `View`s.
- [ ] **Step 2: Write the failing tests** with a made-up shot from `(22, 30, 8)` to the left rim, seen by Task 5's camera with 1.5 px of error.

```python
def test_shot_tied_at_both_ends_is_right_in_the_middle(shot):
    pts = fly(shot.pixels, shot.hands, shot.rim, shot.views)
    assert max(dist(p, shot.truth(p.t)) for p in pts) < 1.5

def test_flight_with_one_loose_end_has_no_height(shot):
    pts = fly(shot.pixels, shot.hands, None, shot.views)
    assert all(p.z is None and p.err_ft > 3 and not p.seen for p in pts)

def test_slow_motion_uses_the_playback_rate(shot_at_half_speed): ...   # rate=0.5 -> still under 1.5 ft
def test_bank_shot_is_two_flights_joined_at_the_board(bank): ...
def test_ball_printed_on_a_banner_is_ignored(banner): ...
def test_gap_over_two_seconds_is_a_guess(gap): ...
def test_anchor_ball_picks_the_right_candidate(two_orange_spots): ...
def test_thump_sharpens_a_bounce_time(dribble): ...            # bounce within 0.03 s of the sound
def test_silent_video_still_works(silent): ...
```

- [ ] **Step 3:** Run `uv run pytest tests/test_ball.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement. `fly` solves start point and velocity with gravity 32.17 ft/s² scaled by `rate`, fitting pixels (2 px) and contacts (their own error). Held: 3.5 ft up at the holder. Dribble: touches the floor at each low point, moved to a thump within 0.1 s when there is one. `sounds` uses sudden rises in low-frequency energy for thumps and a steady 2 to 4.5 kHz tone for whistles. A flight with a loose end gets `z=None`.
- [ ] **Step 5:** Run again. Expected: PASS. Commit `feat: ball path in 3D`.

**Amendment, 2026-12-24 (the owner: rely on Astra and the small models for everything). This wins over the text above.**
- Where Astra marked the ball in an anchor, that is where the ball is, and who holds it is who Astra says. The small ball model fills in the frames between. Do not port `printed_ball_pair`: a ball printed on a banner is ruled out because the path must pass through Astra's marks. `test_ball_printed_on_a_banner_is_ignored` stays, now with anchors given.
- `ball_track`'s `rims` are the known court rims (5.25, 25, 10) and (78.75, 25, 10) placed by the camera, not detected boxes. The rim model found no rim in 60 real frames.
- The ball is searched at most 30 times a second, and a frame that was not searched has no candidates entry. That is different from an empty one.
- Kept because it is physics, not judgement: height from a flight tied at both ends, and sound times.

### Task 9: Events and possessions

**Files:** Create `film/domain/events.py`, `film/domain/possessions.py`, `tests/test_events.py`

**Interfaces:**
- Consumes: `Position`, `BallPoint`, `Track`, `shot_value`, `load` from `tests/play.py`
- Produces:
  - `find_events(people, ball, tracks, rims) -> list[Event]`
  - `possessions(events, people, ball) -> list[Possession]`
  - `reconcile(rules: list[Event], logged: list[Event]) -> list[Event]` (same type and side within 1.5 s is a match, and a foul Astra logs is a `whistle` event: keep the rule's time and place, raise confidence; anything in only one list is doubtful)
  - `doubtful(event) -> str | None` (the question for a second look, or None)
  - `apply_check(event, answer: ShotAnswer) -> Event`, where `ShotAnswer` is a domain dataclass with the same fields as `ShotCheck`

- [ ] **Step 1:** Port the holder, pass, steal, shot and made rules from ClutchMetrics `match_events.py`, in feet, working on court positions instead of pixels.
- [ ] **Step 2: Write the failing tests.**

```python
def test_the_hand_traced_play():
    ev = find_events(*load("hazen_352.json"))
    shot = [e for e in ev if e.type == "shot"][-1]
    assert (shot.result, shot.value, number(shot)) == ("make", 2, "23")

def test_defender_brushing_the_ball_is_not_the_shooter(): ...   # 0.1 s touch before release
def test_two_teammates_side_by_side_is_not_a_pass(): ...        # under 6 ft apart
def test_miss_then_catch_is_a_rebound_not_a_steal(): ...
def test_offensive_rebound_keeps_the_possession(): ...
def test_make_ends_the_possession_and_flips_offense(): ...
def test_shot_near_the_line_is_doubtful(): ...                  # within 3 ft
def test_unsure_check_is_left_out(): ...                        # still unsure after a second look -> needs_review, game finishes
def test_fixed_event_is_never_changed(): ...
def test_both_agree_keeps_the_exact_time(): ...                 # logged 0.8 s late -> event time is the rule's
def test_foul_only_astra_saw_is_kept_for_a_second_look(): ...
```

- [ ] **Step 3:** Run `uv run pytest tests/test_events.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement. Astra logs each possession from frames at 2 a second, with track letters drawn on the players. An event is doubtful when only one source saw it, the ball was unseen for over 0.5 s around it, the player is unknown, the shot is within 3 ft of the line, or make and miss both fit. These drawings and requests are built in Task 11; this task holds the rules. Checks use 12 frames from 1.5 s before to 2 s after, with a letter drawn on each player.
- [ ] **Step 5:** Run again. Expected: PASS. Commit `feat: events and possessions`.

### Task 10: Web app: games, Replay, Review

**Files:** Create `film/api/app.py`, `tests/test_api.py`, and under `web/`: `src/api.ts`, `court.ts`, `clock.ts`, `pages/Games.tsx`, `Replay.tsx`, `Review.tsx`, with `court.test.ts` and `clock.test.ts`

**Interfaces:**
- Consumes: Task 2 types, Task 3 tables and store. Built against `hazen_352.json` until Task 11.
- Produces:
  - `POST /api/games` (resumable 8 MB pieces), `GET /api/games`, `GET /api/games/{id}` (with progress per step)
  - `GET /api/games/{id}/video` (byte ranges)
  - `GET /api/games/{id}/possessions`, `GET /api/possessions/{id}/replay`, `PUT /api/events/{id}`
  - Replay JSON: `{start, end, offense, players: [{track, number, side, path: [[t, x, y, err, seen, imgx, imgy]]}], ball: [[t, x, y, z|null, state, holder, seen]], events: [...]}`
  - `at(path, t)` in `clock.ts`: position at a time, never past the ends
  - `project(view, x, y, z)` in `court.ts`

- [ ] **Step 1: Write the failing tests.** API: a byte range returns 206 with the exact bytes; an interrupted upload continues from the last piece; a fix saves the old and new value; another team's game returns 404; a file name such as `../../x` never leaves the data folder. Web:

```ts
test('position follows the video time', () => {
  expect(at([[1, 0, 0], [2, 10, 0]], 1.5)).toEqual([5, 0])
  expect(at([[1, 0, 0], [2, 10, 0]], 9)).toEqual([10, 0])
})
test('above view keeps court proportions', () => { /* 84 by 50 within 1% */ })
```

- [ ] **Step 2:** Run `uv run pytest tests/test_api.py -v` and `npm --prefix web test`. Expected: FAIL.
- [ ] **Step 3:** Implement the API. It listens on `127.0.0.1` only. Generate `api.ts` types from its OpenAPI file with `openapi-typescript`.
- [ ] **Step 4:** Implement the pages, moving the mockup's drawing, camera angles, routes and colours into `court.ts`. Replay draws on `requestVideoFrameCallback` using `metadata.mediaTime`. Marks fade as `err` passes 3 ft or `seen` is false. Games needs only a dropped file: work starts by itself. Review is optional and shows the clip, the question and one-click answers.
- [ ] **Step 5:** Run both suites. Expected: PASS. Open the traced play in headless Chrome, adapt `mockups/render.mjs`, and check that views, stepping, following a player and all three pages work. Commit `feat: web app with replay`.

### Task 11: A whole game on the Windows PC

**Files:** Create `film/pipeline/steps.py`, `film/__main__.py`, `scripts/setup.ps1`, `README.md`, `tests/test_whole_game.py`

**Interfaces:**
- Consumes: everything above
- Produces: `STEPS: list[Step]` in the order `prepare, detect, court, camera, anchors, track, identity, ball, log, events, checks, replay` (`court` finds marks and solves once per game; `camera` follows and calls `find_again` per chunk; crowded spans for anchors come from overlapping boxes in `detect`); commands `film serve` and `film run <game>`

- [ ] **Step 1: Write the failing test:** a made-up 70 s game (three chunks, painted rectangles as players, fake detector and fake Codex) goes from upload to a replay JSON. Track ids carry across chunk edges, and a possession that spans two chunks appears once.
- [ ] **Step 2:** Run `uv run pytest tests/test_whole_game.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `steps.py`, and extend `runner.py` so steps that wait on Astra run in their own threads. Anchors and the play log run beside detection, since they wait on Astra and not on this computer. Detection for the next chunk runs while the current chunk is tracked. Finished possessions appear in the app at once. Doubtful events are checked shots first.
- [ ] **Step 4:** Run the full suite: `uv run pytest -q && npm --prefix web test`. Expected: PASS.
- [ ] **Step 5:** `setup.ps1` installs uv, ffmpeg, Codex CLI and the project for the current user, and downloads the models. The owner signs in to Codex on the PC.
- [ ] **Step 6:** On the PC, add the public Hazen game and touch nothing else. Done when the game finishes, survives one deliberate stop and restart, and Replay plays any possession in time with the video. Fix what breaks, with a failing test first.
- [ ] **Step 7:** Commit `feat: whole game from video to replay`, then write plan 2.
