# Film room: technical design

Date: 2026-12-24. Status: approved by the owner on 2026-12-24, with one change: **version one spends nothing**. It runs on the Windows PC and existing subscriptions, as described in section 0. The hosted setup in section 9 comes later and needs its own yes. No product code exists yet.
Mockup: `~/hoops/mockups/index.html` (approved direction: replay screen in time with the video, drawn like a coach's clipboard).

## 0. Version one: no spending
Where this section differs from the rest of the document, this section wins.

| Part | Version one | Later, hosted |
|---|---|---|
| Runs on | The Windows PC, one game at a time | Modal, many at once |
| Records | SQLite file | Postgres |
| Video and results | Folders on the PC | Cloudflare R2 |
| Sign-in | None, one team. Every record still carries its team | Clerk, many teams |
| Finding players and ball | Two small RF-DETR models on the PC's AMD graphics, through ONNX Runtime and DirectML | Same models on rented cards |
| Anchors, play log, second looks | Astra through Codex, on the ChatGPT plan | Astra through the API, or a cheaper model where it does as well |
| Geometry, possessions, stats | Code | Same |
| Writing insights and packets | Claude through Claude Code | Claude API |

The code is the same in both. Only the small wrappers for storage and models change.

**Astra leads, specialists fill in, code decides.** The owner asked for the pipeline to be built around what Astra does best, without optimising for cost yet.

| Job | Who does it | Why |
|---|---|---|
| Find the court | Astra, then code sharpens the points | Tested: no clicks needed |
| **Anchors:** who is where, about every 1.5 s | Astra: all ten players, team, number, feet, ball | Tested: finds hidden players and keeps identities across frames |
| **Motion between anchors**, 15 to 30 times a second | RF-DETR detector and tracker | Astra takes about 9 s a frame, far too slow for every frame |
| Exact geometry: camera, court feet, ball height, jumps | Code | The published weak spot of Astra: its 3D reconstruction error is about 2.3 times a specialist's |
| Contacts: bounces, rim, whistle | Code, from the soundtrack and the ball path | OpenAI's own demo used hit sounds to rebuild a tennis ball's 3D path |
| What happened, and who did it | Astra's log. Tracking gives the place and the paths | Scored on two unseen minutes: the log alone was right more often than the log joined with code rules, so the rules are gone. Where Astra was not sure, it looks again at more frames |
| Every number in the stats | Code | Models do not count |

**How anchors work.** Four full-size frames go in one request, 1.5 s apart, and requests overlap by one frame so identities carry on. Each anchor pulls the local tracks to the right player and settles swaps. Points Astra marks unsure count for less. Where players bunch up or a track breaks, extra anchors are requested at 0.3 s spacing. Requests run side by side.

**What the evidence says about Astra**

| Finding | Source |
|---|---|
| All 10 players found in each of 3 frames checked, middle miss 11 px on a 1,708 px wide picture. The 11 points it was sure of were within 20 px. Hidden players missed by up to 60 px, and were marked unsure. Ball found in all 4 frames. 35 s for the request | Our test, against hand-marked positions, one possession |
| It read the shooter as #20 where we read #23, and may have swapped two defenders who stood together | Same test. So numbers still need votes over many frames |
| Object detection 89.1, against 78.4 for the reference model. Text reading 98.1, human 98.0 | GPT-6 Astra, arXiv 2609.35718, Sep 2026 |
| Finding when something happens in a video: 38.6, against 35.9 for the specialist. So its event times are rough, and code sets the exact time | Same paper |
| Body pose 75.2 against 83.6, video outlines 84.5 against 91.0, depth error 0.63 against 0.44 | Same paper. Specialists stay better here |
| On basketball it kept identities across plays and substitutions at one frame a second. The testers advise a local detector and tracker between Astra's frames | Roboflow, Sep 2026, no accuracy figure given |
| It can miss brief events, fast motion and small text, and may inspect only parts of a recording | OpenAI's help pages, as reported by Youth Sports HQ, Dec 2026 |
| No official video or spatial scores exist for 6.3, and no basketball benchmark | OpenAI's launch post and docs, checked 2026-12-24 |

The paper and Roboflow tested GPT-6 Astra. 6.3 adds motion and sound, and has no published scores for this work.

**Later:** through the API, Astra can ask our own code for any moment, frame rate and close-up. That fits rewatching well. Codex on the ChatGPT plan takes still images, so version one chooses the frames itself.

**Tactics and game plans come later.** Every play, position and clip is saved in a form Astra can search, so it can answer coaching questions once there is enough data. Nothing in the pipeline has to change for that.

**What we take from existing work**

| Source | Take | Leave |
|---|---|---|
| [ClutchMetrics](https://github.com/raghav1210gupta/ClutchMetrics) | Its two trained detectors (ball, player, referee; number, rim). Tracking with camera motion, choosing the ball path, referee votes, jersey voting and roster rules, track swaps, and rules for holder, pass, steal, shot and make | Website, Firebase, FIBA sizes, the Qwen number reader (needs an NVIDIA card), its automatic court finder (13 to 16 m off in a new gym) |
| [CourtIntel](https://github.com/Kidusr/courtintel) | Reading video in chunks, H.264 writing, saved detections, quality notes, team spacing and fast-break measures, tests | Its detectors and court finder, and its drive direction rule, which counts any sideways movement as a drive |
| Our mockup | Court drawing, camera angles, routes, playback clock | Its made-up data |

ClutchMetrics reports 12 of 12 baskets with the right value over 3 minutes of an unseen game, 90% of jersey numbers right, and ball detection (AP50) of 0.69 on international video and 0.71 on college. Those are its own figures, on broadcast video. Its full pipeline takes about 10 minutes on an NVIDIA L4 card per minute of video, so we do not copy its slow parts.

**Nothing to click.** The owner adds a video and gets a finished game. This replaces every place below that asks for a click or a set-up step.
- **Court:** Astra finds the lane corners, court corners, free-throw circle and backboard on about eight frames spread over the game. Points it is unsure of are dropped, the rest are moved to the nearest painted edge, and the frames must agree with each other. Tested on two frames of the public clip, 37 seconds each: its sure points were 0.4 to 6.5 pixels from hand-read ones on an 854-pixel-wide picture. Its unsure ones were up to 17 off. A floor map built from its lane points put the top of the free-throw circle 0.3 to 0.4 ft from its true place, and the far court corner 1.3 ft.
- **If the court is not found,** the system tries other frames. If that fails, that stretch plays as video only, with no invented positions.
- **Teams and numbers:** colours come from the shirts, team names and score from the scoreboard when there is one, and jersey numbers from the video. The owner's team is the one that appears in most games. Player names are optional.
- **Doubtful plays:** Astra gets a second look from different frames. If it is still unsure, the play is marked "unsure" and left out of the stats. Review is there for a coach who wants to correct something, and nothing waits for it.

**Simplified for version one**
- Astra gets sheets of still frames, not video files. Codex accepts images directly, so nothing depends on the video plugin working on Windows.
- Player outlines (EdgeTAM) wait. Crossings that code cannot settle go to Astra, then Review.
- Upload, Replay and Review have screens first. The other screens follow in the later plans.

**What we add:** a full camera solve with the hoop, ball height, planted feet and jumps, uncertainty on every position, the replay, Review, and the coaching tools.

**Honest limit:** the PC has no NVIDIA card. We do not know how long a game takes on it, and it may be slow. Work is saved every 30 seconds of video, plays appear in the app as they finish, and the hosted version is the answer if it is too slow.

## 1. What we are building, and why

A hosted product for basketball teams, starting with one high school. A coach uploads a game video. It gives back:

1. **A replay of every play, on offense and defense**, drawn as a coach would draw it: circles, X's and lines on a court you can view from any angle, running on the same clock as the video.
2. **Stats that can be trusted**, each one linked to the clips behind it.
3. **Insights across all past games** that help plan the next one.
4. **The film work an NBA staff does by hand**: opponent scouting, clip tagging, self-scouting, and short film sessions for players. Section 6 covers it.

It is built as a product from the first line of code: many teams, each with its own private data, on services that grow with use. The first team is the owner's local high school.

**Goals**
- Replay and video always show the same moment.
- Who, what and where for every possession of a game.
- A finished game about 30 minutes after the upload ends, for about $11.
- Any model or service can be swapped without touching the rest of the code.

**Not in this version:** 3D player figures, live tagging during a game, payments, phone app.

**It fails if** it shows confident wrong stats, if a coach has to fix most plays by hand, or if the diagram and video drift apart.

## 2. Facts this design rests on

| Fact | How we know |
|---|---|
| Astra can watch video on the ChatGPT plan with no API key, through the `video-tool` plugin in Codex CLI 0.178.0 on the Mac | Tested on two clips |
| A 10-second game clip took 62 s and about 197,000 input tokens, 178,000 of them cached | Measured once |
| Astra got the layup, the make and four or more jersey numbers right on that clip, and left the unreadable shooter number blank | Checked against the frames by eye |
| Lane corners plus background matching can map the floor. The far court corner, not used in a four-point fit, landed about 1 ft from its true place. Nine more frames over 4.5 s then lined up with 290 to 665 matched points each | Measured on the public clip |
| Shooter #23's number, unreadable at the shot, is readable about 1.5 s later | Seen in the frames |
| The Windows PC has a Ryzen 7 255, Radeon 780M graphics, 62 GB memory, 295 GB free, and no NVIDIA card | Checked on the PC |
| The Mac is an M1 Pro with 16 GB memory and about 19 GB free | Checked |

**Not known yet:** how often the ball is found on high school video, and how well each video model logs basketball. The design handles both by marking doubt and sending it to Review, and by keeping models replaceable.

**What we tested for 3D, on the public clip at 854 x 480**

| Test | Result | What it means |
|---|---|---|
| Solve the camera from floor points only | Predicted rim about 5 px off, backboard about 70 px wide instead of 82 | The floor alone does not fix the camera |
| Solve it from floor and hoop together | Average miss 3.6 px; points left out missed by 0.6 to 8.3 px | Better, not good enough yet. The points were read by hand from a small picture |
| Hold the camera in one place and only pan, tilt and zoom | Middle error 0.4 to 0.9 px, against 0.3 to 0.5 px for a free fit | One camera position per game is a fair assumption for this footage |
| One pixel of error at a player's feet | 0.04 to 0.06 ft sideways, 0.14 to 0.46 ft in depth | Depth is the weak direction. Use the 1080p original |
| Ball path from the picture and gravity only | Fits the picture to 0.7 px, yet its depth is uncertain by 11 to 36 ft | A path can look perfect on the video and be badly wrong on the court |
| The same path, tied to the shooter's hand, backboard and rim | Uncertainty 0.1 to 1.2 ft | The ball must be tied to things it touches |
| The same path with the hand left out | Release landed about 6 ft from the shooter | Both ends of a flight need a tie |
| Playback speed | Every frame is doubled, and gravity fits only at about half speed | This clip is in slow motion. Speeds and times taken from it are wrong unless corrected |

The ball test covers one layup, marked by hand. The small uncertainty assumes the contact points are right, so it is not a measured accuracy.

**Published results that shaped the design.** None is on high school video, so none is a promise.

| Source | Result |
|---|---|
| CourtNet, NBA broadcasts, Dec 2026 | Players: average error 1.0 ft, against 2.0 ft for a standard detector with a court map. Ball in 3D: average 2.0 ft. It rises from 1.8 to 3.0 ft when the ball is not detected |
| Volley3D, volleyball | Tying flights to player contacts: 0.9 to 1.2 ft error, against 5.1 ft for an older method. Handling jumps cut the depth error from 3.4 to 0.75 ft |
| Field Converter, soccer | Projecting a leg joint to the ground: 1.6 ft error. Correcting it over time: 0.3 ft |
| ARC-SORT, several sports | Joining broken tracks by appearance, with no limit on movement, raised the tracking score (HOTA) from 79.2 to 84.1 |
| McByte++, several sports | Adding player outlines, re-recognition and later joining took the same detections from 62.1 (ByteTrack) to 81.5 |
| WASB ball finder, basketball test set | F1 of 81 to 83. The ball is still missed or wrong often |

## 3. Approaches considered

**How to read the video**

| Approach | For | Against |
|---|---|---|
| A. Video model only | Least code | Cannot give exact positions many times a second, so no replay |
| B. Tracking only | Exact positions | Weak at knowing what happened: passes, screens, fouls, turnovers |
| **C. Both, joined by time (chosen by the owner)** | Each covers the other's weakness, and disagreement shows us what to check | More parts to build |

**Where to run it.** The owner's rule: cost and speed decide.

| Approach | For | Against |
|---|---|---|
| A. The owner's Mac and PC, with subscriptions | No bill per game | One game at a time, likely overnight, and it cannot serve other teams |
| **B. Hosted, with graphics cards rented by the second** | Many clips at once, no cost when idle, same setup for 1 or 500 teams | About $11 a game |
| C. Our own always-on servers | Cheapest at very high volume | Pays for idle time, more to run |

## 4. How a game moves through the system

```
1 prepare -> 2 map court -> 3 track -> 4 identify --+
         \-> 5 watch: log every possession  ----------+-> 6 combine -> 7 rewatch -> 6 combine -> 8 stats -> screens
                                                                       (doubtful plays only)
```

**A game is split into possessions and short stretches that are processed side by side.** That is where the speed comes from. Each stretch overlaps its neighbours by 2 s so tracks can be joined afterwards.

Each step is a function that reads saved results and writes its own. Results are stored under the step's name, its code version and its inputs, so a repeated or retried step is safe and costs nothing extra. Steps 2 to 4 and step 5 run at the same time. Step 6 picks the doubtful plays, step 7 rewatches only those, and step 6 runs once more. There is one rewatch round, then Review.

If a stretch fails, it is retried twice, then marked failed. The rest of the game still finishes, and the coach sees which part is missing.

### The clock
Every time in the system is **seconds from the start of the original video, taken from each frame's own timestamp**. Never frame number divided by frame rate. While building the mockup, sampling with ffmpeg's `fps` filter shifted frames by a quarter of a second, which is enough to break the sync. Clips store their start time, and Astra's clip times are converted once, on arrival. The 720p copy must keep the original timestamps, including a start that is not zero; a test compares the two files.

### Step 1. Prepare
- Make an H.264 copy at 720p for the browser and the video model. Keep the original for detection, because the ball and jersey numbers need the detail.
- Cut 60 s clips that overlap by 10 s for the video model.
- Find long breaks (halftime, timeouts) cheaply and locally: few people on the floor and little movement, checked once a second. Tracking and the video model both skip them. When unsure, keep the footage.

### Step 2. Solve the camera
The goal is a full camera, not just a floor map, because the ball and jumping players are above the floor.

1. **Mark once per gym and camera spot.** You click known points on about three frames: lane, baseline, sideline and three-point line, plus the backboard corners and rim. The builder refines each click to the nearest painted edge.
2. **Solve one camera for the game:** one position and one lens, using points and lines from all marked frames together. Each frame then gets only pan, tilt and zoom.
3. **Follow it between marked frames** using fixed background features with people masked out, then line the projected court lines up with the painted ones so error does not build up.
4. **Smooth pan, tilt and zoom over time**, forwards and backwards, since we have the whole game.
5. **Check it on points it was not given.** Floor points within 1.5 ft, rim within 0.5 ft. A frame that fails is marked "no map" and filled from its neighbours for gaps up to 1 s.

If the camera moves to a new spot, mark three more frames. For video held by hand in one place, the position may also drift slightly from frame to frame. Video that walks around is out of scope.

Court model: 84 x 50 ft, three-point line 19 ft 9 in, lane 12 ft, rim at 10 ft. Sizes are stored per gym, because some school courts and backboards differ.

**Playback speed.** Check for doubled frames, and check the speed of falling balls against gravity. Slow-motion stretches are flagged and given a corrected game time for speeds and flight paths. The replay still follows the video's own time.

### Step 3. Track
**Players: a quick pass on everything, a careful pass where it is hard**

1. **Find:** RF-DETR on the 1080p original. 15 frames a second.
2. **Follow:** BoT-SORT using step 2's camera motion. Matching uses court position as well as the picture, so two players who overlap on screen but stand 6 ft apart stay separate.
3. **Careful pass:** where tracks cross, merge or vanish, rerun that stretch at full frame rate with player outlines (EdgeTAM, as McByte++ does).
4. **Join over the whole possession:** link broken tracks by appearance, jersey number and team, using what happens later as well as before. Do not reject a link just because the player moved far while out of sight. Reject it only if it needs an impossible speed or puts one player in two places.
5. **Remove non-players:** referees by shirt, and coaches, bench and crowd by staying off the court.

**Where a player stands**

1. A small pose model finds the ankles. The planted foot gives the floor point. The bottom of the box is the fallback when feet are hidden.
2. **Jumps:** when both feet leave the floor, do not project them, because that throws the player several feet backwards. Carry the position from take-off to landing.
3. **Hidden feet:** estimate from the head and that player's known height on the court, with a larger uncertainty.
4. **Smooth on the court, not on the screen,** forwards and backwards, with human limits on speed and turning.
5. **Every position stores its uncertainty in feet.** The replay fades marks as it grows, and stats that depend on exact position skip those above 3 ft.

**Ball: detection, contact and physics together**

1. **Detect** at the full frame rate. Two finders run on enlarged crops: RF-DETR and WASB, which uses several frames at once. Keep several candidates per frame rather than one.
2. **Choose the path** that makes sense over the whole possession, not the best guess in each frame.
3. **Split it into states:** held, dribbled, passed, shot, loose, unknown. Changes happen at contacts: hands, floor, backboard, rim.
4. **Place it in 3D by state:**
   - Held: at the holder's hands.
   - Dribbled: between the hand and the floor, touching the floor at each bounce.
   - Passed: a gravity path tied to the passer's hands and the catcher's hands.
   - Shot: a gravity path tied to the shooter's hands and to the rim or backboard, with a new path after each bounce.
5. **Never place a flight in 3D from the picture alone.** If one end has no contact, draw it as a guess with no height.
6. **The video model helps the ball, not only the events.** Its "4 passes to 12" tells the path finder which contacts to look for when the ball is hidden.

Gaps up to 2 s are filled along the path. Longer gaps are drawn faded as guesses.

### Step 4. Identify
- Team from shirt colour, set once per game.
- Read jersey numbers from the sharpest crops of each track. Only numbers on the roster count. A track takes a number when it has at least three agreeing reads and twice the votes of the runner-up. Astra reads the crops the number reader cannot.
- Two people on one team can never share a number at the same moment.
- Anything else shows as "?" rather than a guess.

### Step 5. Watch
A fast, cheap video model (Gemini 3.8 Flash, at 2 frames a second) logs every clip as JSON checked against a fixed schema: possessions, passes (from, to), dribble drives, screens, shots (two, three or free throw), assists, rebounds, steals, blocks, turnovers, fouls, substitutions, the score whenever it can be read, and the defense (player-to-player, zone, or full-court press).

All clips are sent at once, within the provider's rate limit. Using Astra for this pass would cost about $18 a game in input alone, against about $3 for Flash. Astra is kept for step 7, where its judgement matters most.

### Step 6. Combine
- Match the video model's events to tracks by time (within 1.5 s), team, number and distance to the ball.
- Astra's log is the only source of plays (changed 2026-12-25). What it is sure of is accepted, with the shirt number it read, even when no circle carries that number. Unsure or incomplete: rewatch. Still unclear: send to Review.
- **Where** comes from tracking. **What happened** comes from the video model.
- **Shot value:** Astra's log says one, two or three. When it does not or is not sure: a rewatch, then Review.
- **Score check:** wherever the score is readable, the points must add up. A mismatch sends that stretch to Review. Videos with no visible score use the scorebook's quarter totals instead.
- **Your fixes are stored separately and always win**, including after a step runs again.

### Step 7. Rewatch
For each doubtful play, and any shot where the two sources differ, GPT-6.3 Astra gets a short clip with track letters drawn on the players and is asked "which letter shot, did it go in, who passed?" A published test found that marking the player raised shooter accuracy from 85% to 97% with another model.

### Step 8. Stats
Plain code computes every number from saved events. No model ever writes a number.
- Per player and team: points, shooting by zone, free throws, effective FG%, rebounds, assists, steals, blocks, turnovers, minutes.
- Per lineup and play type: possessions and points per possession.
- **Unclear plays are left out of the stats**, and every stat affected says so, for example "14 points, 2 plays to check". Clearing Review updates it at once.
- Anything under 50 possessions or 20 shots is shown as "too few".

**Play types**, kept to ones that can be defined exactly: transition (shot or turnover within 8 s of gaining the ball), pick and roll (a screen for the ball holder, who then drives, shoots or passes within 4 s), post-up, isolation, off a cut, spot-up, putback, inbound play, and other. Code assigns them from saved events and positions. Zone and press come from the video model, and must hold for the whole possession to count.

## 5. Insights
Code runs a fixed set of comparisons across games: shot zones, lineups, play types, press and zone defense, opponent habits. Claude receives only those results and writes them up. Each insight must name its sample size and link to its clips. If the numbers in the text do not match the results it was given, it is thrown away.

The question box works the same way: Claude picks from the available queries, code runs them, and Claude explains the answer.

## 6. The coaching staff's work
The owner shared how NBA teams scout. Every item below runs on the plays, positions and clips the system already saves.

| What NBA staff do | What the system does | You still do |
|---|---|---|
| Tag every possession by hand | Tags them from the video, with clips | Answer the doubtful ones |
| Watch an opponent's recent games over two weeks | Reads every opponent game you load, in a queue | Get the opponent's video |
| Write a 4 to 8 page scouting packet | Drafts it: players to stop, favourite spots, strong hand, main actions, defense, after-timeout and inbound plays, suggested matchups | Edit and decide the plan |
| Audit their own team weekly | Shows which actions gain and lose points, what opponents could predict, and what changed | Choose what to practise |
| Cut 8 to 30 minutes of film for players | Builds a playlist for the team or one player, with the drawings and a caption, mixing good and bad clips | Reorder, remove, talk it through |
| Scout in person | Not replaced. Communication, body language and effort away from the ball need a person | Add notes, which appear in the packet |

**Rules**
- Every claim in a packet opens the clips behind it and shows how many times it happened. One or two games of an opponent is a small sample, so habits are worded as "3 of 4 times", never as a rule.
- The strong hand comes from drives and dribbles where the hand is visible. After-timeout plays are the first possession after a break found in step 1.
- Named sets such as Horns are found by matching player starting spots to shapes you draw or confirm once.
- Tagging happens after the game, from the video. Tagging live is a later project.

**Two screens are added:** Opponent (the packet) and Film session (the playlist). They need mockups and the owner's approval before they are built.

## 7. Saved data

Postgres for records, object storage for videos and step results. Every row belongs to a team. The database itself refuses to return another team's rows, so a coding mistake cannot leak them. Positions and ball paths are stored as one compact file per possession, because a game has several hundred thousand of them and the replay always loads a whole possession.

| Table | Holds |
|---|---|
| `teams`, `members`, `games`, `players` | Who may see what, date, opponent, gym, colours, rosters |
| `courts`, `court_marks` | Court size per gym, clicked floor points |
| `cameras`, `frame_maps` | Camera position and lens per game; pan, tilt, zoom, error and playback speed per frame |
| `tracks` | Track, team, player, confidence |
| `positions` | Track, time, court x/y, image x/y, uncertainty in feet, on floor or in the air, seen or guess |
| `ball` | Time, x/y/height, uncertainty, state, holder, contact at each end, seen or guess |
| `possessions` | Start, end, offense, result, lineups, play type, defense type |
| `events` | See below. Passes also store receiver and end point; shots store passer and rebounder |
| `scores` | Time and score read from the video |
| `fixes` | What you changed, old value, new value |
| `reports`, `playlists`, `notes` | Scouting packets, film sessions, and what you saw in person |
| `runs` | Step, version, inputs, state, time taken, cost in dollars |

```json
{"t": 1.75, "type": "shot", "value": 2, "result": "make", "team": "white",
 "track": 7, "player": 23, "x_ft": 4.2, "y_ft": 20.7,
 "confidence": 0.94, "status": "auto"}
```
Status is one of `auto`, `rewatched`, `needs_review`, `fixed`.

## 8. The screens

A web app in TypeScript and React. The replay is drawn in SVG, using the mockup's drawing code. Video streams straight from storage through short-lived private links.

**Replay (opens first)**
- Video and diagram side by side. The diagram is drawn for the exact video frame on screen, using the browser's `requestVideoFrameCallback`. The mockup uses the simpler `currentTime`, which can be a frame off.
- One set of controls: play, quarter, half and full speed, drag, and click a step to jump to it.
- Offense is a numbered circle, defense an X with a number. Solid line for a cut, zigzag for a dribble, dashes for a pass, a bar for a screen, an arc for a shot. White court with thin grey lines.
- Views: same as video, above, behind the basket, sideline, or drag to any angle.
- The same numbers appear under the players on the video, and can be turned off.
- Click a player to follow them. The possession strip filters by offense or defense and can play on through the game.
- Faded marks are guesses.

**Shots, Players, Lineups and insights, Review:** as in the mockup. Every dot, stat and insight opens its play in Replay. Review shows the marked clip, what each source said, and one-click answers.

## 9. Architecture, speed and cost

```
browser (React) -> API (Python, FastAPI) -> Postgres
     |                   |
     | video upload      | starts jobs
     v                   v
 object storage <-> workers: ordinary machines and rented graphics cards
                         |
                         +-> Gemini, GPT-6.3 Astra, Claude
```

| Part | Choice | Why |
|---|---|---|
| API and workers | Python on Modal | One codebase and language with the vision models. Pays by the second, nothing when idle |
| Database | Postgres on Neon | Standard Postgres, sleeps when idle |
| Video and results | Cloudflare R2 | No charge for watching video, which is most of the traffic |
| Web app | Cloudflare Pages | Same provider as storage |
| Sign-in | Clerk | Handles teams and invitations. The owner already uses it |

**One application, not many small services.** The code is split by job, with strict rules about who may call whom:

| Module | Contains | May use |
|---|---|---|
| `domain` | Court, plays, stats and possession rules. Pure code with no network or database | Nothing |
| `vision` | Camera, tracking, ball, identity | `domain` |
| `models` | One small wrapper each for Gemini, Astra and Claude | `domain` |
| `pipeline` | The eight steps, retries, saved results | All of the above |
| `api` | Sign-in, permissions, requests | `domain`, `pipeline` |
| `web` | Screens. Its data types are generated from the API | `api` over the network |

**Code rules:** typed throughout; every model reply checked against a schema; database changes only through migrations; a test with every rule in `domain`; the full test suite runs on each change; separate test and live environments; secrets never in code; every run logs its time and cost.

**Speed.** About 2 hours of graphics-card work per game, spread over 10 cards, is about 12 minutes. With start-up, the rewatch and joining, the goal is 30 minutes after the upload ends. More cards make it faster at about the same cost.

**Cost per game**, assuming 45 minutes of live play:

| Item | Estimate | Basis |
|---|---|---|
| Graphics cards | $2.60 | 2 hours on an A10 at $0.99 an hour, plus processor and memory |
| First watch, Gemini 3.8 Flash | $3.30 | 5,400 frames at about 258 tokens, price from January 1, 2027, plus output |
| Rewatch, Astra | $5.10 | 30 doubtful plays at about $0.17 |
| **Total** | **about $11** | Plus about $0.08 a month to store 4 GB |

These are worked out from listed prices and published speeds, not from bills. The Gemini tokens per frame come from a summary of its docs. Doubtful plays drive the total: 60 of them would make it about $16. Claude's write-up is not included and should be small.

Each game has a **spending limit, $25 to start**. A game that reaches it stops and says so.

**During development** the owner's ChatGPT and Claude plans can write and review code. The product itself uses paid API access, because a personal plan cannot serve other teams.

SAM 3.1 is left out because outlines are only needed for short stretches and EdgeTAM is lighter. CourtIntel gives us useful patterns (saved stages, joining broken tracks, linking video to court) but not its models or court mapping: in its own high school test it found the court in 4% of frames and the ball in 20%.

## 10. Build order
Built straight through from the architecture and research. There is no separate measuring stage.

| Stage | Build | Done when |
|---|---|---|
| 1. Foundation | Modules, database, sign-in, teams, upload, job runner, cost log, test and live environments | A game uploads, a job runs, and a second team cannot see it |
| 2. Replay | Prepare, camera, tracking, ball, identity, Replay screen | A full game plays in Replay in time with the video |
| 3. Stats | Watch, combine, rewatch, stats, Shots, Players, Review | A finished game has a box score, and every number opens its clips |
| 4. Coaching | Lineups, insights, question box, Opponent, Film session | A coach can prepare for a game from it |

Stage 2 can be built in parallel once stage 1 fixes the data shapes: camera, tracking, ball, and the Replay screen, which starts on the mockup's hand-traced play.

**If the ball is found too rarely:** enlarge the crops, then use the video model's pass times to fill in who has the ball, then train the finder on corrected plays from Review. Training has its own price and needs the owner's yes.

## 11. How we know it is accurate
There is no hand-made answer key and no measuring project. Accuracy shows up in normal use:
- **The score must add up** wherever it can be read. This runs on every game.
- **The camera checks itself** against painted lines and the rim on every frame.
- **Review corrections** are counted, so each game shows how often the system was wrong or unsure.
- **At the end of the build**, one full game is compared with its scorebook.

The figures below are goals to design for. They are not proven, and must not be quoted to customers as measured.

| Measure | Target |
|---|---|
| Shots found with the right result | 95% |
| Right shooter | 90% |
| Right ball holder, at 100 random moments | 90% |
| Player position, middle error | under 2 ft |
| Player position, 9 of 10 | under 4 ft |
| Same player keeps the same name through a possession | 95% |
| Ball found, or correctly marked hidden | 90% of frames |
| Ball in 3D where it touches a known spot not used in the fit (rim, backboard, floor bounce) | under 2 ft |
| True position falls inside the stated uncertainty | 90% |
| Court map, at unused painted points | under 1.5 ft |
| Rim, when left out of the camera solve | under 0.5 ft |
| Diagram and video at the same moment | within 2 frames |
| Plays you need to fix | under 10% |

Code checks: a small test for the clock conversion, court mapping, possession rules and each stat formula, using the hand-traced play from the mockup as the first test case.

## 12. Risks
- **The ball.** The weakest part of every system we looked at. Section 10 has the fallback order.
- **One camera.** Depth is the weak direction, for players and for the ball. A second phone filming from another side would help most, but the design does not need one. Players outside the picture cannot be recovered. They are shown as guesses and left out of position-based stats.
- **Crowds under the basket.** Tracks may swap. Jersey votes fix most swaps later in the play; the rest go to Review.
- **Cost.** Doubtful plays drive it. The limit per game and the cost log prevent a surprise bill.
- **Accuracy is unknown until real games run.** Without a measuring stage, problems will surface in stage 2 on full games. Doubt marks and Review keep wrong plays out of the stats.
- **Players are minors.** Video is stored privately, and clips go to Google and OpenAI. A team must confirm it has permission before its first upload. Deleting a game or player removes the video, tracks and stats. One team never sees another's data. Until the first team agrees, we build with the public Hazen game.

## 13. Left to the builder
File layout, function names, tracker settings, crop sizes, exact prompts, and the look of small controls.
