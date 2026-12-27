# Film Room

Turns a basketball game video into a replay of every possession, drawn like a coach's clipboard and
timed to the video. Astra answers the questions that take judgement, through Codex and the owner's
ChatGPT plan. Small models on this computer follow the players and the ball between its looks. Code
does the geometry and the arithmetic.

What is not certain is stored and shown as not certain.

Taking over the work? Read [HANDOFF.md](HANDOFF.md).

## Set up on Windows 11

```
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
codex login
```

Choose ChatGPT when signing in. The script installs everything for the current user and can be run
again. It stops if `%USERPROFILE%\.codex\.env` exists, because a paid API key in there would be used
instead of the ChatGPT plan.

## Use

```
uv run python -m film serve
```

Open <http://127.0.0.1:8000> and add a video, from a file or a link. Nothing else is needed. The first plays appear once
three 30-second chunks are done, and more follow while the rest is worked on.

- Ctrl-C stops it at any time. The next start carries on, and redoes only what was in hand.
- When the ChatGPT plan is used up, Codex is signed out or the internet is down, the page says so.
  The work goes on by itself when it can.
- A question Astra did not answer is asked again later, without a restart.
- `uv run python -m film run <game> --from 600 --to 720` works on one part of a game, in seconds of
  the video, without the app.
- `uv run python -m film usage <game>` shows how many requests to Astra each step has made.

Everything is saved in `data/`: the videos, the database, the results of each step, and Astra's
answers, so that a question is not asked again. Requests that are still out when it is stopped are
the exception.

## How it is put together

- `film/domain`: the court, the types, and the rules for second looks and possessions. No input or output.
- `film/vision`: from pictures to positions on the court.
- `film/models`: the questions to Astra (`prompts.py`) and the way to Codex.
- `film/pipeline`: the steps of a game (`steps.py`, `whole.py`, `checks.py`) and what runs them
  (`runner.py`).
- `film/api` and `web`: the app.

## Check a change

```
uv run pytest
uv run mypy --strict film
uv run ruff check . && uv run ruff format --check .
npm --prefix web test
```
