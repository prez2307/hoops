"""The commands: `python -m film serve`, `run` and `usage`."""

import argparse
import os
import queue
import socket
import sys
import threading
import traceback
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from film.api.app import HOST, serve
from film.pipeline import waiting
from film.pipeline.astra import usage
from film.pipeline.db import Game, open_db
from film.pipeline.runner import Context, Unanswered, run_game
from film.pipeline.steps import STEPS
from film.pipeline.store import LocalStore
from film.pipeline.waiting import Task

DATA = Path(__file__).parents[1] / "data"
ONLY_PORT = 8001  # held while games are worked on, and let go by the system even after a crash


def _alone() -> socket.socket:
    """Two programs working on one game would ask Astra everything twice."""
    try:
        return socket.create_server((HOST, ONLY_PORT))
    except OSError:
        raise SystemExit("Games are already being worked on in another window. Stop that first.")


def _tell(step: str, chunk: int | None, state: str) -> None:
    print(step if chunk is None else f"{step} chunk {chunk}", state, flush=True)


def _worker(ctx: Context) -> Callable[[int], None]:
    """Works on one game at a time. What it returns adds a game, at once."""
    games: queue.SimpleQueue[tuple[int, tuple[Task, ...]]] = queue.SimpleQueue()

    def work() -> None:
        while True:
            game, refused = games.get()
            try:
                run_game(game, STEPS, ctx, _tell, refused=refused)
            except Unanswered as problem:  # others get their turn, and then it goes on by itself
                print(f"Game {game} waits. {problem}", flush=True)
                again = waiting.LONGEST_OUTAGE_WAIT.total_seconds()
                timer = threading.Timer(again, games.put, [(game, problem.refused)])
                timer.daemon = True
                timer.start()
            except Exception:  # noqa: BLE001 (the next game still gets its turn)
                print(f"Game {game} stopped:", flush=True)
                traceback.print_exc()

    threading.Thread(target=work, name="games", daemon=True).start()
    return lambda game: games.put((game, ()))


def _games(engine: Engine) -> list[int]:
    with Session(engine) as session:
        return list(session.scalars(select(Game.id).order_by(Game.id)))


def main(argv: list[str] | None = None, data: Path = DATA) -> None:
    parser = argparse.ArgumentParser(prog="python -m film")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="open the app and work on every game that is not finished")
    run = commands.add_parser("run", help="work on one game, without the app")
    run.add_argument("game", type=int)
    run.add_argument("--from", dest="start", type=float, metavar="S", default=float("-inf"))
    run.add_argument("--to", dest="end", type=float, metavar="S", default=float("inf"))
    used = commands.add_parser("usage", help="what a game has asked Astra so far")
    used.add_argument("game", type=int)
    args = parser.parse_args(argv)

    store, engine = LocalStore(data), open_db(data / "film.db")
    games = _games(engine)
    if args.command != "serve" and args.game not in games:
        raise SystemExit(f"There is no game {args.game}. Games: {games or 'none yet'}")
    if args.command == "usage":
        print(f"{'step':10}{'asked':>7}{'no answer':>11}{'kept':>7}{'minutes':>9}")
        for step, one in usage(store, args.game).items():
            minutes = one.seconds / 60
            print(f"{step:10}{one.asked:7}{one.unanswered:11}{one.reused:7}{minutes:9.1f}")
        return
    with _alone():
        ctx = Context(store, engine)
        if args.command == "run":
            try:
                run_game(args.game, STEPS, ctx, _tell, span=(args.start, args.end))
            except Unanswered as problem:
                raise SystemExit(f"{problem}. The next start asks again.")
            return
        start = _worker(ctx)
        for game in games:  # a finished one is found finished
            start(game)
        serve(data, start)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. The next start carries on from here.")
    sys.stdout.flush()
    os._exit(0)  # a stop does not wait for requests to Astra that are still out
