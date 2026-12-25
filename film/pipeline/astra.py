"""Questions to Astra from the pipeline: each is asked once, and its answer kept.

The ChatGPT plan is limited. An answer is kept in the store under a hash of the question (words,
pictures and the form of the answer), so a restart, a changed later step or a whole-game step run
again never pays for it twice. When Astra gave no answer nothing is kept, and it can be asked again.
"""

import hashlib
import json
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from film.models import codex
from film.pipeline.runner import Context
from film.pipeline.store import Store
from film.vision.video import Image

Question = tuple[str, list[bytes]]  # the words and the JPEG pictures

_log = threading.Lock()


class NoAnswer(Exception):
    """Astra answered none of a step's questions, so something is wrong with more than one."""


def jpeg(image: Image) -> bytes:
    good, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert good
    return data.tobytes()


def shrunk(image: Image, width: int) -> Image:
    """At most `width` wide."""
    if image.shape[1] <= width:
        return image
    size = (width, round(image.shape[0] * width / image.shape[1]))
    return np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), np.uint8)


def _key(ctx: Context, question: Question, schema: type[BaseModel]) -> str:
    prompt, pictures = question
    form = json.dumps(codex.strict_schema(schema), sort_keys=True)
    parts = [prompt.encode(), form.encode(), *pictures]
    each = b"".join(hashlib.sha256(part).digest() for part in parts)
    return f"games/{ctx.game_id}/answers/{hashlib.sha256(each).hexdigest()}.json"


def recall[T: BaseModel](ctx: Context, step: str, question: Question, schema: type[T]) -> T | None:
    """The answer from an earlier time."""
    key = _key(ctx, question, schema)
    if not ctx.store.exists(key):
        return None
    _note(ctx, step, "reused", 0.0)
    return schema.model_validate_json(ctx.store.get(key))


def keep(ctx: Context, question: Question, answer: BaseModel) -> None:
    ctx.store.put(_key(ctx, question, type(answer)), answer.model_dump_json().encode())


def send[T: BaseModel](ctx: Context, step: str, question: Question, schema: type[T]) -> T | None:
    """One request, whatever is kept."""
    prompt, pictures = question
    began = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        paths = [Path(folder) / f"{i}.jpg" for i in range(len(pictures))]
        for path, picture in zip(paths, pictures, strict=True):
            path.write_bytes(picture)
        answer = codex.ask(prompt, paths, schema)
    _note(ctx, step, "unanswered" if answer is None else "asked", time.monotonic() - began)
    return answer


def ask[T: BaseModel](ctx: Context, step: str, question: Question, schema: type[T]) -> T | None:
    answer = recall(ctx, step, question, schema)
    if answer is None:
        answer = send(ctx, step, question, schema)
        if answer is not None:
            keep(ctx, question, answer)
    return answer


def side_by_side[T](jobs: Sequence[Callable[[], T]]) -> list[T]:
    with ThreadPoolExecutor(codex.MOST_AT_ONCE) as pool:
        return list(pool.map(lambda job: job(), jobs))


def ask_all[T: BaseModel](
    ctx: Context, step: str, questions: Sequence[Callable[[], Question]], schema: type[T]
) -> list[T | None]:
    """The answers, in the order of the questions, which are made only when it is their turn."""
    answers = side_by_side([lambda make=make: ask(ctx, step, make(), schema) for make in questions])
    check(answers)
    return answers


def check(answers: Sequence[object]) -> None:
    if answers and all(answer is None for answer in answers):
        raise NoAnswer(f"Astra answered none of {len(answers)} questions")


# --- What it took


@dataclass
class Used:
    asked: int = 0
    unanswered: int = 0  # these took two tries each
    reused: int = 0
    seconds: float = 0.0


def _log_key(game_id: int) -> str:
    return f"games/{game_id}/astra.jsonl"


def _note(ctx: Context, step: str, what: str, seconds: float) -> None:
    line = json.dumps({"step": step, "what": what, "seconds": round(seconds, 1)})
    path = ctx.store.path(_log_key(ctx.game_id))
    with _log:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")


def usage(store: Store, game_id: int) -> dict[str, Used]:
    """Requests by step since the game was added. `asked` counts the unanswered ones too."""
    out: dict[str, Used] = defaultdict(Used)
    if store.exists(_log_key(game_id)):
        for line in store.get(_log_key(game_id)).decode().splitlines():
            try:
                row = json.loads(line)
            except ValueError:  # cut off when the computer stopped
                continue
            used = out[row["step"]]
            used.asked += row["what"] != "reused"
            used.unanswered += row["what"] == "unanswered"
            used.reused += row["what"] == "reused"
            used.seconds += row["seconds"]
    return dict(out)
