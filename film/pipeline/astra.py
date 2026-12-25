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


def ask[T: BaseModel](ctx: Context, step: str, question: Question, schema: type[T]) -> T | None:
    prompt, pictures = question
    form = json.dumps(codex.strict_schema(schema), sort_keys=True)
    parts = [prompt.encode(), form.encode(), *pictures]
    each = b"".join(hashlib.sha256(part).digest() for part in parts)
    key = f"games/{ctx.game_id}/answers/{hashlib.sha256(each).hexdigest()}.json"
    if ctx.store.exists(key):
        _note(ctx, step, "reused", 0.0)
        return schema.model_validate_json(ctx.store.get(key))
    began = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        paths = [Path(folder) / f"{i}.jpg" for i in range(len(pictures))]
        for path, picture in zip(paths, pictures, strict=True):
            path.write_bytes(picture)
        answer = codex.ask(prompt, paths, schema)
    if answer is not None:
        ctx.store.put(key, answer.model_dump_json().encode())
    _note(ctx, step, "unanswered" if answer is None else "asked", time.monotonic() - began)
    return answer


def ask_all[T: BaseModel](
    ctx: Context, step: str, questions: Sequence[Callable[[], Question]], schema: type[T]
) -> list[T | None]:
    """The answers, in the order of the questions, which are made only when it is their turn."""
    with ThreadPoolExecutor(codex.MOST_AT_ONCE) as pool:
        answers = list(pool.map(lambda make: ask(ctx, step, make(), schema), questions))
    if answers and all(answer is None for answer in answers):
        raise NoAnswer(f"Astra answered none of {len(answers)} questions")
    return answers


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
