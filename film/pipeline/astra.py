"""Questions to Astra from the pipeline: each is asked once, and its answer kept.

The ChatGPT plan is limited. An answer is kept in the store under a hash of the question (words,
pictures and the form of the answer), so a restart, a changed later step or a whole-game step run
again does not pay for it twice. When Astra gave no answer nothing is kept, and it can be asked
again. So can a question that was still out when the program stopped.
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
from film.models.codex import NoAnswer
from film.pipeline.runner import Context, Partial
from film.pipeline.store import Store
from film.vision.video import Image

Question = tuple[str, list[bytes]]  # the words and the JPEG pictures

_log = threading.Lock()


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


def _any(answer: object) -> bool:
    return True


def send[T: BaseModel](
    ctx: Context, step: str, question: Question, schema: type[T], full: Callable[[T], bool] = _any
) -> T | None:
    """One request, whatever is kept. An answer that is not `full` is none."""
    prompt, pictures = question
    began = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        paths = [Path(folder) / f"{i}.jpg" for i in range(len(pictures))]
        for path, picture in zip(paths, pictures, strict=True):
            path.write_bytes(picture)
        answer = codex.ask(prompt, paths, schema)
    if answer is not None:
        ctx.answered.set()  # Astra can be reached, whatever it said
        if not full(answer):
            answer = None
    _note(ctx, step, "unanswered" if answer is None else "asked", time.monotonic() - began)
    return answer


def ask[T: BaseModel](
    ctx: Context, step: str, question: Question, schema: type[T], full: Callable[[T], bool] = _any
) -> T | None:
    answer = recall(ctx, step, question, schema)
    if answer is None:
        answer = send(ctx, step, question, schema, full)
        if answer is not None:
            keep(ctx, question, answer)
    return answer


def side_by_side[T](ctx: Context, jobs: Sequence[Callable[[], T | None]]) -> list[T | None]:
    """What each job gives, None for one that Astra did not answer. NoAnswer if none was."""
    first: list[T | None] = []
    while ctx.careful and not ctx.answered.is_set() and len(first) < len(jobs):
        first.append(jobs[len(first)]())
        if first[-1] is None and not ctx.answered.is_set():
            raise NoAnswer(NOTHING)
    with ThreadPoolExecutor(codex.MOST_AT_ONCE) as pool:
        out = first + list(pool.map(lambda job: job(), jobs[len(first) :]))
    if out and all(one is None for one in out):
        raise NoAnswer(NOTHING)
    return out


NOTHING = "Astra gives no answer"


def whole(result: bytes, missing: int) -> bytes:
    """The step's result, marked when some of its questions had no answer."""
    if missing:
        raise Partial(result, f"questions without an answer: {missing}")
    return result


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
