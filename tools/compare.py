"""Hold the app's plays against a written answer key.

    uv run python tools/compare.py KEY RESULT --clip-start SECONDS

RESULT is the app's tables and files as one JSON. A play counts as found when the app has the
same kind of play within a second of it; "right players" also needs the team and everyone the key
names. A play the key marks "maybe" never counts for or against.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

Play = dict[str, Any]
WITHIN_S = 1.0
KINDS = ("pass", "shot", "rebound", "steal", "turnover")


def app_plays(result: dict[str, Any], clip_start: float) -> list[Play]:
    number: dict[int, str | None] = {}
    games = {int(name.split("/")[1]) for name in result["files"]}  # the tables hold every game
    for name, text in result["files"].items():
        if "/replays/" in name:
            number |= {p["track"]: p["number"] for p in json.loads(text)["players"]}
    return [
        {
            **{k: e[k] for k in ("type", "side", "result", "value", "status")},
            "t": e["t"] + clip_start,
            # Runs from before the shirts were kept on events have only the tracks.
            "by": e.get("number") or number.get(e["track"]),
            "to": e.get("to_number") or number.get(e["to_track"]),
        }
        for e in result["tables"]["events"]
        if e["game_id"] in games
    ]


def pair(key: list[Play], app: list[Play]) -> list[tuple[Play, Play]]:
    """Each play with at most one of the app's: as many pairs as possible, the nearest in time."""
    if not key or not app:
        return []
    cost = np.full((len(key), len(app)), 1e6)
    for i, k in enumerate(key):
        for j, a in enumerate(app):
            if k["type"] == a["type"] and abs(k["t"] - a["t"]) <= WITHIN_S:
                cost[i, j] = abs(k["t"] - a["t"]) + (not same_players(k, a))
    rows, cols = linear_sum_assignment(cost)
    return [(key[i], app[j]) for i, j in zip(rows, cols, strict=True) if cost[i, j] < 1e6]


def same_players(k: Play, a: Play) -> bool:
    return k["side"] == a["side"] and all(k.get(w) in (None, a[w]) for w in ("by", "to"))


def compare(key: dict[str, Any], app: list[Play]) -> dict[str, Any]:
    want = [e for e in key["events"] if e["type"] in KINDS]
    got = [e for e in app if e["type"] in KINDS and key["start"] <= e["t"] <= key["end"]]
    # Sure plays first, so that a "maybe" can only take what is left over.
    pairs = pair([e for e in want if not e.get("maybe")], got)
    taken = {id(a) for _, a in pairs}
    spare = pair([e for e in want if e.get("maybe")], [a for a in got if id(a) not in taken])
    excused = {id(a) for _, a in spare}
    want = [e for e in want if not e.get("maybe")]
    got = [a for a in got if id(a) not in excused]
    right = [(k, a) for k, a in pairs if same_players(k, a)]
    shots = [(k, a) for k, a in pairs if k["type"] == "shot"]
    valued = [(k, a) for k, a in shots if k["value"]]
    found = {id(k) for k, _ in pairs}

    def f1(hits: int) -> float:
        return 2 * hits / (len(want) + len(got)) if want or got else 0.0

    return {
        "in the key": len(want),
        "from the app": len(got),
        "found": len(pairs),
        "right players": len(right),
        "F1": round(f1(len(pairs)), 3),
        "F1 with right players": round(f1(len(right)), 3),
        "made or missed right": f"{sum(k['result'] == a['result'] for k, a in shots)}/{len(shots)}",
        "two or three right": f"{sum(k['value'] == a['value'] for k, a in valued)}/{len(valued)}",
        "missed": [k for k in want if id(k) not in found],
        "invented": [a for a in got if id(a) not in taken],
        "wrong players": [(k, a) for k, a in pairs if not same_players(k, a)],
    }


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("key", type=Path)
    ask.add_argument("result", type=Path)
    ask.add_argument("--clip-start", type=float, default=0.0)
    given = ask.parse_args()
    key = json.loads(given.key.read_text())
    app = app_plays(json.loads(given.result.read_text()), given.clip_start)
    for name, value in compare(key, app).items():
        if isinstance(value, list):
            print(f"\n{name}:", *(f"  {v}" for v in value), sep="\n")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
