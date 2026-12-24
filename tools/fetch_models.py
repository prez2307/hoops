"""Download the three checkpoints into models/ and check them against models.lock.json.

    uv run python tools/fetch_models.py

A file the lock does not name yet is recorded in it; commit the lock after the first run. A .pth
file can run code when loaded, so nothing here loads one: tools/export_onnx.py does, with
weights_only=True.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
MODELS = ROOT / "models"
LOCK = ROOT / "models.lock.json"

REPO = "raghav1210gupta/clutchmetrics-models"
REVISION = "72d7d9bd9fa67bdc6d73d33ca9d8d066d8d5515b"  # main on 2026-12-24
PEOPLE = "rfdetr_basketball_v2/best"  # a transformers folder, not an rfdetr checkpoint
DETAILS = "rfdetr_5class/checkpoint_best_total.pth"
# The address and MD5 that rfdetr 1.14.0 publishes (assets/model_weights.py).
POSE = "rf-detr-keypoint-preview-xlarge.pth"
POSE_URL = f"https://repo.roboflow.com/rfdetr/{POSE}"
POSE_MD5 = "6de511943ee85a547d4c5cb527daf0eb"


def _digest(path: Path, kind: str) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, kind).hexdigest()


def fetch(url: str, dest: Path, name: str, lock: Path, md5: str | None = None) -> None:
    """Leave at `dest` the file `lock` records as `name`, downloading it if it is not there."""
    locked: dict[str, str] = json.loads(lock.read_text()) if lock.exists() else {}
    file = dest
    if not dest.exists():
        print(f"downloading {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        file = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, file)
    sha = _digest(file, "sha256")
    problem = None
    if name in locked and locked[name] != sha:
        problem = f"{file} does not match {lock.name}"
    elif md5 and _digest(file, "md5") != md5:
        problem = f"{file} does not have the publisher's MD5"
    if problem:
        if file != dest:
            file.unlink()
        raise SystemExit(problem)
    file.replace(dest)
    if name not in locked:
        lock.write_text(json.dumps(locked | {name: sha}, indent=2, sort_keys=True) + "\n")
        print(f"recorded {name} sha256 {sha}: commit {lock.name}")


def main() -> None:
    base = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
    people = [f"{PEOPLE}/{f}" for f in ("config.json", "preprocessor_config.json")]
    for name in [*people, f"{PEOPLE}/model.safetensors", DETAILS]:
        fetch(f"{base}/{name}", MODELS / name, name, LOCK)
    fetch(POSE_URL, MODELS / POSE, POSE, LOCK, md5=POSE_MD5)


if __name__ == "__main__":
    main()
