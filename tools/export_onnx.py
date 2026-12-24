"""Turn the checkpoints into models/people.onnx, details.onnx and pose.onnx. Once, on the PC.

    uv run --extra export python tools/export_onnx.py

The people model is a transformers folder (as ClutchMetrics saved it), the other two are rfdetr
checkpoints. Each export is run once on a picture beside the torch model. People and details are
then turned into half precision (about a third faster on the PC's graphics). The file to be saved
is run again as the app runs it. An export is refused if any run disagrees with torch. Each file gets a fixed batch of 1 and a
`film.classes` entry (output column -> kind) that film/vision/detect.py reads. All three take
"input" and give "dets" (boxes) and "labels" (logits); the pose model also gives "keypoints".

Loading is safe: the people weights are safetensors, and rfdetr 1.14 reads .pth files with
weights_only=True unless trust_checkpoint is passed, which it is not (utilities/io.py).
"""

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import fetch_models
import numpy as np
import onnxruntime as ort
from fetch_models import DETAILS, MODELS, PEOPLE, POSE, ROOT

sys.path.append(str(ROOT))  # run as a script, only tools/ is on the path

from film.vision import detect

# The five-class checkpoint's order, from ClutchMetrics model/compare_models.py (MIT).
FIVE_NAMES = ["ball", "number", "player", "referee", "rim"]
OPSET = 17
PICTURE = ROOT / "mockups" / "layup.jpg"  # any basketball picture will do
TOLERANCE = 1e-3  # of a score, or of a coordinate as a share of the picture
# For the saved file as the app runs it. Half precision on the PC moved the top scores by up to
# about 0.03: that, with some margin.
APP_TOLERANCE = 0.05
# Coordinates get their own limit, as a share of the picture: 0.005 is about 10 px across on 1080p.
# A first guess: each check prints the gaps it found.
COORD_LIMIT = 0.005
# That run is only held to the queries the app reads (detect.py's lowest floor): among the unsure
# ones, a different proposal can be picked.
APP_FLOOR = 0.15
SEEN = 0.5  # a keypoint torch is no surer of than this is not compared
# In half precision, on DirectML, its keypoints moved by 0.049 of the picture and its scores by 0.19.
FULL_PRECISION = "pose.onnx"
KEEP_FULL = ["GridSample", "TopK", "Resize"]  # operators left in full precision


def blob(height: int, width: int) -> Any:
    """The picture as the models take it (ImageNet normalisation, plain resize)."""
    frame = cv2.imread(str(PICTURE))
    if frame is None:
        raise SystemExit(f"Could not read {PICTURE}")
    mean = (123.675, 116.28, 103.53)
    image = cv2.dnn.blobFromImage(frame, 1 / 255, (width, height), mean, swapRB=True)
    return image / np.array((0.229, 0.224, 0.225), np.float32).reshape(1, 3, 1, 1)


def compare(
    name: str,
    torch_side: list[Any],
    onnx_side: list[Any],
    tolerance: float = TOLERANCE,
    floor: float = 0.0,
    ankles: bool = False,
) -> str:
    """Stop unless ONNX and torch found the same things; print and return how far apart they are.

    The 20 surest torch queries (those scoring `floor` or more, and always the surest) must all
    be in the ONNX output, and so must every sure ONNX query be in torch's. Queries are paired by
    box and score together, since near-equal ones may swap places. `tolerance` bounds scores and
    keypoint visibility; boxes and keypoints are bounded by it and by COORD_LIMIT.

    With `ankles`, for the app's use of the pose model, every torch query from `floor` up is
    compared, not only 20, and a point torch does not see may not be clearly visible in ONNX."""

    def decoded(outputs: list[Any]) -> tuple[Any, Any, Any]:
        boxes, logits, *keypoints = (np.asarray(o, np.float64)[0] for o in outputs)
        # x, y and how visible; the other channels are not used
        points = keypoints[0][..., :3].copy() if keypoints else np.zeros((len(boxes), 0, 3))
        points[..., 2] = 1 / (1 + np.exp(-points[..., 2]))
        return boxes, 1 / (1 + np.exp(-logits)), points

    expected, got = decoded(torch_side), decoded(onnx_side)
    coordinates = min(tolerance, COORD_LIMIT)
    gaps: dict[str, list[Any]] = {"box": [0.0], "keypoint": [0.0], "score": [0.0]}

    def pair(one: tuple[Any, Any, Any], query: Any, other: tuple[Any, Any, Any]) -> Any:
        box, score = (np.abs(other[i] - one[i][query]).max(1) for i in (0, 1))
        match = np.argmin(np.maximum(box / coordinates, score / tolerance))
        gaps["box"].append(box[match])
        gaps["score"].append(score[match])
        return match

    best = expected[1].max(1)
    surest = np.argsort(-best)[: None if ankles else 20]
    for query in [q for i, q in enumerate(surest) if i == 0 or best[q] >= floor]:
        match = pair(expected, query, got)
        seen = expected[2][query, :, 2] > SEEN
        if ankles:  # one that appears is compared too, and its visibility gap is over the limit
            seen |= got[2][match][:, 2] > SEEN + APP_TOLERANCE
        if seen.any():
            gap = np.abs(got[2][match][seen] - expected[2][query][seen])
            gaps["keypoint"].append(gap[:, :2].max())
            gaps["score"].append(gap[:, 2].max())
    # The margin keeps scores sitting at the floor from counting as new finds.
    for query in np.flatnonzero(got[1].max(1) >= max(floor, APP_FLOOR) + APP_TOLERANCE):
        pair(got, query, expected)

    worst = {kind: float(np.max(found)) for kind, found in gaps.items()}  # np.max passes NaN on
    apart = ", ".join(f"{kind} {gap:.2g}" for kind, gap in worst.items())
    print(f"{name}: {apart} at most apart")
    finite = all(np.isfinite(values).all() for values in got)  # also in queries nothing paired with
    limits = {"box": coordinates, "keypoint": coordinates, "score": tolerance}
    if not (finite and all(worst[kind] <= limits[kind] for kind in worst)):
        raise SystemExit(f"{name} differs from the torch model: {apart}")
    return apart


def called(provider: str) -> str:
    return provider.removesuffix("ExecutionProvider").replace("Dml", "DirectML")


def ankles_only(outputs: list[Any], person: int) -> list[Any]:
    """The part of the pose model's output that Detector.ankles reads, and the boxes to pair by."""
    boxes, logits, keypoints = outputs
    feet = [person * 17 + detect.LEFT_ANKLE, person * 17 + detect.RIGHT_ANKLE]
    return [boxes, logits[..., [person]], keypoints[:, :, feet]]


def check(
    path: Path,
    name: str,
    torch_side: list[Any],
    image: Any,
    classes: dict[int, str],
    *,
    in_app: bool,
) -> str:
    """Compare a file with torch: strictly on the CPU, or with the app's own session and limits.
    In the app, all that counts of the pose model is what it reads: the ankles of clear people."""
    if in_app:
        session = detect._session(path)
        limits = {"tolerance": APP_TOLERANCE, "floor": APP_FLOOR}
    else:
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only, or warnings bury the results
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        limits = {}
    provider = called(session.get_providers()[0])  # the one in use, not the one asked for
    names = ["dets", "labels", "keypoints"][: len(torch_side)]
    found = session.run(names, {"input": image})
    if in_app and "person" in classes.values():
        person = next(column for column, kind in classes.items() if kind == "person")
        torch_side, found = ankles_only(torch_side, person), ankles_only(found, person)
        limits |= {"floor": detect.POSE_FLOOR, "ankles": True}
    return f"{compare(f'{name} on {provider}', torch_side, found, **limits)} on {provider}"


def label(path: Path, classes: dict[int, str]) -> None:
    import onnx

    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {"film.classes": json.dumps(classes)})
    onnx.save(model, str(path))


def finish(
    full: Path, name: str, torch_side: list[Any], image: Any, classes: dict[int, str]
) -> str:
    """Check the full-precision export, halve it (not pose), check the result as the app runs it,
    and only then put it in models/. Returns its line of the summary."""
    exported = check(full, name, torch_side, image, classes, in_app=False)
    saved, precision = (full, "full") if name == FULL_PRECISION else (halve(full), "half")
    try:
        tried = f"{name} in {precision} precision"
        gaps = check(saved, tried, torch_side, image, classes, in_app=True)
    except SystemExit as stop:
        if saved != full:
            raise
        cause = called(detect.providers()[0])
        raise SystemExit(
            f"{stop}\nThe same file passed on the CPU, so {cause} is the cause"
        ) from None
    label(saved, classes)
    saved.replace(MODELS / name)
    print(f"wrote {name}, classes {classes}")
    return f"{name}: {precision} precision, {gaps} (full precision: {exported})"


def halve(full: Path) -> Path:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    half = full.with_name("half.onnx")
    model = convert_float_to_float16(
        onnx.load(str(full)), keep_io_types=True, op_block_list=KEEP_FULL
    )
    onnx.save(model, str(half))
    return half


def people_classes(id2label: dict[Any, str]) -> dict[int, str]:
    classes = {int(i): name.lower() for i, name in id2label.items()}
    unknown = sorted(set(classes.values()) - {"ball", "player", "referee"})
    if unknown:
        raise SystemExit(f"{PEOPLE} has classes {unknown}, expected ball, player and referee")
    return classes


def export_people() -> str:
    import torch
    from transformers import AutoModelForObjectDetection

    folder = MODELS / PEOPLE
    model = AutoModelForObjectDetection.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    classes = people_classes(model.config.id2label)
    size = json.loads((folder / "preprocessor_config.json").read_text())["size"]
    height, width = size["height"], size["width"]

    class Outputs(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.model(pixel_values=image)
            return out.pred_boxes, out.logits

    image = blob(height, width)
    with torch.no_grad():
        reference = [o.numpy() for o in Outputs().eval()(torch.from_numpy(image))]

    # The backbone was built at 384 px, so it resizes its position table to the input, with an
    # antialiased bicubic that the TorchScript exporter has no operator for, and it does so on
    # every traced call (modeling_rf_detr.py, interpolate_pos_encoding). The input size never
    # changes, so resize once here, outside the trace, and hand the result back. rfdetr does
    # the same before its own export. The reference above is from the unpatched model.
    embeddings = model.model.backbone.backbone.embeddings
    patch = embeddings.patch_size
    tokens = torch.zeros(
        1, height // patch * (width // patch) + 1, model.config.backbone_config.hidden_size
    )
    with torch.no_grad():
        table = embeddings.interpolate_pos_encoding(tokens, height, width)
    embeddings.interpolate_pos_encoding = lambda *_: table

    # Inside models/, so the last move never crosses drives.
    with tempfile.TemporaryDirectory(dir=MODELS) as work:
        path = Path(work) / "full.onnx"
        with torch.no_grad():
            torch.onnx.export(
                Outputs().eval(),
                # Not the picture it is checked on: anything the trace froze from it would pass.
                (torch.zeros(1, 3, height, width),),
                str(path),
                input_names=["input"],
                output_names=["dets", "labels"],
                opset_version=OPSET,
                dynamo=False,  # as rfdetr does: the new exporter needs onnxscript
            )
        return finish(path, "people.onnx", reference, image, classes)


def export_details() -> str:
    from rfdetr import RFDETRNano

    model = RFDETRNano(pretrain_weights=str(MODELS / DETAILS), num_classes=len(FIVE_NAMES))
    names = model.model.class_names  # None when the checkpoint does not carry them
    if names and [n.lower() for n in names] != FIVE_NAMES:
        raise SystemExit(f"{DETAILS} has classes {names}, expected {FIVE_NAMES}")
    return export_rfdetr(model, 384, "details.onnx", dict(enumerate(FIVE_NAMES)))


def export_pose() -> str:
    from rfdetr import RFDETRKeypointPreview
    from rfdetr.utilities.class_names import prediction_labels

    model = RFDETRKeypointPreview(pretrain_weights=str(MODELS / POSE))
    # Person is the one class column with keypoints: column 0, or 1 in older checkpoints.
    schema = prediction_labels(model).num_keypoints_per_class
    column = next(i for i, count in enumerate(schema) if count)
    if max(schema) != 17:
        raise SystemExit(f"{POSE} has keypoint schema {schema}, expected 17 for a person")
    return export_rfdetr(model, 576, "pose.onnx", {column: "person"})


def export_rfdetr(model: Any, size: int, name: str, classes: dict[int, str]) -> str:
    import torch

    # Inside models/, so the last move never crosses drives.
    with tempfile.TemporaryDirectory(dir=MODELS) as work:
        written = model.export(
            format="onnx",
            output_dir=work,
            shape=(size, size),
            batch_size=1,
            opset_version=OPSET,
            verbose=False,  # or it prints the whole graph
        )
        # export() works on a copy, so this is still the model as loaded.
        image = blob(size, size)
        network = model.model.model.cpu().eval()
        with torch.no_grad():
            out = network(torch.from_numpy(image))
        keys = ("pred_boxes", "pred_logits", "pred_keypoints")
        reference = [out[key].numpy() for key in keys if key in out]
        return finish(Path(written), name, reference, image, classes)


def main() -> None:
    # No earlier run's file may outlive a failed one: the app would load it, full precision or not.
    for name in ("people.onnx", "details.onnx", "pose.onnx"):
        (MODELS / name).unlink(missing_ok=True)
    fetch_models.main()  # checks every file against the lock before it is loaded
    summary = [export_people(), export_details(), export_pose()]
    print("\nLargest differences from the torch models:", *summary, sep="\n")


if __name__ == "__main__":
    main()
