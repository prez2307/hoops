"""Turn the checkpoints into models/people.onnx, details.onnx and pose.onnx. Once, on the PC.

    uv run --extra export python tools/export_onnx.py

The people model is a transformers folder (as ClutchMetrics saved it), the other two are rfdetr
checkpoints. Each export is run once on a picture beside the torch model, then turned into half
precision (about a third faster on the PC's graphics) and run again; it is refused if either
disagrees with torch. Each file gets a fixed batch of 1 and a `film.classes` entry (output column -> kind) that
film/vision/detect.py reads. All three take "input" and give "dets" (boxes) and "labels"
(logits); the pose model also gives "keypoints".

Loading is safe: the people weights are safetensors, and rfdetr 1.14 reads .pth files with
weights_only=True unless trust_checkpoint is passed, which it is not (utilities/io.py).
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import fetch_models
import numpy as np
import onnxruntime as ort
from fetch_models import DETAILS, MODELS, PEOPLE, POSE, ROOT

# The five-class checkpoint's order, from ClutchMetrics model/compare_models.py (MIT).
FIVE_NAMES = ["ball", "number", "player", "referee", "rim"]
OPSET = 17
PICTURE = ROOT / "mockups" / "layup.jpg"  # any basketball picture will do
TOLERANCE = 1e-3  # of a score, or of a coordinate as a share of the picture
# Half precision on the PC moved the top scores by up to about 0.03: that, with some margin.
HALF_TOLERANCE = 0.05
# Half precision is only held to the queries the app reads (detect.py's lowest floor): among the
# unsure ones, a different proposal can be picked.
HALF_FLOOR = 0.15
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
) -> None:
    """Stop unless the 20 surest torch queries (those scoring `floor` or more, and always the
    surest) are all in the ONNX output: boxes, scores and, for the pose model, keypoints.
    Matched by box, since near-equal queries may swap places."""

    def decoded(outputs: list[Any]) -> list[Any]:
        boxes, logits, *keypoints = (np.asarray(o, np.float64)[0] for o in outputs)
        values = [boxes, 1 / (1 + np.exp(-logits))]
        for points in keypoints:  # x, y and how visible; the other channels are not used
            seen = 1 / (1 + np.exp(-points[..., 2:3]))
            values.append(np.concatenate([points[..., :2], seen], -1))
        return values

    expected, got = decoded(torch_side), decoded(onnx_side)
    gaps: list[Any] = []
    best = expected[1].max(1)
    surest = np.argsort(-best)[:20]
    for query in [q for i, q in enumerate(surest) if i == 0 or best[q] >= floor]:
        match = np.abs(got[0] - expected[0][query]).max(1).argmin()
        gaps += (np.abs(g[match] - e[query]).max() for e, g in zip(expected, got, strict=True))
    worst = float(np.max(gaps))  # unlike max(), passes a NaN on
    finite = all(np.isfinite(g).all() for g in got)  # also the queries nothing was matched to
    if not (finite and worst <= tolerance):
        raise SystemExit(f"{name} differs from the torch model by {worst:.4f}")
    print(f"{name}: matches torch within {worst:.2g}")


def check(
    path: Path,
    name: str,
    torch_side: list[Any],
    image: Any,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
    tolerance: float = TOLERANCE,
    floor: float = 0.0,
) -> None:
    options = ort.SessionOptions()  # as detect.py sets them, for DirectML
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    installed = ort.get_available_providers()
    session = ort.InferenceSession(
        str(path), options, providers=[p for p in providers if p in installed]
    )
    names = ["dets", "labels", "keypoints"][: len(torch_side)]
    compare(name, torch_side, session.run(names, {"input": image}), tolerance, floor)


def label(path: Path, classes: dict[int, str]) -> None:
    import onnx

    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {"film.classes": json.dumps(classes)})
    onnx.save(model, str(path))


def finish(
    full: Path, name: str, torch_side: list[Any], image: Any, classes: dict[int, str]
) -> None:
    """Check the full-precision export, halve it, check that, and only then put it in models/."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    # An earlier run's file must not outlive a failed one: it may be full precision.
    (MODELS / name).unlink(missing_ok=True)
    check(full, name, torch_side, image, tolerance=TOLERANCE)
    half = full.with_name("half.onnx")
    model = convert_float_to_float16(
        onnx.load(str(full)), keep_io_types=True, op_block_list=KEEP_FULL
    )
    onnx.save(model, str(half))
    # Where the app runs it: DirectML is where half precision is known to work.
    check(
        half,
        f"{name} in half precision",
        torch_side,
        image,
        providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        tolerance=HALF_TOLERANCE,
        floor=HALF_FLOOR,
    )
    label(half, classes)
    half.replace(MODELS / name)
    print(f"wrote {name}, classes {classes}")


def people_classes(id2label: dict[Any, str]) -> dict[int, str]:
    classes = {int(i): name.lower() for i, name in id2label.items()}
    unknown = sorted(set(classes.values()) - {"ball", "player", "referee"})
    if unknown:
        raise SystemExit(f"{PEOPLE} has classes {unknown}, expected ball, player and referee")
    return classes


def export_people() -> None:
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
        finish(path, "people.onnx", reference, image, classes)


def export_details() -> None:
    from rfdetr import RFDETRNano

    model = RFDETRNano(pretrain_weights=str(MODELS / DETAILS), num_classes=len(FIVE_NAMES))
    names = model.model.class_names  # None when the checkpoint does not carry them
    if names and [n.lower() for n in names] != FIVE_NAMES:
        raise SystemExit(f"{DETAILS} has classes {names}, expected {FIVE_NAMES}")
    export_rfdetr(model, 384, "details.onnx", dict(enumerate(FIVE_NAMES)))


def export_pose() -> None:
    from rfdetr import RFDETRKeypointPreview
    from rfdetr.utilities.class_names import prediction_labels

    model = RFDETRKeypointPreview(pretrain_weights=str(MODELS / POSE))
    # Person is the one class column with keypoints: column 0, or 1 in older checkpoints.
    schema = prediction_labels(model).num_keypoints_per_class
    column = next(i for i, count in enumerate(schema) if count)
    if max(schema) != 17:
        raise SystemExit(f"{POSE} has keypoint schema {schema}, expected 17 for a person")
    export_rfdetr(model, 576, "pose.onnx", {column: "person"})


def export_rfdetr(model: Any, size: int, name: str, classes: dict[int, str]) -> None:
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
        finish(Path(written), name, reference, image, classes)


if __name__ == "__main__":
    fetch_models.main()  # checks every file against the lock before it is loaded
    export_people()
    export_details()
    export_pose()
