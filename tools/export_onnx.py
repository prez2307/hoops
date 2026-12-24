"""Turn the checkpoints into models/people.onnx, details.onnx and pose.onnx. Once, on the PC.

    uv run --extra export --with transformers==5.19.0 python tools/export_onnx.py

transformers is there for the people model, which ClutchMetrics saved as a transformers folder.
Each file gets a fixed batch of 1 and a `film.classes` entry (output column -> kind) that
film/vision/detect.py reads. All three take "input" and give "dets" (boxes) and "labels"
(logits); the pose model also gives "keypoints".

Loading is safe: the people weights are safetensors, and rfdetr 1.14 reads .pth files with
weights_only=True unless trust_checkpoint is passed, which it is not (utilities/io.py).
"""

import json
import tempfile
from pathlib import Path

import fetch_models
import onnx
from fetch_models import DETAILS, MODELS, PEOPLE, POSE

# The five-class checkpoint's order, from ClutchMetrics model/compare_models.py (MIT).
FIVE_NAMES = ["ball", "number", "player", "referee", "rim"]
OPSET = 17


def label(path: Path, classes: dict[int, str]) -> None:
    model = onnx.load(str(path))
    onnx.helper.set_model_props(model, {"film.classes": json.dumps(classes)})
    onnx.save(model, str(path))
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    print(f"{path.name}: input {shape}, classes {classes}")


def kind(name: str) -> str | None:
    """ClutchMetrics' class names as ours, after normalize_class in compare_detectors.py (MIT)."""
    name = name.lower()
    if name in ("ball", "referee"):
        return name
    return "player" if name.startswith(("player", "team_")) else None


def export_people() -> None:
    import torch
    from transformers import AutoModelForObjectDetection

    folder = MODELS / PEOPLE
    model = AutoModelForObjectDetection.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    size = json.loads((folder / "preprocessor_config.json").read_text())["size"]

    class Outputs(torch.nn.Module):
        def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = model(pixel_values=image)
            return out.pred_boxes, out.logits

    path = MODELS / "people.onnx"
    with torch.no_grad():
        torch.onnx.export(
            Outputs().eval(),
            (torch.zeros(1, 3, size["height"], size["width"]),),
            str(path),
            input_names=["input"],
            output_names=["dets", "labels"],
            opset_version=OPSET,
            dynamo=False,  # as rfdetr does: the new exporter needs onnxscript
        )
    classes = {int(i): kind(name) for i, name in model.config.id2label.items()}
    label(path, {i: name for i, name in classes.items() if name})


def export_details() -> None:
    from rfdetr import RFDETRNano

    model = RFDETRNano(pretrain_weights=str(MODELS / DETAILS), num_classes=len(FIVE_NAMES))
    names = model.model.class_names  # None when the checkpoint does not carry them
    if names and [n.lower() for n in names] != FIVE_NAMES:
        raise SystemExit(f"{DETAILS} has classes {names}, expected {FIVE_NAMES}")
    path = export_rfdetr(model, 384, "details.onnx")
    label(path, dict(enumerate(FIVE_NAMES)))


def export_pose() -> None:
    from rfdetr import RFDETRKeypointPreview
    from rfdetr.utilities.class_names import prediction_labels

    model = RFDETRKeypointPreview(pretrain_weights=str(MODELS / POSE))
    # Person is the one class column with keypoints: column 0, or 1 in older checkpoints.
    schema = prediction_labels(model).num_keypoints_per_class
    column = next(i for i, count in enumerate(schema) if count)
    if max(schema) != 17:
        raise SystemExit(f"{POSE} has keypoint schema {schema}, expected 17 for a person")
    label(export_rfdetr(model, 576, "pose.onnx"), {column: "person"})


def export_rfdetr(model: object, size: int, name: str) -> Path:
    # Inside models/, so the move below never crosses drives.
    with tempfile.TemporaryDirectory(dir=MODELS) as folder:
        written = model.export(  # type: ignore[attr-defined]
            format="onnx",
            output_dir=folder,
            shape=(size, size),
            batch_size=1,
            opset_version=OPSET,
        )
        return Path(written).replace(MODELS / name)


if __name__ == "__main__":
    fetch_models.main()  # checks every file against the lock before it is loaded
    export_people()
    export_details()
    export_pose()
