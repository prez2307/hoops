"""One-way imports: domain <- vision, models <- pipeline <- api."""

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def imports(source: str, package: str) -> set[str]:
    """Full dotted names imported by a module that lives in `package`."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = package.split(".")[: len(package.split(".")) - node.level + 1]
            base = ".".join(([*parts] if node.level else []) + ([node.module or ""]))
            found.update(f"{base.rstrip('.')}.{a.name}" for a in node.names)
    return found


def forbidden(layer: str, names: set[str]) -> set[str]:
    bad = set()
    for name in names:
        top, _, rest = name.partition(".")
        if top == "film":
            if rest.split(".")[0] not in {"domain", layer}:
                bad.add(name)
        elif layer == "domain" and top not in sys.stdlib_module_names | {"numpy"}:
            bad.add(name)
    return bad


@pytest.mark.parametrize("layer", ["domain", "vision", "models"])
def test_layer_imports_only_what_it_may(layer: str) -> None:
    files = list((ROOT / "film" / layer).rglob("*.py"))
    assert files
    for path in files:
        package = ".".join(path.relative_to(ROOT).parts[:-1])
        bad = forbidden(layer, imports(path.read_text(encoding="utf-8"), package))
        assert not bad, f"{path.relative_to(ROOT)} imports {sorted(bad)}"


@pytest.mark.parametrize(
    "layer, source",
    [
        ("domain", "import cv2"),
        ("domain", "from film.vision import video"),
        ("domain", "from ..vision.video import probe"),
        ("vision", "from film import pipeline"),
        ("vision", "from .. import api"),
        ("models", "import film.pipeline.db"),
    ],
)
def test_the_check_catches_it(layer: str, source: str) -> None:
    assert forbidden(layer, imports(source, f"film.{layer}"))


def test_the_check_allows_the_rest() -> None:
    source = "import math\nimport numpy as np\nfrom . import court\nfrom film.domain import types"
    assert not forbidden("domain", imports(source, "film.domain"))
    assert not forbidden("vision", imports("import cv2\nfrom ..domain import x", "film.vision"))
