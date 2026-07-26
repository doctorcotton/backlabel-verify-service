from __future__ import annotations

import ast
from pathlib import Path

APPLICATION_ROOT = Path("src/backlabel_verify_service/application")


def test_application_layer_does_not_import_data_layer() -> None:
    violations: list[str] = []
    for path in sorted(APPLICATION_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "backlabel_verify_service.data"
            ):
                violations.append(f"{path}:{node.lineno}:{node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("backlabel_verify_service.data"):
                        violations.append(f"{path}:{node.lineno}:{alias.name}")

    assert violations == []
