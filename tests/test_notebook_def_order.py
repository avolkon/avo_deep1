"""Регрессия: порядок определений в собранном ноутбуке."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "avo_deep1.ipynb"
BUILD = ROOT / "scripts" / "build_submission_notebook.py"


def test_built_notebook_def_order():
    sys.path.insert(0, str(ROOT / "scripts"))
    if not NOTEBOOK.is_file():
        subprocess.run(
            [sys.executable, str(BUILD)],
            check=True,
            cwd=ROOT,
        )
    from notebook_def_order import check_notebook_path

    errors = check_notebook_path(NOTEBOOK)
    assert not errors, "use-before-define:\n" + "\n".join(errors)


def test_notebook_has_final_review_notes():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    placeholder = "ПЕРЕПИСАТЬ ПОСЛЕ ПРОГОНА"
    hits = [
        i
        for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "markdown" and placeholder in "".join(c["source"])
    ]
    assert not hits, "в финальном ноутбуке не должно остаться плейсхолдеров"
    text = " ".join(
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "markdown"
    )
    assert "Итоговые выводы" in text