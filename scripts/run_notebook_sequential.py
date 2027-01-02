#!/usr/bin/env python3
"""Последовательно выполняет кодовые ячейки ноутбука (для локальной проверки)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

MAGIC = re.compile(
    r"^\s*(!|%%|%(matplotlib|pip|cd|load|run|time|timeit|env|autosave)\b)"
)


def cell_code(source: str) -> str:
    lines = []
    for line in source.splitlines():
        if MAGIC.match(line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--stop-after", type=int, default=0)
    args = parser.parse_args()
    nb = json.loads(args.notebook.read_text(encoding="utf-8"))
    glob: dict[str, object] = {"__name__": "__main__"}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = cell_code("".join(cell["source"]))
        if not code:
            continue
        if code.startswith("%pip"):
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "gensim", "nltk"],
                check=False,
            )
            continue
        print(f"--- cell {idx} ---")
        try:
            exec(compile(code, f"cell_{idx}", "exec"), glob)
        except Exception as exc:
            print(f"FAILED cell {idx}: {type(exc).__name__}: {exc}")
            return 1
        if args.stop_after and idx >= args.stop_after:
            break
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())