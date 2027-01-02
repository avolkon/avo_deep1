"""Проверка порядка определений в собранном ноутбуке (ячейки по порядку)."""

from __future__ import annotations

import ast
import builtins
import json
import re
from pathlib import Path
from typing import Iterable

MAGIC_LINE = re.compile(
    r"^\s*(!|%%|%(matplotlib|pip|cd|load|run|time|timeit|env|autosave)\b)"
    r".*$"
)
TITLE_LINE = re.compile(r"^\s*#\s*@title\b")

_BUILTIN_NAMES = set(dir(builtins))


def strip_notebook_source(source: str) -> str:
    """Убирает @title и magic-строки Jupyter для разбора AST."""
    lines: list[str] = []
    for line in source.splitlines():
        if TITLE_LINE.match(line):
            continue
        if MAGIC_LINE.match(line):
            continue
        if line.strip() == "None" and not lines:
            continue
        lines.append(line)
    return "\n".join(lines)


def _names_assigned(target: ast.AST, names: set[str]) -> None:
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _names_assigned(elt, names)


class _GlobalUseVisitor(ast.NodeVisitor):
    """Глобальные имена (Load), с учётом локальных областей."""

    def __init__(self, scope: set[str]) -> None:
        self.scope = set(scope)
        self.used: set[str] = set()

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self.used.add(name)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id not in self.scope:
            self.used.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        inner = set(self.scope)
        inner.add(node.name)
        for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
            inner.add(arg.arg)
        if node.args.vararg:
            inner.add(node.args.vararg.arg)
        if node.args.kwarg:
            inner.add(node.args.kwarg.arg)
        for dec in node.decorator_list:
            self.visit(dec)
        locals_finder = _BodyLocals(inner)
        for stmt in node.body:
            locals_finder.visit(stmt)
        child = _GlobalUseVisitor(inner)
        for stmt in node.body:
            child.visit(stmt)
        self.used |= child.used

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        inner = set(self.scope)
        inner.add(node.name)
        for dec in node.decorator_list:
            self.visit(dec)
        child = _GlobalUseVisitor(inner)
        for stmt in node.body:
            child.visit(stmt)
        self.used |= child.used

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._comp(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._comp(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comp(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._comp(node)

    def _comp(self, node: ast.AST) -> None:
        comp_scope = set(self.scope)
        for gen in node.generators:  # type: ignore[attr-defined]
            _names_assigned(gen.target, comp_scope)
            inner = _GlobalUseVisitor(comp_scope)
            inner.visit(gen.iter)
            for if_ in gen.ifs:
                inner.visit(if_)
            comp_scope |= inner.scope
            self.used |= inner.used
        inner = _GlobalUseVisitor(comp_scope)
        if isinstance(node, ast.DictComp):
            inner.visit(node.key)
            inner.visit(node.value)
        else:
            inner.visit(node.elt)  # type: ignore[attr-defined]
        self.used |= inner.used

    def visit_Lambda(self, node: ast.Lambda) -> None:
        inner = set(self.scope)
        for arg in node.args.args + node.args.posonlyargs + node.args.kwonlyargs:
            inner.add(arg.arg)
        if node.args.vararg:
            inner.add(node.args.vararg.arg)
        if node.args.kwarg:
            inner.add(node.args.kwarg.arg)
        child = _GlobalUseVisitor(inner)
        child.visit(node.body)
        self.used |= child.used


class _BodyLocals(ast.NodeVisitor):
    """Собирает локальные присваивания в теле функции (без вложенных def)."""

    def __init__(self, scope: set[str]) -> None:
        self.scope = scope

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        for t in node.targets:
            _names_assigned(t, self.scope)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.target:
            _names_assigned(node.target, self.scope)

    def visit_For(self, node: ast.For) -> None:
        _names_assigned(node.target, self.scope)
        for child in node.body + node.orelse:
            self.visit(child)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            if item.optional_vars:
                _names_assigned(item.optional_vars, self.scope)
        for child in node.body:
            self.visit(child)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.scope.add(node.name)
        for child in node.body:
            self.visit(child)


def _global_uses(tree: ast.AST, scope: set[str] | None = None) -> set[str]:
    visitor = _GlobalUseVisitor(scope or set())
    visitor.visit(tree)
    return visitor.used


def _names_assigned_in_tree(tree: ast.AST) -> set[str]:
    names: set[str] = set()

    class _AssignVisitor(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign) -> None:
            for t in node.targets:
                _names_assigned(t, names)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.target:
                _names_assigned(node.target, names)

        def visit_For(self, node: ast.For) -> None:
            _names_assigned(node.target, names)
            for child in node.body + node.orelse:
                self.visit(child)

        def visit_With(self, node: ast.With) -> None:
            for item in node.items:
                if item.optional_vars:
                    _names_assigned(item.optional_vars, names)
            for child in node.body:
                self.visit(child)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            names.add(node.name)

        visit_AsyncFunctionDef = visit_FunctionDef

    _AssignVisitor().visit(tree)
    return names


def _top_level_uses(stmt: ast.stmt) -> set[str]:
    used = _global_uses(stmt, set())
    if isinstance(stmt, ast.For):
        drop: set[str] = set()
        _names_assigned(stmt.target, drop)
        drop |= _names_assigned_in_tree(ast.Module(body=stmt.body, type_ignores=[]))
        used -= drop
    elif isinstance(stmt, ast.With):
        drop = set()
        for item in stmt.items:
            if item.optional_vars:
                _names_assigned(item.optional_vars, drop)
        used -= drop
    elif isinstance(stmt, ast.Assign):
        drop = set()
        for t in stmt.targets:
            _names_assigned(t, drop)
        used -= drop
    return used


def _register_stmt(stmt: ast.stmt, defined: set[str]) -> None:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        defined.add(stmt.name)
    elif isinstance(stmt, ast.Import):
        for alias in stmt.names:
            defined.add(alias.asname or alias.name.split(".")[0])
    elif isinstance(stmt, ast.ImportFrom):
        for alias in stmt.names:
            if alias.name != "*":
                defined.add(alias.asname or alias.name)
    elif isinstance(stmt, ast.Assign):
        for t in stmt.targets:
            _names_assigned(t, defined)
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        defined.add(stmt.target.id)


def check_code_cells_in_order(sources: Iterable[str]) -> list[str]:
    """Проверяет use-before-define по ячейкам сверху вниз."""
    defined = set(_BUILTIN_NAMES)
    errors: list[str] = []

    for cell_idx, raw in enumerate(sources):
        src = strip_notebook_source(raw).strip()
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            errors.append(f"cell {cell_idx}: SyntaxError: {exc.msg}")
            continue

        cell_defs = set(defined)
        for stmt in tree.body:
            _register_stmt(stmt, cell_defs)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cell_defs.add(node.name)

        for stmt in tree.body:
            if not isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            used = _global_uses(stmt, set())
            missing = sorted(used - cell_defs)
            if missing:
                errors.append(
                    f"cell {cell_idx}: {stmt.name} uses before define: "
                    f"{missing}"
                )

        for stmt in tree.body:
            if isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                _register_stmt(stmt, defined)

        for stmt in tree.body:
            if isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            used = _top_level_uses(stmt)
            missing = sorted(used - defined)
            if missing:
                errors.append(
                    f"cell {cell_idx}: top-level uses before define: "
                    f"{missing}"
                )
            _register_stmt(stmt, defined)

        defined.update(cell_defs)

    return errors


def check_notebook_path(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    sources = [
        "".join(c.get("source", ""))
        for c in nb["cells"]
        if c["cell_type"] == "code"
    ]
    return check_code_cells_in_order(sources)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Порядок определений в ноутбуке (use-before-define)"
    )
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    errors = check_notebook_path(args.notebook)
    if errors:
        for line in errors:
            print(line)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())