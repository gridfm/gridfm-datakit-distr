"""Automated architectural gate over the import graph of ``gridfm_datakit_distr``.

Static (AST-based) enforcement of the architectural rules of ``internal/CLAUDE.md``
("Architectural rules", rule 1), so structural drift fails CI instead of hiding in review:

- **zero cycles** among the top-level packages, over every runtime import (module top level
  and function bodies; ``if TYPE_CHECKING:`` imports are inert at runtime and excluded);
- **layering**: ``model/`` imports no other internal package and never ``opendssdirect``,
  ``casadi`` or ``pyarrow``; ``io/`` never imports ``engine/``, ``opf/`` or ``casadi``;
  ``views/`` never imports ``evaluation/``; ``validate/`` never imports ``variants/``;
  ``opf/`` never imports ``solve/`` (anywhere in the AST, function bodies included);
- **engine isolation**: the engine-free modules (``model/``, ``io/``, ``stats/``, ``views/``,
  ``evaluation/`` and ``validate/closed_loop.py``) never import ``engine/`` or CasADi at
  module import time, directly or through their import-time transitive closure
  (``opendssdirect`` counts as the engine itself).

The scan reads the sources only and imports nothing from the package, so the gate also runs
where the engine or CasADi is not installed.
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

PKG = "gridfm_datakit_distr"
ROOT = Path(__file__).resolve().parents[1] / PKG
ROOT_NODE = "<root>"

TOP = "top"  # executed at module import time
FUNCTION = "function"  # deferred to call time
TYPECHECKING = "type_checking"  # inert at runtime

MODEL_FORBIDDEN_THIRD_PARTY = {"opendssdirect", "casadi", "pyarrow"}
ENGINE_THIRD_PARTY = {"casadi", "opendssdirect"}
ENGINE_FREE_DIRECTORIES = (
    "model",
    "io",
    "measurements",
    "state_estimation",
    "stats",
    "views",
    "evaluation",
)
ENGINE_FREE_FILES = (f"{PKG}/validate/closed_loop.py",)
EXPECTED_TOPS = {
    "config",
    "engine",
    "evaluation",
    "extract",
    "io",
    "measurements",
    "model",
    "networks",
    "normalize",
    "opf",
    "scenarios",
    "solve",
    "state_estimation",
    "stats",
    "validate",
    "variants",
    "views",
}


@dataclass(frozen=True)
class ImportRecord:
    """One imported module candidate of one import statement."""

    file: str  # repo-relative POSIX path of the file holding the statement
    line: int  # 1-based line of the statement
    context: str  # TOP, FUNCTION or TYPECHECKING
    source_module: str  # dotted name of the module holding the statement
    source_top: str  # top-level package of that module (ROOT_NODE for the package root)
    module: str  # resolved dotted name (internal) or third-party root
    internal: bool  # whether `module` lies inside gridfm_datakit_distr


def _module_name(path: Path) -> str:
    """Dotted module name of a package file (``__init__.py`` maps to its package)."""
    parts = list(path.relative_to(ROOT).parts)
    if parts[-1] == "__init__.py":
        parts.pop()
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join([PKG, *parts])


def _source_top(path: Path) -> str:
    """Top-level package of a file: its first directory, a top-level module, or the root."""
    first = path.relative_to(ROOT).parts[0]
    if first.endswith(".py"):
        return "" if first == "__init__.py" else first[:-3]
    return first


def _node(top: str) -> str:
    """Display name of a top-level package ("" names the package root)."""
    return ROOT_NODE if top == "" else top


def _top_of(module: str) -> str:
    """Top-level package of an internal dotted module ("" for the package root itself)."""
    if module == PKG:
        return ""
    return module[len(PKG) + 1 :].partition(".")[0]


def _is_type_checking_test(test: ast.expr) -> bool:
    """Whether an ``if`` test is ``TYPE_CHECKING`` (``typing.TYPE_CHECKING`` included)."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


class _Scanner(ast.NodeVisitor):
    """Collects the import statements of one module, with their execution context."""

    def __init__(self, path: Path, module: str) -> None:
        self.path = path
        self.module = module
        self.is_init = path.name == "__init__.py"
        self.records: list[ImportRecord] = []
        self._function_depth = 0
        self._tc_depth = 0

    @property
    def _context(self) -> str:
        if self._function_depth:
            return FUNCTION
        if self._tc_depth:
            return TYPECHECKING
        return TOP

    def _add(self, line: int, module: str, internal: bool) -> None:
        self.records.append(
            ImportRecord(
                file=self.path.relative_to(ROOT.parent).as_posix(),
                line=line,
                context=self._context,
                source_module=self.module,
                source_top=_node(_source_top(self.path)),
                module=module,
                internal=internal,
            )
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.name
            if name == PKG or name.startswith(PKG + "."):
                self._add(node.lineno, name, internal=True)
            else:
                self._add(node.lineno, name.partition(".")[0], internal=False)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = self._resolve_base(node)
        if base:
            candidates = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        else:
            candidates = [alias.name for alias in node.names]
        seen_third_party: set[str] = set()
        for candidate in candidates:
            if candidate == PKG or candidate.startswith(PKG + "."):
                self._add(node.lineno, candidate, internal=True)
            elif candidate:
                root = candidate.partition(".")[0]
                if root not in seen_third_party:
                    seen_third_party.add(root)
                    self._add(node.lineno, root, internal=False)

    def _resolve_base(self, node: ast.ImportFrom) -> str:
        """Absolute dotted name of the module a ``from ... import ...`` reads from."""
        if node.level == 0:
            return node.module or ""
        package = self.module if self.is_init else self.module.rpartition(".")[0]
        parts = package.split(".") if package else []
        parts = parts[: max(len(parts) - (node.level - 1), 0)]
        if node.module:
            parts = [*parts, node.module]
        return ".".join(parts)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_test(node.test):
            self._tc_depth += 1
            for statement in node.body:
                self.visit(statement)
            self._tc_depth -= 1
            for statement in node.orelse:
                self.visit(statement)
        else:
            self.generic_visit(node)


def _python_files() -> list[Path]:
    return sorted(path for path in ROOT.rglob("*.py") if "__pycache__" not in path.parts)


def _scan() -> list[ImportRecord]:
    records: list[ImportRecord] = []
    for path in _python_files():
        scanner = _Scanner(path, _module_name(path))
        scanner.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        records.extend(scanner.records)
    return records


FILES: list[Path] = _python_files()
IMPORTS: list[ImportRecord] = _scan()
KNOWN_MODULES: set[str] = {_module_name(path) for path in FILES}


def _real_tops() -> set[str]:
    """Names of the top-level packages and modules that actually exist on disk."""
    tops: set[str] = set()
    for child in ROOT.iterdir():
        if child.name == "__pycache__":
            continue
        if child.is_dir():
            if any(child.rglob("*.py")):
                tops.add(child.name)
        elif child.suffix == ".py" and child.name != "__init__.py":
            tops.add(child.stem)
    return tops


REAL_TOPS: set[str] = _real_tops()


def _is_engine_free(file: str) -> bool:
    """Whether a repo-relative file belongs to the engine-free modules of rule 1."""
    return any(file.startswith(f"{PKG}/{directory}/") for directory in ENGINE_FREE_DIRECTORIES) or (
        file in ENGINE_FREE_FILES
    )


def _statements(records: list[ImportRecord]) -> list[ImportRecord]:
    """One record per import statement (a ``from x import a, b`` line yields several candidates)."""
    seen: set[tuple[str, int]] = set()
    unique: list[ImportRecord] = []
    for record in records:
        key = (record.file, record.line)
        if key not in seen:
            seen.add(key)
            unique.append(record)
    return unique


def _report(violations: list[ImportRecord]) -> str:
    return "\n".join(
        f"  {r.file}:{r.line}: imports {r.module} [{r.context}]" for r in _statements(violations)
    )


def _runtime_graph() -> dict[str, set[str]]:
    """Top-level dependency graph of the runtime imports (TOP and FUNCTION contexts).

    ``if TYPE_CHECKING:`` imports are inert at runtime and excluded; intra-package imports
    are not edges between top-level packages.
    """
    graph: dict[str, set[str]] = defaultdict(set)
    for record in IMPORTS:
        if not record.internal or record.context == TYPECHECKING:
            continue
        target = _top_of(record.module)
        if target and target not in REAL_TOPS:
            continue  # an attribute of the root, not a module on disk (e.g. __version__)
        if record.source_top != _node(target):
            graph[record.source_top].add(_node(target))
    return graph


def _edge_witnesses(source: str, target: str) -> list[ImportRecord]:
    """The runtime import records witnessing the top-level edge ``source -> target``."""
    witnesses = []
    for record in IMPORTS:
        if not record.internal or record.context == TYPECHECKING or record.source_top != source:
            continue
        top = _top_of(record.module)
        if top and top not in REAL_TOPS:
            continue
        if _node(top) == target:
            witnesses.append(record)
    return _statements(witnesses)


def _cyclic_components(graph: dict[str, set[str]]) -> list[list[str]]:
    """Tarjan's strongly connected components, keeping only those that hold a cycle."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    def strongconnect(node: str) -> None:
        nonlocal counter
        index[node] = low[node] = counter
        counter += 1
        stack.append(node)
        on_stack.add(node)
        for successor in sorted(graph.get(node, ())):
            if successor not in index:
                strongconnect(successor)
                low[node] = min(low[node], low[successor])
            elif successor in on_stack:
                low[node] = min(low[node], index[successor])
        if low[node] == index[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1 or node in graph.get(node, ()):
                components.append(component)

    for node in sorted(graph):
        if node not in index:
            strongconnect(node)
    return components


def _concrete_cycle(component: list[str], graph: dict[str, set[str]]) -> list[str]:
    """One explicit node cycle inside a cyclic component, e.g. ``[a, b, a]``."""
    members = set(component)
    path: list[str] = []
    visited: set[str] = set()

    def dfs(node: str) -> list[str] | None:
        path.append(node)
        visited.add(node)
        for successor in sorted(graph.get(node, ())):
            if successor not in members:
                continue
            if successor in path:
                return [*path[path.index(successor) :], successor]
            if successor not in visited:
                cycle = dfs(successor)
                if cycle is not None:
                    return cycle
        path.pop()
        return None

    return dfs(sorted(component)[0]) or [*component, component[0]]


def _describe_cycle(cycle: list[str]) -> str:
    lines = [f"cycle: {' -> '.join(cycle)}"]
    for position in range(len(cycle) - 1):
        source, target = cycle[position], cycle[position + 1]
        for record in _edge_witnesses(source, target):
            lines.append(
                f"  {source} -> {target}: {record.file}:{record.line} (import {record.module})"
            )
    return "\n".join(lines)


def _import_time_graph() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Module-level graph of the imports executed at import time (TOP context only).

    Returns the internal edges and the third-party roots per module. Importing a module
    executes the ``__init__.py`` of every package prefix, so each imported candidate
    expands to the prefixes that exist on disk.
    """
    internal: dict[str, set[str]] = defaultdict(set)
    third_party: dict[str, set[str]] = defaultdict(set)
    for record in IMPORTS:
        if record.context != TOP:
            continue
        if record.internal:
            parts = record.module.split(".")
            for length in range(1, len(parts) + 1):
                prefix = ".".join(parts[:length])
                if prefix in KNOWN_MODULES:
                    internal[record.source_module].add(prefix)
        else:
            third_party[record.source_module].add(record.module)
    return internal, third_party


def _engine_free_modules() -> list[str]:
    """Dotted names of every engine-free module (each file of the engine-free packages)."""
    return [
        _module_name(path)
        for path in FILES
        if _is_engine_free(path.relative_to(ROOT.parent).as_posix())
    ]


def _describe_chain(chain: list[str]) -> str:
    """Human-readable import-time chain from an engine-free module to the engine."""
    lines = [f"  {' -> '.join(chain)}"]
    for position in range(len(chain) - 1):
        source, target = chain[position], chain[position + 1]
        for record in IMPORTS:
            if (
                record.context == TOP
                and record.source_module == source
                and record.internal
                and (record.module == target or record.module.startswith(target + "."))
            ):
                lines.append(f"    {record.file}:{record.line}: imports {record.module}")
                break
    for record in _statements(IMPORTS):
        if (
            record.context == TOP
            and record.source_module == chain[-1]
            and not record.internal
            and record.module in ENGINE_THIRD_PARTY
        ):
            lines.append(f"    {record.file}:{record.line}: imports {record.module}")
    return "\n".join(lines)


def test_the_scan_covers_every_top_level_package() -> None:
    """Guard against a vacuous gate: the scan must see the whole package."""
    assert EXPECTED_TOPS <= REAL_TOPS, f"missing top-level packages: {EXPECTED_TOPS - REAL_TOPS}"
    scanned = {_module_name(path) for path in FILES}
    for top in sorted(EXPECTED_TOPS):
        assert any(
            module == f"{PKG}.{top}" or module.startswith(f"{PKG}.{top}.") for module in scanned
        ), f"no file scanned under {top}/"
    assert len(IMPORTS) > 100, f"suspiciously few imports scanned: {len(IMPORTS)}"


def test_no_import_cycles_among_top_level_packages() -> None:
    """The top-level packages form a DAG: no runtime import cycle anywhere."""
    graph = _runtime_graph()
    cycles = [_concrete_cycle(component, graph) for component in _cyclic_components(graph)]
    assert not cycles, "import cycles between top-level packages:\n" + "\n".join(
        _describe_cycle(cycle) for cycle in cycles
    )


def test_model_imports_no_other_internal_package() -> None:
    """model/ is pure data and linear algebra: only intra-model imports are allowed."""
    violations = [
        record
        for record in IMPORTS
        if record.source_top == "model"
        and record.internal
        and _node(_top_of(record.module)) != "model"
    ]
    assert not violations, "model/ must not import other internal packages:\n" + _report(violations)


def test_model_never_imports_opendssdirect_casadi_or_pyarrow() -> None:
    """model/ stays free of the engine, the NLP solver and Parquet."""
    violations = [
        record
        for record in IMPORTS
        if record.source_top == "model"
        and not record.internal
        and record.module in MODEL_FORBIDDEN_THIRD_PARTY
    ]
    assert not violations, "model/ must not import the engine, CasADi or PyArrow:\n" + _report(
        violations
    )


def test_io_never_imports_engine_opf_or_casadi() -> None:
    """io/ sits below engine/ and opf/ in the layering."""
    violations = [
        record
        for record in IMPORTS
        if record.source_top == "io"
        and (
            (record.internal and _top_of(record.module) in ("engine", "opf"))
            or (not record.internal and record.module == "casadi")
        )
    ]
    assert not violations, "io/ must not import engine/, opf/ or CasADi:\n" + _report(violations)


def test_views_never_imports_evaluation() -> None:
    """Graph views stay decoupled from the evaluation runners and split logic."""
    violations = [
        record
        for record in IMPORTS
        if record.source_top == "views"
        and record.internal
        and _top_of(record.module) == "evaluation"
    ]
    assert not violations, "views/ must not import evaluation/:\n" + _report(violations)


def test_validate_never_imports_variants() -> None:
    """validate/ sits below variants/ in the layering."""
    violations = [
        record
        for record in IMPORTS
        if record.source_top == "validate"
        and record.internal
        and _top_of(record.module) == "variants"
    ]
    assert not violations, "validate/ must not import variants/:\n" + _report(violations)


def test_opf_never_imports_solve() -> None:
    """opf/ sits strictly below solve/ in the layering."""
    violations = [
        record
        for record in IMPORTS
        if record.source_top == "opf" and record.internal and _top_of(record.module) == "solve"
    ]
    assert not violations, "opf/ must not import solve/:\n" + _report(violations)


def test_engine_free_modules_have_no_direct_engine_imports_at_top_level() -> None:
    """Engine-free modules never import engine/ or CasADi at module import time."""
    violations = [
        record
        for record in IMPORTS
        if _is_engine_free(record.file)
        and record.context == TOP
        and (
            (record.internal and _top_of(record.module) == "engine")
            or (not record.internal and record.module in ENGINE_THIRD_PARTY)
        )
    ]
    assert not violations, (
        "engine-free modules must not import engine/ or CasADi at top level:\n"
        + _report(violations)
    )


def _chain(start: str, bad: str, parent: dict[str, str | None]) -> list[str]:
    """The import-time path from ``start`` to the offending module ``bad``."""
    chain = [bad]
    node = parent.get(bad)
    while node is not None:
        chain.append(node)
        node = parent.get(node)
    chain.reverse()
    if chain[0] != start:
        chain.insert(0, start)
    return chain


def test_engine_free_modules_have_no_engine_in_their_import_time_closure() -> None:
    """Importing an engine-free module must not execute engine/ or CasADi, even transitively."""
    internal, third_party = _import_time_graph()
    engine_root = PKG + ".engine"
    problems: list[str] = []
    for start in _engine_free_modules():
        # importing a module executes the __init__ of each of its package prefixes first
        parts = start.split(".")
        prefixes = [".".join(parts[:length]) for length in range(1, len(parts) + 1)]
        queue = deque(node for node in prefixes if node in KNOWN_MODULES)
        parent: dict[str, str | None] = dict.fromkeys(queue)
        while queue:
            current = queue.popleft()
            if current == engine_root or current.startswith(engine_root + "."):
                problems.append(_describe_chain(_chain(start, current, parent)))
                break
            if third_party.get(current, set()) & ENGINE_THIRD_PARTY:
                problems.append(_describe_chain(_chain(start, current, parent)))
                break
            for successor in sorted(internal.get(current, ())):
                if successor not in parent:
                    parent[successor] = current
                    queue.append(successor)
    assert not problems, (
        "engine-free modules must not reach engine/ or CasADi at import time, even transitively:\n"
        + "\n".join(problems)
    )
