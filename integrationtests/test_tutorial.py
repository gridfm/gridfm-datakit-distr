"""The getting started guide runs as written: its CLI commands on IEEE 13, its Python snippets."""

from __future__ import annotations

import contextlib
import io
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.evaluation import read_splits, split_counts

pytestmark = [pytest.mark.conformance, pytest.mark.network_data]
REPO = Path(__file__).parents[1]
TUTORIAL = REPO / "docs" / "manual" / "getting_started.md"
OPF_SECTION = "## 5. OPF labels"
SNIPPET = re.compile(r"```python\n(.*?)```(?:\n+Output:\n+```text\n(.*?)```)?", re.S)


def sections() -> tuple[str, str]:
    """The guide without its OPF section, and the OPF section."""
    head, _, tail = TUTORIAL.read_text(encoding="utf-8").partition(OPF_SECTION)
    opf_part, _, rest = tail.partition("\n## ")
    return head + rest, opf_part


def blocks(language: str, *, opf: bool = False) -> list[str]:
    """The code blocks of the guide outside its OPF section (``opf``: of the OPF section only)."""
    return re.findall(rf"```{language}\n(.*?)```", sections()[opf], re.S)


def snippets(*, opf: bool = False) -> list[tuple[str, str]]:
    """The Python blocks outside the OPF section (``opf``: of the OPF section only), each with the
    output the guide shows after it (``""`` if none: then it must print nothing)."""
    return SNIPPET.findall(sections()[opf])


def trimmed(text: str) -> str:
    """``text`` without trailing blanks on each line and at its end."""
    return "\n".join(line.rstrip() for line in text.rstrip().splitlines())


def run_snippets(found: list[tuple[str, str]], namespace: dict[str, Any]) -> None:
    """Run the snippets in order in one namespace; each must print what the guide shows."""
    for i, (code, shown) in enumerate(found):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(code, f"tutorial-snippet-{i}", "exec"), namespace)
        assert trimmed(printed.getvalue()) == trimmed(shown), (
            f"snippet {i} printed:\n{printed.getvalue()}\nthe guide shows:\n{shown}"
        )


def test_the_tutorial_runs(
    network_master: Callable[[str], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    network_master("ieee13")
    runner = CliRunner()
    config = str(REPO / "scripts" / "config" / "ieee13_small.yaml")
    monkeypatch.chdir(tmp_path)  # the snippets read data/ieee13_small, as in the tutorial
    for args in (
        ["generate", config, "--dry-run"],
        ["generate", config, "--data-dir", "data"],
        ["stats", "data/ieee13_small"],
        ["export-posseq", "data/ieee13_small", "--out", "data/ieee13_small_datakit"],
    ):
        assert any(" ".join(args[:1]) in b for b in blocks("bash"))
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    namespace: dict[str, Any] = {}
    found = snippets()
    assert len(found) >= 5
    run_snippets(found, namespace)
    assert namespace["kcl"] < 1e-6
    # the split of the evaluation examples (cli.md, evaluation.md, factor_graph.md), and the
    # stored voltages scored against themselves
    splits = "data/ieee13_small/splits/held_out_variants.parquet"
    command = ["splits", "data/ieee13_small", "--regime", "held_out_variants", "--out", splits]
    assert " ".join(command[:4]) in (REPO / "docs" / "manual" / "cli.md").read_text("utf-8")
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    counts = split_counts(read_splits(Path(splits)))  # no scenario in two splits
    assert counts == {"train": 30, "val": 5, "test": 5}  # as evaluation.md shows
    nodes = "data/ieee13_small/scenarios/node_results"
    scored = ["evaluate", "data/ieee13_small", nodes, "--splits", splits, "--split", "test"]
    result = runner.invoke(app, [*scored, "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["n_scenarios"] == counts["test"]
    errors = [v for k, v in report["metrics"].items() if k.endswith("_pu") and "max" in v]
    assert errors
    assert all(e["max"] == 0.0 for e in errors if e["count"]), errors


def test_the_opf_example_runs(
    network_master: Callable[[str], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("casadi")
    network_master("csiro_enwl/n02_f5")
    config = str(REPO / "scripts" / "config" / "opf_small.yaml")
    monkeypatch.chdir(tmp_path)
    args = ["generate", config, "--data-dir", "data"]
    assert any("generate scripts/config/opf_small.yaml" in b for b in blocks("bash", opf=True))
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    namespace: dict[str, Any] = {}
    found = snippets(opf=True)
    assert len(found) >= 3
    run_snippets(found, namespace)
    assert namespace["solved"]
    assert namespace["curtailed"]


def test_the_example_configs_validate() -> None:
    from gridfm_datakit_distr.config.load import load_config
    from gridfm_datakit_distr.measurements.config import load_measurement_config

    for path in sorted((REPO / "scripts" / "config").glob("*.yaml")):
        if path.name.startswith("dsse_"):
            load_measurement_config(path)
        else:
            load_config(path)  # raises ConfigError with every issue
