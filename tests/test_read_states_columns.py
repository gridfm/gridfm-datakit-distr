"""``read_states`` with a column selection that leaves out ``state_id``."""

from __future__ import annotations

from pathlib import Path

from gridfm_datakit_distr.io.writer import read_states
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import catalog, config


def test_columns_without_the_state_key(tmp_path: Path) -> None:
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    full = read_states(out, "states/states")
    some = read_states(out, "states/states", columns=["n_scenarios"])
    assert full is not None
    assert some is not None
    assert some.column_names == ["n_scenarios"]
    assert some.column("n_scenarios").equals(full.column("n_scenarios"))
