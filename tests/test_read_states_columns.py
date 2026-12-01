"""``read_states`` with a column selection that leaves out ``state_id``."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from gridfm_datakit_distr.io.writer import STATES_PART, read_states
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


def test_the_consolidated_file_and_a_part_of_a_resumed_run_read_together(tmp_path: Path) -> None:
    """A resume interrupted before consolidation leaves the file (with ``n_scenarios``) next to
    parts (without it): the count of a state known only from a part reads as null."""
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    full = read_states(out, "states/states")
    assert full is not None
    extra = full.slice(0, 1).select(STATES_PART.names)
    extra = extra.set_column(0, "state_id", pa.array(["s-new"], extra.schema.field(0).type))
    (out / "states" / "states").mkdir(exist_ok=True)
    pq.write_table(extra, out / "states" / "states" / "part-99999-0000-00000.parquet")
    both = read_states(out, "states/states")
    assert both is not None
    assert both.num_rows == full.num_rows + 1
    assert both.column("n_scenarios").to_pylist()[-1] is None
    counts = read_states(out, "states/states", columns=["n_scenarios"])  # a part lacks it
    assert counts is not None
    assert counts.column("n_scenarios").to_pylist() == both.column("n_scenarios").to_pylist()
