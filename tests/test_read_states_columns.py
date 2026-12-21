"""``read_states``: a column selection that leaves out ``state_id``, and the merge of a variant's
consolidated file with chunk parts of a resumed run."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.reader import DatasetReader, VariantTables
from gridfm_datakit_distr.io.writer import part_key, read_states
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import catalog, config


def test_columns_without_the_state_key(tmp_path: Path) -> None:
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    full = read_states(out, "states/states")
    some = read_states(out, "states/states", columns=["taps"])
    assert full is not None
    assert some is not None
    assert some.column_names == ["taps"]
    assert some.column("taps").equals(full.column("taps"))


def test_the_consolidated_file_and_a_part_of_a_resumed_run_read_together(tmp_path: Path) -> None:
    """A resume interrupted before consolidation leaves chunk parts next to the variant's
    consolidated file: a state in both is taken from the consolidated file (it sorts first, though
    ``-`` sorts before ``.`` in a plain name order), a state only in the part comes after."""
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    directory = out / "states" / "states"
    consolidated = pq.read_table(directory / "part-00000-0000.parquet")
    assert consolidated.num_rows
    before = read_states(out, "states/states")
    assert before is not None
    known = consolidated.slice(0, 1)
    known = known.set_column(2, schema.STATES.field("taps"), pa.array(["changed"]))
    extra = known.set_column(0, schema.STATES.field("state_id"), pa.array(["s-new"]))
    pq.write_table(pa.concat_tables([known, extra]), directory / "part-00000-0000-00009.parquet")
    for key in (None, "00000-0000"):
        both = read_states(out, "states/states", key=key)
        assert both is not None
        ids = both.column("state_id").to_pylist()
        assert ids.count(known["state_id"][0].as_py()) == 1
        assert both.column("taps").to_pylist().count("changed") == 1  # s-new's only
        mine = both.filter(pc.is_in(both["state_id"], consolidated["state_id"]))
        assert mine.equals(consolidated), key
        assert ids[-1] == "s-new"
    everything = read_states(out, "states/states")
    assert everything is not None
    assert everything.num_rows == before.num_rows + 1


def test_a_variant_without_its_state_yprims_is_refused(tmp_path: Path) -> None:
    """Deleting a variant's ``states/yprim_state`` parts must not read as open circuits: the
    model at a state always goes through :func:`with_state_yprims`, which refuses a missing
    tap-dependent transformer (t/reg's regulators) and reads a variant without tap-dependent
    elements (t/feeder) as its base."""
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    reader = DatasetReader(out)
    meta = reader.meta.to_pylist()
    reg_state = next(
        r["state_id"] for r in meta if r["variant_id"].startswith("t/reg/") and r["state_id"]
    )
    feeder_state = next(
        r["state_id"] for r in meta if r["variant_id"].startswith("t/feeder/") and r["state_id"]
    )
    reg_key, feeder_key = part_key(1, 0), part_key(0, 0)
    assert VariantTables(out, reg_key).model(reg_state).variant_id == "t/reg/v0000"
    parts = sorted((out / "states" / "yprim_state").glob(f"part-{reg_key}*.parquet"))
    assert parts  # t/reg's regulators are tap-dependent transformers: their Yprims are stored
    for part in parts:
        part.unlink()
    with pytest.raises(ValueError, match="no stored Yprim"):
        VariantTables(out, reg_key).model(reg_state)
    with pytest.raises(ValueError, match="no stored Yprim"):
        DatasetReader(out).model_at("t/reg/v0000", reg_state)
    # t/feeder has no tap-dependent element: no yprim_state parts, and its model reads as base
    assert not list((out / "states" / "yprim_state").glob(f"part-{feeder_key}*.parquet"))
    assert VariantTables(out, feeder_key).model(feeder_state).variant_id == "t/feeder/v0000"
