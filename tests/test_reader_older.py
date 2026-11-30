"""The reader opens datasets written before nullable meta columns existed."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from tests.test_executor import catalog, config

ADDED = ("source_u2", "source_u2_angle_rad")
"""Nullable columns of ``scenario_meta`` added in schema 0.7.0."""


def test_meta_columns_added_later_read_as_null(tmp_path: Path) -> None:
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    for part in (out / "scenarios" / "scenario_meta").glob("*.parquet"):
        pq.write_table(pq.read_table(part).drop_columns(list(ADDED)), part)
    reader = DatasetReader(out)
    assert all(reader.meta.column(c).null_count == reader.meta.num_rows for c in ADDED)
    ids = [m["scenario_id"] for m in reader.meta.to_pylist() if m["pf_status"] == "converged"]
    for sc in reader.scenarios(ids[:3]):  # balanced, as before the columns existed
        assert sc.source_u2 is None
        assert closed_loop(sc).max_dv_pu < 1e-6


def test_a_dataset_before_the_variant_admittance_table(tmp_path: Path) -> None:
    """Before schema 0.6.0 there was no ``variants/ybus`` and ``states/ybus`` held each state's
    whole network admittance, not its changes: the reader takes it as it was written."""
    import json
    import shutil

    import pyarrow as pa

    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    reader = DatasetReader(out)
    ids = [m["scenario_id"] for m in reader.meta.to_pylist() if m["pf_status"] == "converged"]
    expected = {sc.scenario_id: sc.y_state.toarray() for sc in reader.scenarios(ids)}
    # rewrite into the 0.5.0 layout: every state's full matrix, no variant matrix
    full = []
    for sc in DatasetReader(out).scenarios(ids):
        y = sc.y_state.tocoo()
        full.append(pa.table({
            "state_id": [sc.state_id] * y.nnz, "row": y.row.astype("int32"),
            "col": y.col.astype("int32"), "g": y.data.real, "b": y.data.imag,
        }))  # fmt: skip
    table = pa.concat_tables(full)
    keys = table.select(["state_id", "row", "col"]).to_pylist()
    first = sorted({tuple(k.values()): i for i, k in reversed(list(enumerate(keys)))}.values())
    pq.write_table(table.take(first), out / "states" / "ybus.parquet")
    shutil.rmtree(out / "variants" / "ybus")
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["schema_version"] = "0.5.0"
    (out / "manifest.json").write_text(json.dumps(manifest))
    for sc in DatasetReader(out).scenarios(ids):
        assert (sc.y_state.toarray() == expected[sc.scenario_id]).all()
        assert closed_loop(sc).max_dv_pu < 1e-6


def test_a_dataset_without_its_source_says_so(tmp_path: Path) -> None:
    """Schema 0.1.0 stored no source: the metadata reads, a scenario does not, with the reason."""
    import json

    import pytest

    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["schema_version"] = "0.1.0"
    (out / "manifest.json").write_text(json.dumps(manifest))
    reader = DatasetReader(out)
    assert reader.meta.num_rows > 0
    with pytest.raises(ValueError, match="stores no source"):
        next(reader.scenarios([reader.meta.column("scenario_id")[0].as_py()]))
