"""Tests for reading a variant's stored truth back (``views/stored.py``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.writer import part_key, read_states
from gridfm_datakit_distr.model.io_parquet import YPRIM_STATE
from gridfm_datakit_distr.solve import executor
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.extraction import build_plan
from gridfm_datakit_distr.views import stored
from gridfm_datakit_distr.views.stored import VariantStore
from tests.test_executor import CONFIG, catalog


def test_the_store_reads_back_what_the_generation_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store's ``Yprim · V`` at each scenario's state equals, bitwise, the currents the
    generation's runner computes at that state; customers are the variant's enabled loads by
    name."""
    cfg = GenerationConfig.model_validate(CONFIG)
    out = tmp_path / "out"
    computed: dict[int, Any] = {}
    chunk_tables = executor.chunk_tables

    def spy(runner: Any, outcomes: Any, **kwargs: Any) -> Any:
        for o in outcomes:  # the runner's engine still holds the chunk's last state only
            if o.pf_status == "converged":
                computed[o.scenario_id] = build_plan(runner.state_model(o.state_id)).currents(o.v)
        return chunk_tables(runner, outcomes, **kwargs)

    monkeypatch.setattr(executor, "chunk_tables", spy)
    generate(cfg, out, catalog=catalog(tmp_path), root=tmp_path)
    states = []
    for i in (0, 1):  # t/feeder, t/reg (regulated: one state per tap position met)
        for k in (0, 1):
            store = VariantStore(out, i, k, cfg)
            variant = store.variant()
            loads = [
                e.name for e in variant.model.elements if e.element_class == "load" and e.enabled
            ]
            assert variant.customer_elements == tuple(sorted(loads))
            seen = 0
            for _, scenarios in store.chunks():
                for o in scenarios:
                    assert np.array_equal(o.i_pd, computed[o.scenario_id])
                    seen += 1
            assert seen == 5
            states.append(len(store._models))
    assert max(states) > 1  # the regulated network: one model per tap position met


def test_the_store_reads_the_state_yprims_of_its_variant_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = GenerationConfig.model_validate(CONFIG)
    out = tmp_path / "out"
    generate(cfg, out, catalog=catalog(tmp_path), root=tmp_path)
    everything = read_states(out, YPRIM_STATE)
    assert everything is not None
    assert len(set(everything.column("variant_id").to_pylist())) > 1
    read: list[pa.Table] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        table = read_states(*args, **kwargs)
        read.append(table)
        return table

    monkeypatch.setattr(stored, "read_states", spy)
    found = 0
    for i in (0, 1):
        for k in (0, 1):
            store = VariantStore(out, i, k, cfg)
            table = read.pop()  # None: a variant without tap-dependent elements has no file
            if table is not None:
                assert set(table.column("variant_id").to_pylist()) == {store.variant_id}
                found += 1
    assert found == len(set(everything.column("variant_id").to_pylist()))


def test_a_variant_without_converged_scenarios(tmp_path: Path) -> None:
    out = tmp_path / "out"
    cfg = GenerationConfig.model_validate(CONFIG)
    generate(cfg, out, catalog=catalog(tmp_path), root=tmp_path)
    meta_dir = out / "scenarios" / "scenario_meta"
    for path in meta_dir.glob(f"part-{part_key(0, 0)}-*.parquet"):
        meta = pq.read_table(path)
        failed = pa.array(["not_converged"] * meta.num_rows)
        pq.write_table(
            meta.set_column(meta.schema.get_field_index("pf_status"), "pf_status", failed), path
        )
    store = VariantStore(out, 0, 0, cfg)
    assert store.first_state() is None
    with pytest.raises(ValueError, match="no converged scenario"):
        store.variant()


def test_a_variant_without_pv(tmp_path: Path) -> None:
    """``scenarios/der`` parts without rows (no PV unit): no PV order, no PV output."""
    cfg = GenerationConfig.model_validate({**CONFIG, "der": {"pv": {"penetration": 0.0}}})
    out = tmp_path / "out"
    generate(cfg, out, catalog=catalog(tmp_path), root=tmp_path)
    store = VariantStore(out, 0, 0, cfg)
    assert store.variant().pv_generators == ()
    scenarios = [o for _, chunk in store.chunks() for o in chunk]
    assert len(scenarios) == 5
    assert all(o.pv_p_w is None and o.load_p_w.size > 0 for o in scenarios)
