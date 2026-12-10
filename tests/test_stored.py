"""Tests for reading a variant's stored truth back (``views/stored.py``)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import reader
from gridfm_datakit_distr.io.model_parquet import YPRIM_STATE
from gridfm_datakit_distr.io.writer import part_key, read_states
from gridfm_datakit_distr.model.extraction import build_plan
from gridfm_datakit_distr.solve import executor
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views.stored import PosSeqSettings, VariantStore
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

    def spy(runner: Any, outcomes: Any) -> Any:
        for o in outcomes:  # the runner's engine still holds the chunk's last state only
            if o.pf_status == "converged":
                computed[o.scenario_id] = build_plan(runner.state_model(o.state_id)).currents(o.v)
        return chunk_tables(runner, outcomes)

    monkeypatch.setattr(executor, "chunk_tables", spy)
    generate(cfg, out, catalog=catalog(tmp_path), root=tmp_path)
    states = []
    for i in (0, 1):  # t/feeder, t/reg (regulated: one state per tap position met)
        for k in (0, 1):
            store = VariantStore(out, i, k, PosSeqSettings.from_config(cfg))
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
            states.append(len(store.states))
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

    monkeypatch.setattr(reader, "read_states", spy)
    found = 0
    for i in (0, 1):
        for k in (0, 1):
            store = VariantStore(out, i, k, PosSeqSettings.from_config(cfg))
            state = store.first_state()
            assert state is not None
            store.at_state(state)  # the first state asked for reads the variant's state Yprims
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
    store = VariantStore(out, 0, 0, PosSeqSettings.from_config(cfg))
    assert store.first_state() is None
    with pytest.raises(ValueError, match="no converged scenario"):
        store.variant()


def test_a_variant_without_der(tmp_path: Path) -> None:
    """``scenarios/der`` parts without rows (no DER unit): no DER order, no DER output."""
    cfg = GenerationConfig.model_validate({**CONFIG, "der": {"pv": {"penetration": 0.0}}})
    out = tmp_path / "out"
    generate(cfg, out, catalog=catalog(tmp_path), root=tmp_path)
    store = VariantStore(out, 0, 0, PosSeqSettings.from_config(cfg))
    assert store.variant().der_generators == ()
    scenarios = [o for _, chunk in store.chunks() for o in chunk]
    assert len(scenarios) == 5
    assert all(o.der_p_w is None and o.load_p_w.size > 0 for o in scenarios)


def test_the_view_settings_of_a_manifest() -> None:
    """The three settings the view reads, from today's config or an older manifest's; a key a
    version did not write takes today's default."""
    cfg = GenerationConfig.model_validate(CONFIG)
    data = cfg.model_dump(mode="json")
    tolerance = cfg.settings.validation_tolerance
    assert PosSeqSettings.from_manifest(data) == PosSeqSettings.from_config(cfg)
    assert PosSeqSettings.from_config(cfg).s_base_va is None  # auto
    old = copy.deepcopy(data)  # as a v0.1.0 manifest: keys removed since, a configured base
    old["networks"]["voltage_limits"] = {"preset": None, "vmin_pu": 0.95, "vmax_pu": 1.05}
    old["labels"]["pf"] = True
    old["baselines"] = {"lindist_pf": False}
    old["normalisation"]["s_base_va"] = 1e6
    assert PosSeqSettings.from_manifest(old) == PosSeqSettings(0.95, 1.05, 1e6, tolerance)
    assert PosSeqSettings.from_manifest({}) == PosSeqSettings(0.94, 1.10, None, 1e-10)
