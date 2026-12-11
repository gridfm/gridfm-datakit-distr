"""ZIP loads on catalog networks: power flow at the ZIP set-points, closed loop, Kron view and
positive-sequence export on five feeders; OPF labels verified in OpenDSS and evaluated from the
stored tables on the three in the OPF's scope."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop, fixed_point
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve
from gridfm_datakit_distr.views.posseq_export import export_posseq
from tests.balance import power_balance

pytestmark = [pytest.mark.network_data]

NETWORKS = ("csiro_enwl/n02_f5", "ieee13", "ieee34", "ieee37", "ieee8500")
OPF_NETWORKS = ("csiro_enwl/n02_f5", "ieee13", "ieee37")
N_SCENARIOS = 3
CONFIG: dict[str, Any] = {
    "dataset_name": "zip",
    "variants": {"n_variants": 1},
    "loads": {"zip": {}},
    "pv": {"penetration": 0.3},
    "scenarios": {"n_scenarios_per_variant": N_SCENARIOS},
    "settings": {"seed": 4, "num_processes": 1},
}


def ids_of(out: Path, network_id: str) -> list[int]:
    meta = read_table(out / "scenarios" / "scenario_meta")
    return pc.filter(meta, pc.equal(meta["network_id"], network_id))["scenario_id"].to_pylist()


def test_zip_loads_on_catalog_networks(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    for network in NETWORKS:
        network_master(network)
    out = tmp_path / "out"
    cfg = GenerationConfig.model_validate({**CONFIG, "networks": {"include": list(NETWORKS)}})
    generate(cfg, out)
    reader = DatasetReader(out)
    assert set(reader.meta.column("pf_status").to_pylist()) == {"converged"}
    s_base = {
        r["network_id"]: r["s_base_va"]
        for r in pq.read_table(out / "catalog" / "networks.parquet").to_pylist()
    }
    for network_id in NETWORKS:
        ids = ids_of(out, network_id)
        assert len(ids) == N_SCENARIOS
        for sc in reader.scenarios(ids):
            loads = [e for e in sc.variant.model.elements if e.element_class == "load"]
            assert loads
            assert all(e.zip is not None for e in loads if e.idx in sc.variant.branches)
            assert closed_loop(sc).max_dv_pu < 1e-6, (network_id, sc.scenario_id)
            kron_matches(sc)
        [result] = export_posseq(out, tmp_path / "x", networks=[network_id])
        assert result.statuses == {"converged": N_SCENARIOS}, (network_id, result.statuses)
        raw = result.raw_dir / "{}" / "scenario_partition=0"
        bus = pq.read_table(str(raw).format("bus_data.parquet"))
        branch = pq.read_table(str(raw).format("branch_data.parquet"))
        assert power_balance(bus, branch).max() < 1e-6 * s_base[network_id] / 1e6, network_id


def kron_matches(sc: Any) -> None:
    """The Kron view solves to the stored truth without neutral, and to the full model's limit of
    neutrals bonded to ground with them (the ZIP loads at the view's own voltages)."""
    k = kron_solve(sc)
    assert k.max_dv_pu is not None
    if kron_reduce(sc) is sc:
        assert k.max_dv_pu < 1e-6
        return
    neutral = np.array([n.conductor == "n" for n in sc.variant.model.nodes])
    assert sc.y_state is not None
    bonded = replace(sc, y_state=sc.y_state + sp.diags(np.where(neutral, 1e9, 0.0)))
    v, _ = fixed_point(bonded)
    gap = float(np.max(np.abs(v[k.nodes] - k.v) / sc.variant.base_v[k.nodes]))
    assert gap < 1e-6, (sc.scenario_id, gap)


def test_opf_labels_with_zip_loads(network_master: Callable[[str], Path], tmp_path: Path) -> None:
    """PV, wind and storage at ZIP loads: every label verified in OpenDSS and feasible when
    evaluated from the stored tables."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario
    from gridfm_datakit_distr.opf.labels import LABEL_STATUSES

    for network in OPF_NETWORKS:
        network_master(network)
    out = tmp_path / "out"
    data = {
        **CONFIG,
        "networks": {"include": list(OPF_NETWORKS)},
        "pv": {"penetration": 1.0, "kwp": 40.0, "inverter_kva_per_kwp": 1.0, "cloudiness": 0.0},
        "wind": {"penetration": 0.3},
        "storage": {"share": 0.3},
        "opf": {},
    }
    generate(GenerationConfig.model_validate(data), out)
    reader = DatasetReader(out)
    opf = read_table(out / "opf" / "opf_meta").to_pylist()
    labelled = sorted(r["scenario_id"] for r in opf if r["opf_status"] in LABEL_STATUSES)
    for network_id in OPF_NETWORKS:
        assert set(ids_of(out, network_id)) & set(labelled), network_id
    assert all(r["verified"] for r in opf if r["opf_status"] in LABEL_STATUSES)
    specs = OPFScenarioSpec.from_dataset(reader, labelled)
    for sc in reader.scenarios(labelled):
        assert sc.variant.zip
        spec = specs[sc.scenario_id]
        e = evaluate_opf_scenario(
            sc, spec, spec.label_dispatch, model_at_state=reader.state_model(sc)
        )
        assert e.feasible, (sc.scenario_id, e)
        assert e.dispatch.p_max_w == 0.0
