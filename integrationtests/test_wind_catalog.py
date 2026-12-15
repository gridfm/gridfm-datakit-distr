"""Wind units on catalog networks, a CSIRO feeder and IEEE 13: power flow, closed loop, OPF labels
verified in OpenDSS, and their evaluation from the stored tables."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.opf.labels import LABEL_STATUSES
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop

pytestmark = [pytest.mark.network_data]

NETWORKS = ("csiro_enwl/n02_f5", "ieee13")
CONFIG: dict[str, Any] = {
    "dataset_name": "wind",
    "networks": {"include": list(NETWORKS)},
    "variants": {"n_variants": 1},
    "pv": {"penetration": 1.0, "kwp": 40.0, "inverter_kva_per_kwp": 1.0, "cloudiness": 0.0},
    # the default sizes (5-50 kW) at half the customers, a drawn power factor and availability
    "wind": {
        "penetration": 0.5,
        "power_factor": {"distribution": "uniform", "low": 0.9, "high": 1.0},
        "availability": {"distribution": "choice", "values": [0.0, 1.0], "weights": [0.2, 0.8]},
    },
    "scenarios": {"n_scenarios_per_variant": 6},
    "opf": {},
    "settings": {"seed": 2, "num_processes": 1},
}


def ids_of(out: Path, network_id: str) -> list[int]:
    meta = read_table(out / "scenarios" / "scenario_meta")
    return pc.filter(meta, pc.equal(meta["network_id"], network_id))["scenario_id"].to_pylist()


def test_wind_on_catalog_networks(network_master: Callable[[str], Path], tmp_path: Path) -> None:
    for network in NETWORKS:
        network_master(network)
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(CONFIG), out)
    for network_id in NETWORKS:
        power_flow_closes_the_loop(out, network_id)
        opf_labels_verify_and_evaluate(out, network_id)


def power_flow_closes_the_loop(out: Path, network_id: str) -> None:
    ids = ids_of(out, network_id)
    assert len(ids) == 6
    der = read_table(out / "scenarios" / "der")
    wind = [r for r in der.to_pylist() if r["der_type"] == "wind" and r["scenario_id"] in ids]
    assert wind
    assert all(r["tripped"] is None and 0.0 <= r["p_w"] <= r["p_avail_w"] for r in wind)
    assert all(5e3 <= r["s_rated_va"] / 1.1 < 50e3 for r in wind)
    assert any(r["p_w"] > 1e3 for r in wind)
    reader = DatasetReader(out)
    meta = {r["scenario_id"]: r for r in reader.meta.to_pylist()}
    converged = [s for s in ids if meta[s]["pf_status"] == "converged"]
    assert converged
    for sc in reader.scenarios(converged):
        assert closed_loop(sc).max_dv_pu <= 1e-6


def opf_labels_verify_and_evaluate(out: Path, network_id: str) -> None:
    ids = set(ids_of(out, network_id))
    opf = [r for r in read_table(out / "opf" / "opf_meta").to_pylist() if r["scenario_id"] in ids]
    assert len(opf) == len(ids)
    labelled = sorted(r["scenario_id"] for r in opf if r["opf_status"] in LABEL_STATUSES)
    assert labelled
    assert all(r["verified"] for r in opf if r["opf_status"] in LABEL_STATUSES)
    # without a power-flow label (40 kWp and up to 50 kW of wind at an LV customer take units
    # outside their voltage window: off_setpoint), class C, solved at a network state of its own;
    # otherwise a scenario the OPF cannot clear (IEEE 13's XFM1 overloaded already) is class B
    meta = read_table(out / "scenarios" / "scenario_meta").to_pylist()
    pf = {r["scenario_id"]: r["pf_status"] for r in meta}
    for r in opf:
        if pf[r["scenario_id"]] != "converged":
            assert r["opf_class"] == "C"
            assert r["opf_status"] != "no_pf_label"  # its draws made
            assert r["opf_status"] not in LABEL_STATUSES or r["opf_state_id"] is not None
        elif r["opf_status"] not in LABEL_STATUSES:
            assert r["opf_class"] == "B"
    reader = DatasetReader(out)
    specs = OPFScenarioSpec.from_dataset(reader, labelled)
    assert all(spec.wind_names for spec in specs.values())
    for sc in reader.scenarios(labelled, opf_state=True):  # class C: at its OPF's state
        spec = specs[sc.scenario_id]
        d = spec.label_dispatch
        tol = 1e-6 * spec.wind_s_rated_va
        assert ((d.wind_p_w >= -tol) & (d.wind_p_w <= spec.wind_p_avail_w + tol)).all()
        e = evaluate_opf_scenario(sc, spec, d, model_at_state=reader.state_model(sc))
        assert e.feasible, (sc.scenario_id, e)
        assert e.dispatch.p_max_w == 0.0
