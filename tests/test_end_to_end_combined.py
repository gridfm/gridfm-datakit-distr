"""Every feature at once, end to end (needs the ``opf`` extra).

The features are tested one by one elsewhere; here they are combined on one network: perturbed
admittances and phase reallocation, PV units with a drawn reactive power, storage, dispatchable
generators with a drawn availability, an unbalanced source and OPF labels with sampled costs;
then the PV voltage trip without OPF. The stored tables must reproduce the power flow's and the
OPF's voltages without OpenDSS, and the statistics, the Kron view, the positive-sequence export
and the Croissant description must build from them.

Then the features of 2.2 together with those: wind units next to PV units on volt-var and
volt-watt curves (with storage and generators: every DER kind in ``scenarios/der``), and a custom
local network whose variants switch their topology, with wind units and OPF labels.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.load import validate_config
from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import datakit_columns as datakit
from gridfm_datakit_distr.io.croissant import croissant
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.opf.labels import LABEL_STATUSES
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.stats.physics import physics
from gridfm_datakit_distr.validate.closed_loop import closed_loop, droop_check
from gridfm_datakit_distr.views.kron import kron_solve
from gridfm_datakit_distr.views.posseq_export import export_posseq
from tests.balance import power_balance
from tests.circuits import dg_catalog, write_circuit
from tests.test_topology_variants import MESHED

TOLERANCE_PU = 1e-6
"""As for the labels: float32 set points, voltages verified within 1e-6 pu."""

EVERYTHING: dict[str, Any] = {
    "dataset_name": "everything",
    "networks": {"include": ["t/dg"]},
    "variants": {
        "n_variants": 2,
        "line_length_scale": {"distribution": "uniform", "low": 0.95, "high": 1.05},
        "phase_reallocation_fraction": 0.2,
    },
    "pv": {"penetration": 0.8, "reactive": {"mode": "uniform"}},
    "storage": {"share": 0.5},
    "dg": {"availability": {"distribution": "choice", "values": [0.0, 0.5, 1.0],
                            "weights": [0.3, 0.3, 0.4]}},
    "scenarios": {
        "n_scenarios_per_variant": 6,
        "source_unbalance": {"distribution": "uniform", "low": 0.0, "high": 0.02},
    },
    "opf": {"costs": {"preset": "sampled"}},
    "settings": {"seed": 5, "num_processes": 1},
}  # fmt: skip


def run(root: Path, data: dict[str, Any]) -> Path:
    out = root / "out"
    generate(GenerationConfig.model_validate(data), out, catalog=dg_catalog(root), root=root)
    assert {u.status for u in Manifest.load(out).units.values()} == {"done"}
    return out


def power_flow_gap(out: Path) -> float:
    """Largest closed-loop error of the converged power flows (pu)."""
    reader = DatasetReader(out)
    ids = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    assert ids
    return max(closed_loop(sc).max_dv_pu for sc in reader.scenarios(ids))


def opf_gap(out: Path) -> float:
    """Largest closed-loop error of the OPF labels: their dispatch over the power flow's (pu)."""
    reader = DatasetReader(out)
    opf = reader.opf(reader.meta.column("scenario_id").to_pylist())
    labelled = [r["scenario_id"] for r in opf["opf/opf_meta"].to_pylist()
                if r["opf_status"] in LABEL_STATUSES]  # fmt: skip
    assert labelled
    der: dict[int, dict[int, complex]] = {}
    for r in opf["opf/opf_der"].to_pylist():
        der.setdefault(r["scenario_id"], {})[r["element_idx"]] = -complex(r["p_w"], r["q_var"])
    nodes = opf["opf/opf_node_results"].sort_by([("scenario_id", "ascending"),
                                                 ("node_idx", "ascending")])  # fmt: skip
    v_of: dict[int, list[complex]] = {}
    for r in nodes.to_pylist():
        v_of.setdefault(r["scenario_id"], []).append(complex(r["v_re"], r["v_im"]))
    worst = 0.0
    for sc in reader.scenarios(labelled):
        drawn = {**sc.s_drawn, **der.get(sc.scenario_id, {})}
        labelled_sc = dataclasses.replace(sc, s_drawn=drawn, v=np.array(v_of[sc.scenario_id]))
        worst = max(worst, closed_loop(labelled_sc).max_dv_pu)
    return worst


def check_views(out: Path, export: Path) -> None:
    """Statistics with finite, non-empty histograms; a Kron view of every converged scenario; a
    positive-sequence export whose power balance holds."""
    for stats in physics(out, 0.94, 1.10).values():
        assert stats.scenarios > 0
        assert stats.histograms
        for h in stats.histograms.values():
            assert h.counts.sum() > 0
            assert np.isfinite([h.minimum, h.maximum]).all()
    reader = DatasetReader(out)
    ids = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    assert ids
    for sc in reader.scenarios(ids):
        gap = kron_solve(sc).max_dv_pu
        assert gap is not None
        assert gap < 0.05
    for result in export_posseq(out, export):
        assert result.scenarios > 0
        tables = {kind: pq.read_table(result.raw_dir / name / "scenario_partition=0")
                  for kind, name in datakit.FILES.items()}  # fmt: skip
        assert power_balance(tables["bus"], tables["branch"]).max() < 1e-6  # MW


def test_everything_on_with_opf_labels(tmp_path: Path) -> None:
    out = run(tmp_path, EVERYTHING)
    der = pq.read_table(out / "scenarios" / "der", columns=["der_type"]).column("der_type")
    assert set(der.to_pylist()) == {"pv", "bess", "dg"}
    meta = pq.read_table(out / "scenarios" / "scenario_meta").to_pylist()
    assert max(m["source_u2"] for m in meta) > 0
    assert len({m["variant_id"] for m in meta}) == 2
    assert power_flow_gap(out) <= TOLERANCE_PU
    assert opf_gap(out) <= TOLERANCE_PU
    check_views(out, tmp_path / "export")
    names = {r["name"] for r in croissant(out)["recordSet"]}
    assert any("opf" in name for name in names)


def test_everything_on_with_the_pv_trip(tmp_path: Path) -> None:
    data = copy.deepcopy(EVERYTHING)
    data["opf"] = None
    trip = {"ov_pu": 1.02, "uv_pu": 0.90}
    data["pv"] |= {"penetration": 1.0, "kwp": 10.0, "trip": trip}
    out = run(tmp_path, data)
    meta = pq.read_table(out / "scenarios" / "scenario_meta").to_pylist()
    assert sum(m["n_pv_tripped"] or 0 for m in meta) > 0
    assert power_flow_gap(out) <= TOLERANCE_PU
    check_views(out, tmp_path / "export")
    assert croissant(out)["recordSet"]


def test_wind_next_to_pv_on_volt_var_and_volt_watt(tmp_path: Path) -> None:
    """Every DER kind in ``scenarios/der``: the PV units settle on their curves, the wind units
    (power factor, no control) keep their draws, and the engine-free droop check finds the PV
    setpoints again among the wind, storage and generator rows."""
    data = copy.deepcopy(EVERYTHING)
    data["opf"] = None
    data["pv"] = {
        "penetration": 1.0,
        "kwp": 8.0,
        "cloudiness": 0.0,
        "reactive": {"mode": "volt_var"},
        "volt_watt": {},
    }
    data["wind"] = {"penetration": 0.6, "kw": 5.0}
    data["scenarios"]["source_voltage_pu"] = {"distribution": "uniform", "low": 1.0, "high": 1.06}
    out = run(tmp_path, data)
    rows = read_table(out / "scenarios" / "der").to_pydict()
    kinds = np.array(rows["der_type"])
    assert set(kinds) == {"pv", "wind", "bess", "dg"}
    wind = kinds == "wind"
    p, avail, rated = (np.array(rows[c]) for c in ("p_w", "p_avail_w", "s_rated_va"))
    cap = np.minimum(avail, rated)
    assert np.allclose(p[wind], cap[wind], rtol=1e-6)  # never curtailed
    assert all(rows["tripped"][i] is None for i in np.flatnonzero(wind))
    pv = kinds == "pv"
    assert np.any(p[pv] < cap[pv] * (1 - 1e-3))  # volt-watt acted
    assert power_flow_gap(out) <= TOLERANCE_PU
    reader = DatasetReader(out)
    ids = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    stepped = 0
    for sc in reader.scenarios(ids):
        d = droop_check(reader, sc)
        assert d.residual < 1e-5
        assert d.max_dv_pu < 1e-6
        assert d.max_dpq < 1e-5
        stepped += d.steps > 0
    assert stepped > 0
    check_views(out, tmp_path / "export")


def test_a_custom_network_switched_with_wind_and_opf_labels(tmp_path: Path) -> None:
    """``networks.custom`` with ``variants.topology``, wind units and OPF labels: the switched
    variants solve and are labelled, the labels evaluate feasible without the engine, and the
    Croissant metadata keeps the custom licence as given."""
    from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario

    master = write_circuit(tmp_path / "feeders" / "mesh", MESHED)
    data = {
        "dataset_name": "switched",
        "networks": {
            "include": ["own/mesh"],
            "custom": [{"id": "own/mesh", "master": str(master)}],
        },
        "variants": {"n_variants": 2, "topology": {"n_minus_1_outages": 1}},
        "pv": {"penetration": 0.5, "kwp": 20.0},
        "wind": {"penetration": 1.0},
        "scenarios": {"n_scenarios_per_variant": 4},
        "opf": {},
        "settings": {"seed": 5, "num_processes": 1},
    }
    out = tmp_path / "out"
    generate(validate_config(data), out, root=tmp_path / "cache")
    assert {u.status for u in Manifest.load(out).units.values()} == {"done"}
    (network,) = read_table(out / "catalog" / "networks").to_pylist()
    assert (network["network_id"], network["source"]) == ("own/mesh", "local")
    for row in read_table(out / "variants" / "variants").to_pylist():
        topology = json.loads(row["perturbation"])["topology"]
        assert topology["closed"] == ["Line.tie"]  # the swap
        assert len(topology["opened"]) == 2  # a switch of the ring, then one outage
    der = pq.read_table(out / "scenarios" / "der", columns=["der_type"]).column("der_type")
    assert "wind" in der.to_pylist()
    assert power_flow_gap(out) <= TOLERANCE_PU
    assert opf_gap(out) <= TOLERANCE_PU
    reader = DatasetReader(out)
    meta = reader.opf(reader.meta.column("scenario_id").to_pylist())["opf/opf_meta"].to_pylist()
    labelled = [r["scenario_id"] for r in meta if r["opf_status"] in LABEL_STATUSES]
    specs = OPFScenarioSpec.from_dataset(reader, labelled)
    assert all(spec.wind_names for spec in specs.values())
    for sc in reader.scenarios(labelled):
        spec = specs[sc.scenario_id]
        e = evaluate_opf_scenario(
            sc, spec, spec.label_dispatch, model_at_state=reader.state_model(sc)
        )
        assert e.feasible, sc.scenario_id
        assert abs(e.objective_gap_rel) <= 1e-5
    assert croissant(out)["license"] == ["custom"]
