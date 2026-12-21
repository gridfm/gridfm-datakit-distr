"""The factor-graph view on catalog networks: IEEE 13, a CSIRO four-wire feeder, IEEE 123 (a
``ground_by_convention`` zone) and IEEE 8500 (split phase). Per-unit ``Y_state`` and Kirchhoff's
law at the labels, voltages back to the evaluation without error, the bus graph where it applies,
and OPF labels back to feasible dispatches."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario
from gridfm_datakit_distr.evaluation.factor_graph import evaluate_opf, evaluate_pf
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views.bus_graph import to_bus_graph
from gridfm_datakit_distr.views.factor_graph import (
    CONDUCTOR_CLASSES,
    FactorGraphDataset,
    kcl_residual,
)

pytestmark = [pytest.mark.network_data]

NETWORKS = ("ieee13", "csiro_enwl/n01_f1", "ieee123", "ieee8500")
OPF_NETWORKS = ("ieee13", "csiro_enwl/n01_f1", "ieee123")
CONFIG: dict[str, Any] = {
    "dataset_name": "fg",
    "variants": {"n_variants": 1},
    "loads": {"zip": {}},
    "pv": {"penetration": 0.3},
    "scenarios": {
        "n_scenarios_per_variant": 2,
        "source_unbalance": {"distribution": "uniform", "low": 0.0, "high": 0.01},
    },
    "settings": {"seed": 4, "num_processes": 1},
}


def dataset(
    network_master: Callable[[str], Path], out: Path, networks: tuple[str, ...], **extra: Any
) -> Path:
    for network in networks:
        network_master(network)
    cfg = {**CONFIG, "networks": {"include": list(networks)}, **extra}
    generate(GenerationConfig.model_validate(cfg), out)
    return out


def test_factor_graphs_of_catalog_networks(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    ds = FactorGraphDataset(dataset(network_master, tmp_path / "out", NETWORKS))
    seen: dict[str, set[str]] = {}
    for g in ds:
        st = g.static
        sc = ds.scenario(g)
        d = sp.diags(st.base_v)
        ref = d @ sc.y_state @ d / st.s_base_va
        assert abs(st.y_state_pu - ref).max() <= 1e-14 * abs(ref).max()
        k = kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu)
        assert k.backward() <= 1e-6, (st.network_id, k.backward())  # measured <= 2.5e-8
        e = evaluate_pf(ds, g, g.v_pf_pu)
        assert e.all_v_complex.max() <= 1e-14  # measured 2.5e-16
        assert e.predicted == e.actual
        seen[st.network_id] = {CONDUCTOR_CLASSES[c] for c in st.conductors.conductor}
        if {"s1", "s2"} & seen[st.network_id]:
            with pytest.raises(ValueError, match="split-phase"):
                to_bus_graph(st)
            continue
        bus = to_bus_graph(st)
        assert np.array_equal(bus.scatter(bus.gather(g.v_pf_pu)), g.v_pf_pu)
        blocks = np.abs(bus.y_self_pu).sum() + np.abs(bus.y_edge_pu).sum()
        assert blocks == pytest.approx(abs(st.y_state_pu).sum(), rel=1e-12)
        if st.network_id == "ieee123":  # bus 610, behind a delta-delta transformer
            c = st.conductors
            zone = c.ground_by_convention
            assert {c.bus_names[b] for b in c.bus_idx[zone]} == {"610"}
            assert not c.v_limit_mask[zone].any()  # no bound to ground there: pairwise ones
            assert not c.vmin_pu[zone].any()
            assert not c.vmax_pu[zone].any()
            in_zone = st.bounded_pairs[zone[st.bounded_pairs[:, 0]]]
            assert len(in_zone) == 3
            assert zone[in_zone[:, 1]].all()
    assert set(seen) == set(NETWORKS)
    assert "n" in seen["csiro_enwl/n01_f1"]
    assert {"s1", "s2"} <= seen["ieee8500"]


def test_opf_labels_of_catalog_networks(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    pytest.importorskip("casadi")
    out = dataset(network_master, tmp_path / "out", OPF_NETWORKS, opf={})
    ds = FactorGraphDataset(out, task="opf")
    labelled: dict[str, int] = {}
    for g in ds:
        o, network = g.opf, g.static.network_id
        assert o is not None
        labelled[network] = labelled.get(network, 0) + 1
        e = evaluate_opf(ds, g, o.p_pu, o.q_pu)
        assert e.feasible, (network, e)
        # the label back to rounding (measured <= 1e-12 W), and the evaluator's objective that of
        # the stored label itself: its gap (7e-5 on one ieee123 label, the float32 source voltage
        # on a stiff source) is none of the adapter's
        assert max(e.dispatch.p_max_w, e.dispatch.q_max_var) <= 1e-9
        sc = ds.scenario(g)
        spec = OPFScenarioSpec.from_dataset(ds.reader, [g.scenario_id])[g.scenario_id]
        stored = evaluate_opf_scenario(
            sc, spec, spec.label_dispatch, model_at_state=ds.reader.state_model(sc)
        )
        # The two paths differ by the per-unit round trip of the dispatch alone (1e-16 relative),
        # but the source's power is read through the stiff Y_s, Re(V_s^H Y_s (E - V_s)): a
        # rounding of eps64 in V_s moves it by up to eps64 ||Y_s|| ||V_s|| (||E|| + ||V_s||),
        # about 2 eps64 ||Y_s|| ||V_s||^2, times |c1| in cost units (economic costs: the source's
        # c2 is 0 and export is priced at import, else add their terms). On CSIRO's source (416 S,
        # three phases at 240 V) ||Y_s|| ||V_s||^2 is 7e7 W: eps64 times it is 1.6e-8 W, a
        # relative 4e-13 of objectives of 4e4 (measured: 1.1e-13). 64 roundings bound it (1e-6 W).
        src = g.static.source_nodes
        v_s = o.v_pu[src, 0] + 1j * o.v_pu[src, 1]
        y_s = np.linalg.norm(g.static.y_s_pu, 2) * np.linalg.norm(v_s) ** 2
        bound = 64 * np.finfo(np.float64).eps * y_s * abs(o.source_c1_pu)
        assert e.objective_pred == pytest.approx(stored.objective_pred, rel=0, abs=bound)
        assert kcl_residual(g, o.v_pu, *g.opf_device_power()).backward() <= 1e-6
        ps = o.source_p_pu
        objective = o.source_c1_pu * ps + o.source_c2_pu * ps**2 + o.c1_pu @ o.p_pu
        assert o.cq_pu is not None  # the reactive tie-break: economic's
        objective += o.c2_pu @ o.p_pu**2 + o.cq_pu @ o.q_pu**2
        assert objective == pytest.approx(o.objective, rel=1e-6)
    # seed-dependent: some seeds load ieee13's XFM1 1.2-1.5x, infeasible; passes at CI's seed
    assert set(labelled) == set(OPF_NETWORKS), labelled
