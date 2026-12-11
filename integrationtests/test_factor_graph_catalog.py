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
        e = ds.evaluate_pf(g, g.v_pf_pu)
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
            assert st.conductors.ground_by_convention.any()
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
        e = ds.evaluate_opf(g, o.p_pu, o.q_pu)
        assert e.feasible, (network, e)
        # the label back to rounding (measured <= 1e-12 W); the evaluator's objective gap (a replay
        # at the stored float32 source voltage, ~7e-5 here) is its own: the costs are checked below
        assert max(e.dispatch.p_max_w, e.dispatch.q_max_var) <= 1e-9
        assert kcl_residual(g, o.v_pu, *g.opf_device_power()).backward() <= 1e-6
        ps = o.source_p_pu
        objective = o.source_c1_pu * ps + o.source_c2_pu * ps**2 + o.c1_pu @ o.p_pu
        assert objective + o.c2_pu @ o.p_pu**2 == pytest.approx(o.objective, rel=1e-6)
    assert set(labelled) == set(OPF_NETWORKS), labelled
