"""The Kron view on catalog networks, computed from their stored tables."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.prepare import load_network
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.validate.closed_loop import closed_loop
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve
from tests.test_kron_edges import base_case

pytestmark = [pytest.mark.conformance, pytest.mark.network_data]


@pytest.mark.parametrize("network_id", ["csiro_enwl/n01_f1", "csiro_enwl/n21_f3"])
def test_the_view_is_csiros_kron_model(
    network_master: Callable[[str], Path], network_id: str
) -> None:
    """The principal submatrix of the four-wire model is the admittance of CSIRO's own
    Kron-reduced files, and the view of the base case solves to their OpenDSS voltages."""
    network_master(network_id)
    network = load_catalog().network(network_id)
    full = load_network(network)
    theirs = load_network(network.with_representation("kron"))
    sc = base_case(full)
    assert closed_loop(sc).max_dv_pu < 1e-8
    view = kron_reduce(sc)
    names = [n.opendss_node for n in view.variant.model.nodes]
    position = {n.opendss_node: n.idx for n in theirs.model.nodes}
    assert sorted(names) == sorted(position)
    order = [position[n] for n in names]
    y_ref = theirs.model.ybus()[order][:, order]
    assert view.y_state is not None
    worst = abs(view.y_state - y_ref).max() / abs(y_ref).max()
    assert worst < 1e-12, worst  # measured 4e-16 and 9e-16
    v_ref = theirs.ctx.ynode_voltages()[theirs.ctx.ynode_positions(names)]
    dv = np.max(np.abs(kron_solve(sc).v - v_ref) / view.variant.base_v)
    assert dv < 1e-8, dv  # measured 3.4e-10: the engine's source angle, as the full model's


@pytest.mark.parametrize("network_id", ["ieee13", "edp/industrial", "csiro_enwl/n01_f1"])
def test_the_view_of_a_dataset(
    network_master: Callable[[str], Path], network_id: str, tmp_path: Path
) -> None:
    network_master(network_id)
    cfg = GenerationConfig.model_validate(
        {
            "dataset_name": "t",
            "networks": {"include": [network_id]},
            "variants": {"n_variants": 1},
            "scenarios": {"n_scenarios_per_variant": 3},
            "settings": {"seed": 2, "num_processes": 1},
        }
    )
    generate(cfg, tmp_path / "out")
    reader = DatasetReader(tmp_path / "out")
    ids = reader.meta.column("scenario_id").to_pylist()
    for sc in reader.scenarios(ids):
        assert sc.pf_status == "converged"
        k = kron_solve(sc)
        assert k.max_dv_pu is not None
        if network_id == "ieee13":  # Kron-reduced at the source: its own view
            assert kron_reduce(sc) is sc
            assert k.max_dv_pu <= 1e-6
        else:  # edp/industrial: its neutrals carry no current (|V_n| ~ 2e-9 V), gap ~ 1e-8 pu;
            # csiro_enwl/n01_f1: 3e-3..5e-3 pu
            assert kron_reduce(sc) is not sc
            assert k.max_dv_pu < 0.05, k.max_dv_pu
