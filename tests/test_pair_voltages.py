"""Nominal voltage of a node pair: one rule for the OPF bounds, the statistics and the trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.model.ground import pair_nominal_v
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.scenarios.der import pair_base_v
from tests.circuits import SPLIT_PHASE, write_circuit


def test_pairs_of_a_split_phase_service(tmp_path: Path) -> None:
    """Each half is 120 V to the centre tap and to ground, the two halves 240 V apart (twice the
    half, not √3 times it); the OPF's bounds and the trip use the same nominal."""
    write_circuit(tmp_path / "src", SPLIT_PHASE)
    model = prepare_network(
        Network(id="t/x", source="src", master="master.dss"), root=tmp_path
    ).model
    at = {n.conductor: n.idx for n in model.nodes if n.bus == "h"}
    pairs = [(at["s1"], at["n"]), (at["s2"], GROUND), (at["s1"], at["s2"])]
    half = model.nodes[at["s1"]].nominal_v_ln
    assert half == pytest.approx(120.0)
    nominal = pair_nominal_v(model, np.array(pairs))
    assert nominal.tolist() == pytest.approx([half, half, 2 * half])
    assert [pair_base_v(model, p, q) for p, q in pairs] == pytest.approx(nominal.tolist())
