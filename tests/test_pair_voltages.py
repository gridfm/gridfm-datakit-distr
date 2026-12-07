"""Nominal voltage of a node pair: one rule for the OPF bounds, the statistics and the trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.model.electrical import GROUND
from gridfm_datakit_distr.model.pairs import branch_nominal_v, pair_nominal_v, pair_voltages
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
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
    assert [branch_nominal_v(model, p, q) for p, q in pairs] == pytest.approx(nominal.tolist())


def test_pair_voltages_read_ground_as_zero_on_any_shape() -> None:
    """Ground (-1) reads 0 V, never the last node; empty and single-node arrays included, one
    scenario per row of a 2-D array."""
    none = np.zeros((0, 2), dtype=np.int64)
    assert pair_voltages(np.zeros(0, dtype=complex), none).shape == (0,)
    one = np.array([5 + 1j])
    np.testing.assert_array_equal(pair_voltages(one, np.array([[0, GROUND], [0, 0]])), [5 + 1j, 0])
    v = np.array([[1 + 0j, 2, 3], [4, 5, 6]])
    pairs = np.array([[0, GROUND], [2, 1], [1, 2]])
    np.testing.assert_array_equal(pair_voltages(v, pairs), [[1, 1, -1], [4, 1, -1]])
    np.testing.assert_array_equal(pair_voltages(v[1], pairs), [4, 1, -1])
