"""Nominal voltage of a node pair: one rule for the OPF bounds, the statistics and the trip; the
pairs the OPF bounds."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.ground import capacitive_zones
from gridfm_datakit_distr.model.pairs import (
    branch_nominal_v,
    pair_nominal_v,
    pair_voltages,
    phase_neutral_pairs,
    voltage_bound_pairs,
)
from gridfm_datakit_distr.model.units import SQRT3
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from tests.circuits import DELTA_DELTA_CABLE, FOUR_WIRE, SPLIT_PHASE, write_circuit


def model_of(root: Path, circuit: dict[str, str]) -> ElectricalModel:
    write_circuit(root / "src", circuit)
    return prepare_network(Network(id="t/x", source="src", master="master.dss"), root=root).model


def named(model: ElectricalModel, pairs: np.ndarray) -> list[tuple[str, str]]:
    def name(k: int) -> str:
        return "0" if k == GROUND else f"{model.nodes[k].bus}.{model.nodes[k].conductor}"

    return [(name(int(p)), name(int(q))) for p, q in pairs]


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


def test_an_ungrounded_capacitive_zone_is_bounded_phase_to_phase(tmp_path: Path) -> None:
    """Behind a delta-delta transformer the cable's capacitance alone ties the zone to ground:
        its buses without neutral are bounded on their rings, a-b, b-c, c-a, at √3 times the nominal
        line-to-neutral voltage, not to ground; the statistics' pairs stay to ground there. Read as
    grounded, the zone's phases would be bounded to ground, and its delta units across."""
    model = model_of(tmp_path, DELTA_DELTA_CABLE)
    (zone,) = capacitive_zones(model)
    pairs = voltage_bound_pairs(model)
    inside = pairs[np.isin(pairs[:, 0], zone)]
    assert named(model, inside) == [
        ("x.a", "x.b"), ("x.b", "x.c"), ("x.c", "x.a"),
        ("y.a", "y.b"), ("y.b", "y.c"), ("y.c", "y.a"),
    ]  # fmt: skip
    ln = model.nodes[zone[0]].nominal_v_ln
    np.testing.assert_allclose(pair_nominal_v(model, inside), SQRT3 * ln, rtol=1e-15)
    outside = pairs[~np.isin(pairs[:, 0], zone)]
    assert (outside[:, 1] == GROUND).all()  # the grounded MV side: phase to ground
    stats = phase_neutral_pairs(model)
    assert (stats[np.isin(stats[:, 0], zone), 1] == GROUND).all()
    grounded = voltage_bound_pairs(model, ungrounded=())  # read as grounded: to ground, and
    assert np.array_equal(grounded[: len(stats)], stats)  # the delta units' branches at y
    assert named(model, grounded[len(stats) :]) == [("y.a", "y.b"), ("y.b", "y.c"), ("y.a", "y.c")]


OPEN_DELTA = """\
New Line.l2 bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 linecode=lc4 length=0.1 units=km
New Load.open bus1=b2.1.2.3 phases=2 conn=delta kV=0.4 kW=4 kvar=1 model=1
New Load.ca bus1=b2.3.1 phases=1 kV=0.4 kW=2 kvar=0.5 model=1
New Load.house2 bus1=b2.2.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
Set VoltageBases"""


def test_delta_and_split_phase_units_on_grounded_buses_add_their_pairs(tmp_path: Path) -> None:
    """On a grounded four-wire feeder each phase stays bounded to its neutral; every branch of a
    delta or phase-to-phase unit adds its phase-to-phase pair once, first phase first: the
    three-phase delta's ring at b1, the open delta's a-b and b-c at b2 and a phase-to-phase
    load's c-a there, as a-c. A split-phase service's 240 V load adds s1-s2, at twice the
    120 V half. Both nodes of a pair share a base, so the OPF's scaling by the first is exact."""
    four = model_of(tmp_path / "four", {"master.dss": FOUR_WIRE["master.dss"].replace(
        "Set VoltageBases", OPEN_DELTA)})  # fmt: skip
    pairs = voltage_bound_pairs(four)
    base = phase_neutral_pairs(four)
    assert np.array_equal(pairs[: len(base)], base)
    assert (base[:, 1] != GROUND).all()  # every phase to its bus's neutral
    assert named(four, pairs[len(base) :]) == [
        ("b1.a", "b1.b"), ("b1.b", "b1.c"), ("b1.a", "b1.c"),
        ("b2.a", "b2.b"), ("b2.b", "b2.c"), ("b2.a", "b2.c"),
    ]  # fmt: skip
    extra = pairs[len(base) :]
    ln = four.nodes[int(extra[0, 0])].nominal_v_ln
    np.testing.assert_allclose(pair_nominal_v(four, extra), SQRT3 * ln, rtol=1e-15)
    split = model_of(tmp_path / "split", SPLIT_PHASE)
    pairs = voltage_bound_pairs(split)
    base = phase_neutral_pairs(split)
    assert named(split, pairs[len(base) :]) == [("h.s1", "h.s2")]
    (p, q) = pairs[-1]
    assert branch_nominal_v(split, p, q) == pytest.approx(2.0 * split.nodes[p].nominal_v_ln)
    assert branch_nominal_v(split, p, q) == pytest.approx(240.0)
    for model in (four, split):
        pairs = voltage_bound_pairs(model)
        pp = pairs[pairs[:, 1] != GROUND]
        vb = model.base_v()
        assert np.array_equal(vb[pp[:, 0]], vb[pp[:, 1]])


def test_the_zones_need_every_yprim(tmp_path: Path) -> None:
    """Without the Yprim of an enabled power-delivery element (a regulator off its network
    state) a zone's grounding is unknown: refused, unless the zones are given."""
    model = model_of(tmp_path, DELTA_DELTA_CABLE)
    stripped = replace(model, elements=[
        replace(e, yprim=None) if e.element_class == "transformer" else e
        for e in model.elements
    ])  # fmt: skip
    with pytest.raises(ValueError, match=r"no Yprim for Transformer\.dd"):
        voltage_bound_pairs(stripped)
    ungrounded = {i for z in capacitive_zones(model) for i in z}
    assert np.array_equal(voltage_bound_pairs(stripped, ungrounded), voltage_bound_pairs(model))
