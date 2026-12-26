"""Exact linear constraints and feasible parameterization of the state estimator, on circuits
built by hand and solved exactly (linear: every unit branch draws a known current)."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.state_estimation.constraints import (
    AmbiguousReferenceError,
    ConstraintSizeLimitError,
    StateCoordinates,
    UnsupportedNetworkError,
    complex_to_scaled,
    constraint_residual,
    linear_constraints,
    scaled_to_complex,
)

KV_LN = 0.23
ANGLE = {"a": 0.0, "b": -120.0, "c": 120.0}
Z_LINE = np.array(
    [
        [0.25 + 0.45j, 0.05 + 0.20j, 0.05 + 0.18j, 0.05 + 0.16j],
        [0.05 + 0.20j, 0.25 + 0.45j, 0.05 + 0.20j, 0.05 + 0.17j],
        [0.05 + 0.18j, 0.05 + 0.20j, 0.25 + 0.45j, 0.05 + 0.18j],
        [0.05 + 0.16j, 0.05 + 0.17j, 0.05 + 0.18j, 0.35 + 0.50j],
    ]
)
"""Series impedance (ohm) of a four-wire section a, b, c, n, mutually coupled."""


def node(idx: int, bus: str, conductor: str, *, source: bool = False) -> Node:
    return Node(idx, bus, conductor, f"{bus}.{conductor}", KV_LN, is_source=source)


def series(name: str, ends: Sequence[list[int]], y: NDArray[np.complex128], cls: str) -> Element:
    """A two-terminal element of series admittance matrix ``y`` (S) between its terminals."""
    return Element(0, name, cls, True, list(ends), np.block([[y, -y], [-y, y]]))


def line(name: str, a: list[int], b: list[int], z: NDArray[np.complex128]) -> Element:
    return series(name, (a, b), np.linalg.inv(np.atleast_2d(z)), "line")


def to_ground(name: str, k: int, y: complex, cls: str) -> Element:
    return series(name, ([k], [GROUND]), np.array([[y]]), cls)


def load(name: str, terminal: list[int], n_phases: int | None, delta: bool = False) -> Element:
    is_delta = None if n_phases is None else delta
    return Element(0, name, "load", False, [terminal], n_phases=n_phases, is_delta=is_delta)


def circuit(nodes: list[Node], *elements: Element) -> ElectricalModel:
    indexed = [dataclasses.replace(e, idx=i) for i, e in enumerate(elements)]
    return ElectricalModel("t/se", "t/se/v", nodes, indexed)


def branches(model: ElectricalModel) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for e in model.elements:
        if e.element_class == "load" and e.enabled:
            found = unit_branches(model, e)
            assert found is not None
            out += found
    return out


def incidence(model: ElectricalModel) -> NDArray[np.float64]:
    """``B`` built from its definition: ``e_k`` per source node, ``e_p - e_q`` per branch."""
    cols = []
    for k in model.source_nodes():
        cols.append(np.eye(model.n_nodes)[k])
    for p, q in branches(model):
        col = np.zeros(model.n_nodes)
        col[p] = 1.0
        if q != GROUND:
            col[q] = -1.0
        cols.append(col)
    return np.column_stack(cols)


def solve(
    model: ElectricalModel, currents: Sequence[complex], z_source: complex = 0.01 + 0.05j
) -> NDArray[np.complex128]:
    """Node voltages (V): each source node behind ``z_source`` from its nominal phase voltage,
    each unit branch (in :func:`branches` order) drawing ``currents`` (A) out of ``p``; rotated
    so the phase-a source terminal sits at angle 0, as ``source_phase_a`` measures them."""
    y = model.ybus().toarray()
    j = np.zeros(model.n_nodes, dtype=np.complex128)
    for k in model.source_nodes():
        node_k = model.nodes[k]
        y[k, k] += 1.0 / z_source
        j[k] += node_k.base_v_ln * np.exp(1j * np.deg2rad(ANGLE[node_k.conductor])) / z_source
    for (p, q), i in zip(branches(model), currents, strict=True):
        j[p] -= i
        if q != GROUND:
            j[q] += i
    v = np.linalg.solve(y, j)
    (ref,) = [n.idx for n in model.nodes if n.is_source and n.conductor == "a"]
    return np.asarray(v * abs(v[ref]) / v[ref])


def two_wire(*extra: Element, source: bool = True) -> ElectricalModel:
    """230 V source phase, 1 ohm phase and 1 ohm neutral to a load across phase and neutral; the
    neutral returns to the grounded source star point."""
    nodes = [node(0, "src", "a", source=source), node(1, "ld", "a"), node(2, "ld", "n")]
    y = np.eye(2, dtype=np.complex128)
    return circuit(nodes, series("Line.l", ([0, GROUND], [1, 2]), y, "line"),
                   load("Load.ld", [1, 2], 1), *extra)  # fmt: skip


def feeder(*, shunts: bool = False) -> ElectricalModel:
    """Three-phase four-wire: source a, b, c (star point grounded) -> transit bus b1 -> bus b2
    with three phase-to-neutral loads and a delta load; with ``shunts``, the b2 neutral grounded
    through 5 + 2j ohm and a capacitor from b1's phase a to ground."""
    nodes = [node(k, "s", c, source=True) for k, c in enumerate("abc")]
    nodes += [node(3 + k, "b1", c) for k, c in enumerate("abcn")]
    nodes += [node(7 + k, "b2", c) for k, c in enumerate("abcn")]
    elements = [
        line("Line.l1", [0, 1, 2, GROUND], [3, 4, 5, 6], Z_LINE),
        line("Line.l2", [3, 4, 5, 6], [7, 8, 9, 10], 0.6 * Z_LINE),
        load("Load.a", [7, 10], 1),
        load("Load.b", [8, 10], 1),
        load("Load.c", [9, 10], 1),
        load("Load.d", [7, 8, 9], 3, delta=True),
    ]
    if shunts:
        elements += [
            to_ground("Reactor.ground", 10, 1.0 / (5.0 + 2.0j), "reactor"),
            to_ground("Capacitor.cap", 3, 2j * np.pi * 50 * 100e-6, "capacitor"),
        ]
    return circuit(nodes, *elements)


def feeder_currents(balanced: bool) -> list[complex]:
    """Currents (A) of :func:`feeder`'s branches: a-n, b-n, c-n, then the delta's ab, bc, ca."""
    wye = [20.0, 20.0, 20.0] if balanced else [25.0, 8.0, 14.0]
    delta = [6.0, 6.0, 6.0] if balanced else [9.0, 2.0, 5.0]
    angles = [0.0, -120.0, 120.0]
    out = [m * np.exp(1j * np.deg2rad(a - 25.0)) for m, a in zip(wye, angles, strict=True)]
    out += [m * np.exp(1j * np.deg2rad(a + 5.0)) for m, a in zip(delta, angles, strict=True)]
    return [complex(i) for i in out]


def test_the_two_wire_circuit_reduces_to_three_free_variables() -> None:
    model = two_wire()
    c = linear_constraints(model, "source_phase_a")
    assert model.n_nodes == 3
    assert c.coordinates.n_vars == 6
    assert c.n_physical_complex_eqs == 1  # (Y V)[1] + (Y V)[2] = 0
    np.testing.assert_allclose(c.left_null_b, [[0.0, 1.0, 1.0]] / np.sqrt(2.0), atol=1e-15)
    assert c.a_eq.shape == (3, 6)  # two real current balances and Im V[0] = 0
    assert c.n_free_vars == 3
    assert c.ref_node_idx == 0
    assert c.n_zero_injection_nodes == 0

    true = np.array([230.0, 225.0, 5.0], dtype=np.complex128)
    x = c.coordinates.to_scaled(true)
    assert np.abs(c.a_eq @ x).max() < 1e-13
    res = constraint_residual(c, true)
    assert res.max_current_residual_a < 1e-12
    assert res.max_eq_residual < 1e-13
    assert res.reference_re_v == 230.0
    assert res.reference_im_v == 0.0

    broken = constraint_residual(c, np.array([230.0, 225.0, 0.0], dtype=np.complex128))
    assert broken.max_current_residual_a == pytest.approx(5.0 / np.sqrt(2.0), rel=1e-12)
    assert broken.relative_residual == pytest.approx(5.0 / np.sqrt(2.0) / 5.0, rel=1e-12)

    # every V = [r, r - b, b] is feasible and the parameterization reaches it exactly
    rng = np.random.default_rng(0)
    for _ in range(3):
        r, b = 230.0 * rng.uniform(0.9, 1.1), complex(*rng.normal(0.0, 10.0, 2))
        v = np.array([r, r - b, b], dtype=np.complex128)
        np.testing.assert_allclose(c.to_complex(c.project(v)), v, rtol=0, atol=1e-10)


def test_a_shared_neutral_balances_the_phase_and_neutral_currents() -> None:
    """Two loads on phases a and b share the bus neutral: I_a + I_b + I_n = 0 there."""
    nodes = [node(0, "s", "a", source=True), node(1, "s", "b", source=True)]
    nodes += [node(2, "ld", "a"), node(3, "ld", "b"), node(4, "ld", "n")]
    model = circuit(
        nodes,
        line("Line.l", [0, 1, GROUND], [2, 3, 4], Z_LINE[np.ix_([0, 1, 3], [0, 1, 3])]),
        load("Load.a", [2, 4], 1),
        load("Load.b", [3, 4], 1),
    )
    c = linear_constraints(model, "source_phase_a")
    b = incidence(model)
    np.testing.assert_allclose(c.left_null_b @ b, 0.0, atol=1e-15)
    assert c.n_physical_complex_eqs == model.n_nodes - np.linalg.matrix_rank(b) == 1
    np.testing.assert_allclose(c.left_null_b, [[0, 0, 1, 1, 1]] / np.sqrt(3.0), atol=1e-15)

    v = solve(model, [12.0 * np.exp(-0.3j), 7.0 * np.exp(-2.4j)])
    yv = model.ybus() @ v
    assert abs(yv[2] + yv[3] + yv[4]) < 1e-11
    assert constraint_residual(c, v).max_current_residual_a < 1e-11


def test_every_conductor_of_a_transit_bus_injects_nothing() -> None:
    model = feeder()
    c = linear_constraints(model, "source_phase_a")
    transit = [n.idx for n in model.nodes if n.bus == "b1"]
    assert c.n_zero_injection_nodes == len(transit) == 4
    left = c.left_null_b
    for k in transit:  # e_k lies in the span of L: (Y V)[k] = 0 is implied
        e_k = np.eye(model.n_nodes)[k]
        np.testing.assert_allclose(left.T @ (left @ e_k), e_k, atol=1e-15)
    np.testing.assert_allclose(left @ incidence(model), 0.0, atol=1e-15)
    v = solve(model, feeder_currents(balanced=False))
    assert np.abs((model.ybus() @ v)[transit]).max() < 1e-10


def test_a_grounding_impedance_and_a_shunt_capacitor_stay_in_y_state() -> None:
    model = feeder(shunts=True)
    c = linear_constraints(model, "source_phase_a")
    v = solve(model, feeder_currents(balanced=False))
    res = constraint_residual(c, v)
    assert res.max_current_residual_a < 1e-11
    assert res.max_eq_residual < 1e-12
    neutral = 10
    assert abs(v[neutral]) > 0.1  # the resistively grounded neutral is off 0 V ...
    coords = c.coordinates
    for part in (coords.re_slice, coords.im_slice):  # ... and free to move
        assert np.linalg.norm(c.null_basis[part][neutral]) > 1e-3
    # the reactor counts: without it the same voltages break the neutral's balance
    plain = linear_constraints(feeder(), "source_phase_a")
    assert constraint_residual(plain, v).max_current_residual_a > 1e-3


@pytest.mark.parametrize("balanced", [True, False])
def test_a_four_wire_feeder_solution_is_feasible(balanced: bool) -> None:
    model = feeder()
    c = linear_constraints(model, "source_phase_a")
    v = solve(model, feeder_currents(balanced))
    assert constraint_residual(c, v).max_current_residual_a < 1e-11
    # 11 nodes; 5 clusters (b1's four conductors, b2 whole) and the reference: 11 rows
    assert c.n_physical_complex_eqs == 5
    assert c.a_eq.shape[0] == 11
    assert c.n_free_vars == 22 - 11

    assert np.linalg.norm(c.a_eq @ c.x0) < 1e-12
    v0 = c.to_complex(np.zeros(c.n_free_vars))
    assert v0[0].real > 0
    assert v0[0].imag == 0.0
    np.testing.assert_allclose(c.to_scaled(np.zeros(c.n_free_vars)), c.x0, rtol=0, atol=0)
    dy = np.random.default_rng(1).normal(size=c.n_free_vars)
    assert np.abs(c.a_eq @ c.to_scaled(dy)).max() < 1e-13
    assert c.to_complex(dy)[0].imag == 0.0
    np.testing.assert_allclose(c.to_complex(c.project(v)), v, rtol=0, atol=1e-9)


@pytest.mark.parametrize("reference", ["source_phase_b", "source_phase_c"])
def test_the_flat_start_puts_the_reference_phase_on_the_positive_real_axis(reference: str) -> None:
    c = linear_constraints(feeder(), reference)  # type: ignore[arg-type]
    ref = c.ref_node_idx
    assert ref is not None
    assert feeder().nodes[ref].conductor == reference[-1]
    v0 = c.to_complex(np.zeros(c.n_free_vars))
    assert v0[ref].real > 0.5 * KV_LN * 1e3
    assert v0[ref].imag == 0.0


def test_synchronized_measurements_pin_no_angle() -> None:
    for model in (two_wire(), feeder()):
        pinned = linear_constraints(model, "source_phase_a")
        free = linear_constraints(model, "synchronized")
        assert free.ref_node_idx is None
        assert free.n_free_vars == pinned.n_free_vars + 1
        assert np.linalg.norm(free.a_eq @ free.x0) < 1e-12
    res = constraint_residual(free, solve(model, feeder_currents(balanced=True)))
    assert res.reference_re_v is None
    assert res.reference_im_v is None


def unfed_island() -> ElectricalModel:
    nodes = [node(k, f"b{k}", "a", source=k == 0) for k in range(4)]
    open_switch = Element(0, "Line.sw", "switch", True, [[1], [2]], np.eye(2) * 1e-12 + 0j)
    return circuit(nodes, line("Line.l1", [0], [1], np.array(0.5 + 0.3j)), open_switch,
                   line("Line.l2", [2], [3], np.array(0.5 + 0.3j)),
                   load("Load.x", [3, GROUND], 1))  # fmt: skip


def delta_secondary() -> ElectricalModel:
    """A source feeding an ungrounded delta secondary: only the transformer ties it to ground."""
    nodes = [node(k, "s", c, source=True) for k, c in enumerate("abc")]
    nodes += [node(3 + k, "x", c) for k, c in enumerate("abc")]
    laplacian = (3 * np.eye(3) - np.ones((3, 3))) / 3 * (2.0 - 6.0j)
    xfmr = series("Transformer.t", ([0, 1, 2], [3, 4, 5]), laplacian + 1e-9 * np.eye(3),
                  "transformer")  # fmt: skip
    return circuit(nodes, xfmr, load("Load.d", [3, 4, 5], 3, delta=True))


@pytest.mark.parametrize(
    ("model", "match"),
    [
        (unfed_island(), "no source reaches"),
        (delta_secondary(), "numerical convention"),
        (two_wire(source=False), "no source node"),
        (two_wire(load("Load.bad", [GROUND, 1], None)), "not covered"),
    ],
    ids=["unfed_island", "conventional_zone", "no_source", "uncovered_unit"],
)
def test_unsupported_topologies_are_refused(model: ElectricalModel, match: str) -> None:
    with pytest.raises(UnsupportedNetworkError, match=match) as info:
        linear_constraints(model, "synchronized")
    assert info.value.status == "unsupported"


def test_a_missing_or_duplicated_reference_phase_is_ambiguous() -> None:
    with pytest.raises(AmbiguousReferenceError, match="0 source nodes on phase b") as info:
        linear_constraints(two_wire(), "source_phase_b")
    assert info.value.status == "ambiguous_reference"
    nodes = [*two_wire().nodes, node(3, "src2", "a", source=True)]
    twice = circuit(nodes, *two_wire().elements, line("Line.tie", [3], [1], np.array(1.0 + 0j)))
    with pytest.raises(AmbiguousReferenceError, match="2 source nodes"):
        linear_constraints(twice, "source_phase_a")
    assert linear_constraints(twice, "synchronized").ref_node_idx is None


def test_the_size_guard_refuses_before_any_dense_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("dense work before the size guard")

    monkeypatch.setattr(np.linalg, "svd", boom)
    monkeypatch.setattr(ElectricalModel, "ybus", boom)
    with pytest.raises(ConstraintSizeLimitError, match="3 nodes") as info:
        linear_constraints(two_wire(), "source_phase_a", max_dense_nodes=2)
    assert info.value.status == "size_limit"
    with pytest.raises(ConstraintSizeLimitError):
        linear_constraints(two_wire(), "source_phase_a", max_memory_mb=1e-6)


def test_the_scaled_coordinates_round_trip() -> None:
    v_scale = np.array([230.0, 6350.0, 230.0])
    v = np.array([231.0 - 4.0j, -3100.0 - 5400.0j, 2.0 + 1.0j])
    x = complex_to_scaled(v, v_scale)
    coords = StateCoordinates(v_scale)
    np.testing.assert_allclose(x[coords.re_slice], v.real / v_scale)
    np.testing.assert_allclose(x[coords.im_slice], v.imag / v_scale)
    np.testing.assert_allclose(scaled_to_complex(x, v_scale), v, rtol=1e-15)
    with pytest.raises(ValueError, match="scaled coordinates"):
        coords.to_complex(np.zeros(7))
    with pytest.raises(ValueError, match="finite positive"):
        StateCoordinates(np.array([230.0, 0.0]))
