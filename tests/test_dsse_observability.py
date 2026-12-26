"""Analytic measurement Jacobians against finite differences of the exact operators."""

from __future__ import annotations

import dataclasses
from typing import get_args

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.jacobian import (
    dense_jacobian,
    directional_derivative,
    sparse_jacobian,
)
from gridfm_datakit_distr.measurements.operators import CompiledOperators, compile_operators
from gridfm_datakit_distr.measurements.types import ChannelKind, ChannelSpec
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.state_estimation.constraints import StateCoordinates
from tests.test_dsse_constraints import Z_LINE
from tests.test_measurement_operators import (
    TWO_WIRE_CHANNELS,
    channel,
    layout_of,
    series_yprim,
    two_wire,
)

ALL_KINDS = set(get_args(ChannelKind))


def flipped(spec: ChannelSpec) -> ChannelSpec:
    return dataclasses.replace(spec, channel_id=spec.channel_id + "/flipped", sign=-1.0)


# ---------------------------------------------------------------- circuits


def transformer_yprim(y: complex, ratio: float) -> NDArray[np.complex128]:
    """Three single-phase windings, phase to neutral on both sides, ``ratio`` : 1, series
    admittance ``y`` (S) on the secondary; positions primary a, b, c, n then secondary a, b, c,
    n. Winding ``k`` carries ``y (V_pk - V_pn) / ratio - y (V_sk - V_sn)``."""
    out = np.zeros((8, 8), dtype=np.complex128)
    for k in range(3):
        g = np.zeros(8)
        g[k], g[3], g[4 + k], g[7] = 1.0 / ratio, -1.0 / ratio, -1.0, 1.0
        out += y * np.outer(g, g)
    return out


def four_wire() -> ElectricalModel:
    """11 kV source, grounded-wye transformer to a 400 V four-wire bus, its neutral grounded
    through 0.5 ohm, a coupled four-wire line to a bus with two loads and a PV system, each
    phase to neutral."""
    nodes = [Node(k, "mv", c, f"mv.{k + 1}", 6.35, is_source=True) for k, c in enumerate("abc")]
    nodes += [Node(3 + k, "lv", c, f"lv.{k + 1}", 0.23) for k, c in enumerate("abcn")]
    nodes += [Node(7 + k, "ld", c, f"ld.{k + 1}", 0.23) for k, c in enumerate("abcn")]
    elements = [
        Element(0, "Transformer.t", "transformer", True, [[0, 1, 2, GROUND], [3, 4, 5, 6]],
                transformer_yprim(1.0 / (0.004 + 0.012j), 6350.0 / 230.0)),
        Element(1, "Line.l", "line", True, [[3, 4, 5, 6], [7, 8, 9, 10]], series_yprim(Z_LINE)),
        Element(2, "Reactor.ng", "reactor", True, [[6], [GROUND]], series_yprim(0.5 + 0j)),
        Element(3, "Load.a", "load", False, [[7, 10]], n_phases=1, is_delta=False),
        Element(4, "PVSystem.pv", "pvsystem", False, [[8, 10]], n_phases=1, is_delta=False),
        Element(5, "Load.c", "load", False, [[9, 10]], n_phases=1, is_delta=False),
    ]  # fmt: skip
    return ElectricalModel("four_wire", "four_wire/base", nodes, elements)


FOUR_WIRE_CHANNELS = [
    channel("mv/v_mag", "v_mag", node_p=0, node_q=1),
    channel("mv/v_re", "v_re", node_p=1, node_q=GROUND),
    channel("mv/v_im", "v_im", node_p=2, node_q=GROUND),
    *(
        channel(f"tr/{kind}/t{t}c{k}", kind, element_idx=0, terminal=t, conductor_pos=k)
        for kind in ("i_mag", "i_re", "i_im")
        for t, k in ((0, 0), (0, 2), (1, 1), (1, 3))
    ),
    *(
        channel(f"{name}/{kind}/t{t}", kind, element_idx=e, terminal=t)
        for kind in ("p_terminal", "q_terminal")
        for name, e in (("tr", 0), ("line", 1))
        for t in (0, 1)
    ),
    channel("line/i_mag/n", "i_mag", element_idx=1, terminal=1, conductor_pos=3),
    channel("lv/v_mag", "v_mag", node_p=3, node_q=6),
    channel("lv/v_im", "v_im", node_p=4, node_q=6),
    channel("lv/v_n", "v_mag", node_p=6, node_q=GROUND),
    *(
        channel(f"{name}/{kind}", kind, node_p=p, node_q=10)
        for name, p in (("load_a", 7), ("pv", 8))
        for kind in ("p_service", "q_service", "v_mag", "v_re")
    ),
    channel("load_c/p", "p_pseudo", node_p=9, node_q=10),
    channel("load_c/q", "q_pseudo", node_p=9, node_q=10),
]


def four_wire_point() -> NDArray[np.complex128]:
    """Nominal phasors perturbed by 5 % at random; a few volts on each neutral."""
    rng = np.random.default_rng(7)
    angle = {"a": 0.0, "b": -2.0 * np.pi / 3.0, "c": 2.0 * np.pi / 3.0}
    v = np.zeros(11, dtype=np.complex128)
    for node in four_wire().nodes:
        noise = rng.standard_normal() + 1j * rng.standard_normal()
        if node.conductor == "n":
            v[node.idx] = 3.0 * noise
        else:
            v[node.idx] = node.base_v_ln * np.exp(1j * angle[node.conductor]) * (1 + 0.05 * noise)
    return v


TWO_WIRE_POINT = np.array([230.0 + 3.0j, 221.0 - 4.0j, 6.0 + 2.0j], dtype=np.complex128)
"""A generic point: every quantity complex, no magnitude near zero."""


def case(name: str) -> tuple[ElectricalModel, list[ChannelSpec], NDArray[np.complex128]]:
    if name == "two_wire":
        channels = [*TWO_WIRE_CHANNELS, flipped(TWO_WIRE_CHANNELS[3])]
        return two_wire(), channels, TWO_WIRE_POINT
    channels = [
        *FOUR_WIRE_CHANNELS,
        flipped(FOUR_WIRE_CHANNELS[3]),
        flipped(FOUR_WIRE_CHANNELS[-1]),
    ]
    return four_wire(), channels, four_wire_point()


def compiled_case(name: str) -> tuple[CompiledOperators, NDArray[np.complex128], StateCoordinates]:
    model, channels, v = case(name)
    assert {c.kind for c in channels} == ALL_KINDS
    return compile_operators(model, layout_of(model, channels)), v, StateCoordinates.of(model)


# ---------------------------------------------------------------- Jacobian


def finite_differences(
    compiled: CompiledOperators, coords: StateCoordinates, v: NDArray[np.complex128], step: float
) -> NDArray[np.float64]:
    """Central differences of ``h`` in the scaled coordinates, one column per coordinate."""
    x = coords.to_scaled(v)
    columns = []
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = step
        up = compiled.evaluate(coords.to_complex(x + e))
        down = compiled.evaluate(coords.to_complex(x - e))
        columns.append((up - down) / (2.0 * step))
    return np.column_stack(columns)


@pytest.mark.parametrize("name", ["two_wire", "four_wire"])
@pytest.mark.parametrize("step", [1e-5, 1e-6, 1e-7])
def test_jacobian_matches_finite_differences(name: str, step: float) -> None:
    compiled, v, coords = compiled_case(name)
    analytic, undefined = dense_jacobian(compiled, v, v_scale=coords.v_scale)
    assert undefined == ()
    assert analytic.shape == (len(compiled.channel_ids), coords.n_vars)
    numeric = finite_differences(compiled, coords, v, step)
    row_scale = np.abs(analytic).max(axis=1, keepdims=True)
    assert (row_scale > 0).all()
    # Error relative to each row's largest entry, with an absolute floor for exact zeros.
    error = np.abs(numeric - analytic)
    assert (error <= 1e-5 * row_scale + 1e-9).all(), np.max(error / (row_scale + 1e-300))
    # Both the real and the imaginary voltage blocks carry derivatives.
    assert np.abs(analytic[:, coords.re_slice]).max() > 0
    assert np.abs(analytic[:, coords.im_slice]).max() > 0


@pytest.mark.parametrize("name", ["two_wire", "four_wire"])
def test_sparse_dense_and_directional_agree(name: str) -> None:
    compiled, v, coords = compiled_case(name)
    sparse = sparse_jacobian(compiled, v)
    dense, undefined = dense_jacobian(compiled, v)
    assert sparse.matrix.dtype == np.float64
    assert sparse.matrix.shape == dense.shape == (len(compiled.channel_ids), coords.n_vars)
    np.testing.assert_array_equal(sparse.matrix.toarray(), dense)
    assert sparse.undefined_channels == undefined == ()
    dv = np.array([1.0, 1.0j]) @ np.random.default_rng(3).standard_normal((2, coords.n_nodes))
    along, _ = directional_derivative(compiled, v, dv)
    expected = dense @ np.concatenate((dv.real, dv.imag))
    np.testing.assert_allclose(along, expected, rtol=1e-13, atol=1e-13 * np.abs(expected).max())
    t = 1e-4  # the raw coordinates: a central difference along dv itself
    numeric = (compiled.evaluate(v + t * dv) - compiled.evaluate(v - t * dv)) / (2.0 * t)
    np.testing.assert_allclose(along, numeric, rtol=1e-6, atol=1e-6 * np.abs(along).max())


def test_scaling_and_mask_select_columns_and_rows() -> None:
    compiled, v, coords = compiled_case("four_wire")
    raw, _ = dense_jacobian(compiled, v)
    scaled, _ = dense_jacobian(compiled, v, v_scale=coords.v_scale)
    np.testing.assert_allclose(scaled, raw * np.concatenate((coords.v_scale,) * 2), rtol=1e-15)
    mask = np.random.default_rng(5).random(len(compiled.channel_ids)) < 0.5
    picked, _ = dense_jacobian(compiled, v, mask=mask)
    np.testing.assert_array_equal(picked, raw[mask])
    none, undefined = dense_jacobian(compiled, v, mask=np.zeros_like(mask))
    assert none.shape == (0, coords.n_vars)
    assert undefined == ()


def test_sign_flips_the_row() -> None:
    compiled, v, _ = compiled_case("two_wire")
    jac, _ = dense_jacobian(compiled, v)
    original = compiled.channel_ids.index(TWO_WIRE_CHANNELS[3].channel_id)
    np.testing.assert_array_equal(jac[-1], -jac[original])


def test_bilinear_reactive_power_by_hand() -> None:
    """``q_service`` at ``(1, 2)`` is ``Im(U conj(V_0 - V_1))``, ``U = V_1 - V_2``: its gradient
    from the product rule, written out coordinate by coordinate."""
    model = two_wire()
    compiled = compile_operators(model, layout_of(model, [TWO_WIRE_CHANNELS[19]]))
    v = TWO_WIRE_POINT
    u, i = v[1] - v[2], v[0] - v[1]  # Q = Im(u) Re(i) - Re(u) Im(i)
    d_u = np.array([0.0, 1.0, -1.0])
    d_i = np.array([1.0, -1.0, 0.0])
    d_re = -i.imag * d_u + u.imag * d_i  # dQ/dRe V
    d_im = i.real * d_u - u.real * d_i  # dQ/dIm V
    jac, _ = dense_jacobian(compiled, v)
    np.testing.assert_allclose(jac[0], np.concatenate((d_re, d_im)), rtol=1e-14, atol=1e-12)


def test_magnitude_at_zero_is_undefined_not_nan() -> None:
    model = two_wire()
    head_i = channel("head/i", "i_mag", element_idx=0, terminal=0, conductor_pos=0)
    neutral = channel("meter/vn", "v_mag", node_p=2, node_q=GROUND)
    head_v = channel("head/v", "v_mag", node_p=0, node_q=GROUND)
    compiled = compile_operators(model, layout_of(model, [head_v, head_i, neutral]))
    v = np.array([230.0, 230.0, 0.0], dtype=np.complex128)  # no current, neutral at 0 V
    result = sparse_jacobian(compiled, v)
    assert result.undefined_channels == (1, 2)
    jac = result.matrix.toarray()
    assert np.isfinite(jac).all()
    assert not jac[1:].any()
    assert jac[0].any()
    along, undefined = directional_derivative(compiled, v, np.ones(3, dtype=np.complex128))
    assert undefined == (1, 2)
    assert np.isfinite(along).all()
    assert not along[1:].any()
    masked = sparse_jacobian(compiled, v, mask=np.array([True, False, True]))
    assert masked.undefined_channels == (2,)
    assert sparse_jacobian(compiled, v + 1e-6, mag_floor=1e-3).undefined_channels == (1, 2)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"v": np.ones(2, dtype=np.complex128)}, "voltages must have shape"),
        ({"v": np.array([1.0, np.nan, 1.0], dtype=np.complex128)}, "voltages must be finite"),
        ({"mask": np.ones(3, dtype=np.int64)}, "mask"),
        ({"mask": np.ones(2, dtype=np.bool_)}, "mask"),
        ({"v_scale": np.array([230.0, 0.0, 230.0])}, "v_scale"),
        ({"v_scale": np.ones(2)}, "v_scale"),
        ({"mag_floor": -1.0}, "mag_floor"),
    ],
)
def test_jacobian_rejects_bad_inputs(changes: dict[str, object], match: str) -> None:
    model = two_wire()
    compiled = compile_operators(model, layout_of(model, TWO_WIRE_CHANNELS[:3]))
    arguments: dict[str, object] = {"v": TWO_WIRE_POINT, **changes}
    v = arguments.pop("v")
    with pytest.raises(ValueError, match=match):
        sparse_jacobian(compiled, v, **arguments)  # type: ignore[arg-type]


def test_directional_derivative_checks_the_change() -> None:
    model = two_wire()
    compiled = compile_operators(model, layout_of(model, TWO_WIRE_CHANNELS[:3]))
    with pytest.raises(ValueError, match="voltage change"):
        directional_derivative(compiled, TWO_WIRE_POINT, np.ones(2, dtype=np.complex128))
