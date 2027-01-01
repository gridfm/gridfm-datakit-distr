"""Tests for the measurement records and the exact forward operators h(V)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.operators import (
    align_reference_frame,
    compile_operators,
    evaluate_channels,
    reference_source_node,
)
from gridfm_datakit_distr.measurements.types import (
    CHANNEL_UNITS,
    ChannelKind,
    ChannelSpec,
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
    SampleKey,
    SensorSpec,
    UnitConnection,
    decode_unit_connections,
    encode_unit_connections,
)
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node


def series_yprim(z: NDArray[np.complex128] | complex) -> NDArray[np.complex128]:
    """Yprim of a series element of impedance matrix ``z``: ``[[Y, -Y], [-Y, Y]]``."""
    y = np.linalg.inv(np.atleast_2d(np.asarray(z, dtype=np.complex128)))
    return np.block([[y, -y], [-y, y]]).astype(np.complex128)


def channel(channel_id: str, kind: ChannelKind, **location: int) -> ChannelSpec:
    """A channel of the sensor named by the id's first segment (``sensor/...``)."""
    sensor = channel_id.partition("/")[0]
    return ChannelSpec(channel_id, sensor, kind, CHANNEL_UNITS[kind], **location)  # type: ignore[arg-type]


def layout_of(model: ElectricalModel, channels: list[ChannelSpec]) -> MeasurementLayout:
    """The channels grouped into one line sensor per sensor id."""
    by_sensor: dict[str, list[str]] = {}
    for c in channels:
        by_sensor.setdefault(c.sensor_id, []).append(c.channel_id)
    sensors = tuple(SensorSpec(s, "line_sensor", s, tuple(ids)) for s, ids in by_sensor.items())
    return MeasurementLayout(
        model.network_id, model.variant_id, None, "source_phase_a", sensors, tuple(channels)
    )


def read(
    model: ElectricalModel, channels: list[ChannelSpec], v: NDArray[np.complex128]
) -> dict[str, float]:
    layout = layout_of(model, channels)
    return dict(zip(layout.channel_ids, evaluate_channels(model, layout, v), strict=True))


# ---------------------------------------------------------------- two-wire hand check


def two_wire() -> ElectricalModel:
    """230 V single phase, return grounded at the source: 1 ohm phase wire, 1 ohm neutral wire
    to one customer."""
    nodes = [
        Node(0, "src", "a", "src.1", 0.23, is_source=True),
        Node(1, "cust", "a", "cust.1", 0.23),
        Node(2, "cust", "n", "cust.4", 0.23),
    ]
    elements = [
        Element(0, "Line.service", "line", True, [[0, GROUND], [1, 2]], series_yprim(np.eye(2))),
        Element(1, "Load.house", "load", False, [[1, 2]], n_phases=1, is_delta=False),
    ]
    return ElectricalModel("two_wire", "two_wire/base", nodes, elements)


V_IMPORT = np.array([230.0, 225.0, 5.0], dtype=np.complex128)
"""5 A drawn: 5 V drop on the phase wire, 5 V rise on the neutral, 220 V at the customer."""
V_EXPORT = np.array([230.0, 235.0, -5.0], dtype=np.complex128)
"""The same customer exporting 5 A: 240 V at the customer."""

TWO_WIRE_CHANNELS = [
    channel("head/v_mag", "v_mag", node_p=0, node_q=GROUND),
    channel("head/v_re", "v_re", node_p=0, node_q=GROUND),
    channel("head/v_im", "v_im", node_p=0, node_q=GROUND),
    channel("head/i_mag/c0", "i_mag", element_idx=0, terminal=0, conductor_pos=0),
    channel("head/i_re/c0", "i_re", element_idx=0, terminal=0, conductor_pos=0),
    channel("head/i_im/c0", "i_im", element_idx=0, terminal=0, conductor_pos=0),
    channel("head/i_mag/c1", "i_mag", element_idx=0, terminal=0, conductor_pos=1),
    channel("head/i_re/c1", "i_re", element_idx=0, terminal=0, conductor_pos=1),
    channel("head/p", "p_terminal", element_idx=0, terminal=0),
    channel("head/q", "q_terminal", element_idx=0, terminal=0),
    channel("far/p", "p_terminal", element_idx=0, terminal=1),
    channel("far/q", "q_terminal", element_idx=0, terminal=1),
    channel("far/i_re/c1", "i_re", element_idx=0, terminal=1, conductor_pos=1),
    channel("meter/v_mag", "v_mag", node_p=1, node_q=2),
    channel("meter/v_re", "v_re", node_p=1, node_q=2),
    channel("meter/v_im", "v_im", node_p=1, node_q=2),
    channel("meter/v_ground", "v_mag", node_p=1, node_q=GROUND),
    channel("meter/v_neutral", "v_re", node_p=2, node_q=GROUND),
    channel("meter/p", "p_service", node_p=1, node_q=2),
    channel("meter/q", "q_service", node_p=1, node_q=2),
    channel("pseudo/p", "p_pseudo", node_p=1, node_q=2),
    channel("pseudo/q", "q_pseudo", node_p=1, node_q=2),
]


def test_two_wire_every_operator_by_hand() -> None:
    h = read(two_wire(), TWO_WIRE_CHANNELS, V_IMPORT)
    expected = {
        "head/v_mag": 230.0,
        "head/v_re": 230.0,
        "head/v_im": 0.0,
        "head/i_mag/c0": 5.0,
        "head/i_re/c0": 5.0,  # into the line on the phase
        "head/i_im/c0": 0.0,
        "head/i_mag/c1": 5.0,  # the grounded return position
        "head/i_re/c1": -5.0,  # out of the line into ground
        "head/p": 1150.0,  # 230 V x 5 A sent, the neutral term at 0 V
        "head/q": 0.0,
        "far/p": -1100.0,  # 225 x (-5) + 5 x 5: the neutral term counts
        "far/q": 0.0,
        "far/i_re/c1": 5.0,  # the return current enters the line at the customer
        "meter/v_mag": 220.0,
        "meter/v_re": 220.0,
        "meter/v_im": 0.0,
        "meter/v_ground": 225.0,
        "meter/v_neutral": 5.0,
        "meter/p": 1100.0,  # 220 V x 5 A drawn
        "meter/q": 0.0,
        "pseudo/p": 1100.0,
        "pseudo/q": 0.0,
    }
    assert h.keys() == expected.keys()
    for cid, value in expected.items():
        assert h[cid] == pytest.approx(value, abs=1e-12), cid
    # 50 W lost: 5^2 x 1 ohm on each wire
    assert h["head/p"] + h["far/p"] == pytest.approx(2 * 5.0**2 * 1.0, abs=1e-12)


def test_reversed_flow_exports_negative_service_power() -> None:
    h = read(two_wire(), TWO_WIRE_CHANNELS, V_EXPORT)
    assert h["meter/v_mag"] == pytest.approx(240.0, abs=1e-12)
    assert h["meter/p"] == pytest.approx(-1200.0, abs=1e-12)  # 240 V x 5 A exported
    assert h["head/p"] == pytest.approx(-1150.0, abs=1e-12)  # flows back into the source
    assert h["far/p"] == pytest.approx(1200.0, abs=1e-12)
    assert h["head/i_re/c0"] == pytest.approx(-5.0, abs=1e-12)
    assert h["head/p"] + h["far/p"] == pytest.approx(50.0, abs=1e-12)


def test_sign_flips_the_reading() -> None:
    model = two_wire()
    plain = channel("m/p", "p_service", node_p=1, node_q=2)
    flipped = replace(plain, channel_id="m/p_flipped", sign=-1.0)
    h = read(model, [plain, flipped], V_IMPORT)
    assert h["m/p_flipped"] == -h["m/p"] == -1100.0


# ---------------------------------------------------------------- multi-element physics


def test_both_ends_of_a_lossy_coupled_line_sum_to_its_losses() -> None:
    z = np.array([[0.3 + 0.4j, 0.1 + 0.15j], [0.1 + 0.15j, 0.35 + 0.45j]])
    nodes = [
        Node(i, bus, c, f"{bus}.{k}", 0.23)
        for i, (bus, c, k) in enumerate(
            [("s", "a", 1), ("s", "b", 2), ("r", "a", 1), ("r", "b", 2)]
        )
    ]
    line = Element(0, "Line.coupled", "line", True, [[0, 1], [2, 3]], series_yprim(z))
    model = ElectricalModel("lossy", "lossy/base", nodes, [line])
    v = np.array([230, 230 * np.exp(-2.1j), 221 * np.exp(-0.03j), 219 * np.exp(-2.14j)])
    channels = [
        channel(f"{end}/{kind}", kind, element_idx=0, terminal=t)
        for t, end in enumerate(("send", "recv"))
        for kind in ("p_terminal", "q_terminal")
    ] + [
        channel(f"recv/{kind}/c{k}", kind, element_idx=0, terminal=1, conductor_pos=k)
        for kind in ("i_re", "i_im")
        for k in range(2)
    ]
    h = read(model, channels, v)
    i = np.linalg.solve(z, v[:2] - v[2:])  # series currents, from the impedances alone
    p_loss = float(np.real(np.conj(i) @ z.real @ i))  # I^H R I
    q_loss = float(np.real(np.conj(i) @ z.imag @ i))  # I^H X I
    assert p_loss > 0
    assert q_loss > 0
    assert h["send/p_terminal"] + h["recv/p_terminal"] == pytest.approx(p_loss, rel=1e-12)
    assert h["send/q_terminal"] + h["recv/q_terminal"] == pytest.approx(q_loss, rel=1e-12)
    for k in range(2):  # the current leaves the line at the receiving end
        assert h[f"recv/i_re/c{k}"] == pytest.approx(-i[k].real, rel=1e-12)
        assert h[f"recv/i_im/c{k}"] == pytest.approx(-i[k].imag, rel=1e-12)


def test_phase_to_phase_voltage() -> None:
    nodes = [Node(0, "x", "a", "x.1", 0.23), Node(1, "x", "b", "x.2", 0.23)]
    model = ElectricalModel("pp", "pp/base", nodes, [])
    v = np.array([230.0, 230.0 * np.exp(-2j * np.pi / 3)])
    channels = [channel(f"m/{k}", k, node_p=0, node_q=1) for k in ("v_mag", "v_re", "v_im")]
    h = read(model, channels, v)
    assert h["m/v_mag"] == pytest.approx(230.0 * np.sqrt(3), rel=1e-14)
    assert h["m/v_re"] == pytest.approx((v[0] - v[1]).real, rel=1e-14)
    assert h["m/v_im"] == pytest.approx((v[0] - v[1]).imag, rel=1e-14)


def transformer(tap: float) -> ElectricalModel:
    """A single-phase two-winding transformer, ratio ``tap`` : 1, series ``z`` on the
    secondary side; both windings grounded."""
    y = 1.0 / TRANSFORMER_Z
    yprim = np.array([[y / tap**2, -y / tap], [-y / tap, y]], dtype=np.complex128)
    nodes = [Node(0, "hv", "a", "hv.1", 0.23, is_source=True), Node(1, "lv", "a", "lv.1", 0.23)]
    element = Element(
        0, "Transformer.t", "transformer", True, [[0], [1]], yprim, is_tap_dependent=True
    )
    return ElectricalModel("tr", "tr/base", nodes, [element])


TRANSFORMER_Z = 0.02 + 0.08j


@pytest.mark.parametrize("tap", [1.0, 1.05])
def test_transformer_terminal_readings_follow_the_tap(tap: float) -> None:
    v = np.array([230.0, 228.0 * np.exp(-0.02j)])
    channels = [
        channel(f"t{t}/{kind}", kind, element_idx=0, terminal=t)
        for t in range(2)
        for kind in ("p_terminal", "q_terminal")
    ] + [
        channel("t0/i_re", "i_re", element_idx=0, terminal=0, conductor_pos=0),
        channel("t0/i_im", "i_im", element_idx=0, terminal=0, conductor_pos=0),
    ]
    h = read(transformer(tap), channels, v)
    i_series = (v[0] / tap - v[1]) / TRANSFORMER_Z  # through the series impedance
    i_primary = i_series / tap
    assert h["t0/i_re"] == pytest.approx(i_primary.real, rel=1e-12)
    assert h["t0/i_im"] == pytest.approx(i_primary.imag, rel=1e-12)
    s0 = v[0] * np.conj(i_primary)
    assert h["t0/p_terminal"] == pytest.approx(s0.real, rel=1e-12)
    assert h["t0/q_terminal"] == pytest.approx(s0.imag, rel=1e-12)
    loss = abs(i_series) ** 2 * TRANSFORMER_Z
    assert h["t0/p_terminal"] + h["t1/p_terminal"] == pytest.approx(loss.real, rel=1e-12)
    assert h["t0/q_terminal"] + h["t1/q_terminal"] == pytest.approx(loss.imag, rel=1e-12)


def test_a_tap_change_changes_the_compiled_operator() -> None:
    v = np.array([230.0, 228.0 * np.exp(-0.02j)])
    channels = [
        channel("t0/p", "p_terminal", element_idx=0, terminal=0),
        channel("t0/i", "i_mag", element_idx=0, terminal=0, conductor_pos=0),
    ]
    nominal, tapped = (read(transformer(tap), channels, v) for tap in (1.0, 1.05))
    assert abs(nominal["t0/p"] - tapped["t0/p"]) > 100.0
    assert abs(nominal["t0/i"] - tapped["t0/i"]) > 1.0


# ---------------------------------------------------------------- evaluation guards


def test_evaluate_rejects_bad_voltages() -> None:
    model = two_wire()
    ops = compile_operators(model, layout_of(model, TWO_WIRE_CHANNELS))
    with pytest.raises(ValueError, match="shape"):
        ops.evaluate(V_IMPORT[:2])
    with pytest.raises(ValueError, match="finite"):
        ops.evaluate(np.array([230.0, np.nan, 5.0], dtype=np.complex128))


def test_y_state_is_checked_and_used() -> None:
    model = two_wire()
    layout = layout_of(model, [channel("m/p", "p_service", node_p=1, node_q=2)])
    doubled = model.ybus() * 2.0
    assert evaluate_channels(model, layout, V_IMPORT, y_state=doubled)[0] == pytest.approx(2200)
    with pytest.raises(ValueError, match="y_state"):
        compile_operators(model, layout, y_state=doubled[:2, :2])


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (channel("m/i", "i_mag", element_idx=0, terminal=2, conductor_pos=0), "no terminal 2"),
        (channel("m/i", "i_mag", element_idx=0, terminal=0, conductor_pos=2), "conductor position"),
        (channel("m/p", "p_terminal", element_idx=1, terminal=0), "not an enabled PD element"),
        (channel("m/p", "p_terminal", element_idx=7, terminal=0), "out of range"),
        (channel("m/v", "v_mag", node_p=3, node_q=GROUND), "out of range"),
        (channel("m/v", "v_mag", node_p=0, node_q=3), "out of range"),
    ],
)
def test_a_layout_must_fit_the_model(bad: ChannelSpec, match: str) -> None:
    model = two_wire()
    with pytest.raises(ValueError, match=match):
        compile_operators(model, layout_of(model, [bad]))


def test_a_layout_of_another_variant_is_refused() -> None:
    model = two_wire()
    layout = layout_of(model, TWO_WIRE_CHANNELS)
    other = ElectricalModel("two_wire", "two_wire/v0001", model.nodes, model.elements)
    with pytest.raises(ValueError, match="applied to"):
        compile_operators(other, layout)


# ---------------------------------------------------------------- record validation


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"kind": "v_mag", "unit": "V", "node_p": GROUND, "node_q": 0}, "ground only as node_q"),
        ({"kind": "v_mag", "unit": "V", "node_p": -2, "node_q": 0}, "ground only as node_q"),
        ({"kind": "v_mag", "unit": "V", "node_p": 1, "node_q": 1}, "node other than node_p"),
        ({"kind": "v_mag", "unit": "V", "node_p": 1, "node_q": -2}, "node other than node_p"),
        ({"kind": "v_mag", "unit": "A", "node_p": 1, "node_q": 0}, "reads V"),
        ({"kind": "p_service", "unit": "W", "node_p": 1}, "needs node_q"),
        ({"kind": "v_re", "unit": "V", "node_p": 1, "node_q": 0, "element_idx": 0}, "takes no"),
        ({"kind": "i_mag", "unit": "A", "element_idx": 0, "terminal": 0}, "needs conductor_pos"),
        (
            {"kind": "i_re", "unit": "A", "element_idx": 0, "terminal": -1, "conductor_pos": 0},
            "terminal must be >= 0",
        ),
        (
            {
                "kind": "p_terminal",
                "unit": "W",
                "element_idx": 0,
                "terminal": 0,
                "conductor_pos": 0,
            },
            "takes no conductor_pos",
        ),
        ({"kind": "q_terminal", "unit": "var", "element_idx": 0}, "needs terminal"),
        ({"kind": "v_mag", "unit": "V", "node_p": 1, "node_q": 0, "sign": 0.5}, "sign"),
        ({"kind": "x_mag", "unit": "V", "node_p": 1, "node_q": 0}, "unknown kind"),
    ],
)
def test_channel_validation(fields: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ChannelSpec("c", "s", **fields)  # type: ignore[arg-type]


def test_channel_units_cover_every_kind() -> None:
    from typing import get_args

    assert set(CHANNEL_UNITS) == set(get_args(ChannelKind))


def test_sensor_and_layout_validation() -> None:
    model = two_wire()
    a = channel("s1/v", "v_mag", node_p=1, node_q=2)
    b = channel("s1/p", "p_service", node_p=1, node_q=2)
    s1 = SensorSpec("s1", "service_meter", "loc", ("s1/v", "s1/p"))
    make = MeasurementLayout
    with pytest.raises(ValueError, match="repeated sensor id"):
        make("n", "n/base", None, "ref", (s1, s1), (a, b))
    with pytest.raises(ValueError, match="repeated channel id"):
        make("n", "n/base", None, "ref", (s1,), (a, a, b))
    with pytest.raises(ValueError, match="unknown channel"):
        make("n", "n/base", None, "ref", (s1,), (a,))
    with pytest.raises(ValueError, match="no sensor lists"):
        make("n", "n/base", None, "ref", (replace(s1, channel_ids=("s1/v",)),), (a, b))
    with pytest.raises(ValueError, match="belongs to sensor"):
        make("n", "n/base", None, "ref", (s1,), (a, replace(b, sensor_id="s2")))
    with pytest.raises(ValueError, match="repeated channel id"):
        SensorSpec("s", "pmu", "loc", ("x", "x"))
    with pytest.raises(ValueError, match="no channels"):
        SensorSpec("s", "pmu", "loc", ())
    with pytest.raises(ValueError, match="ground only as node_q"):
        SensorSpec("s", "pmu", "loc", ("x",), node_p=GROUND)
    with pytest.raises(ValueError, match="multiplicity"):
        SensorSpec("s", "pmu", "loc", ("x",), multiplicity=0)
    with pytest.raises(ValueError, match="unknown kind"):
        SensorSpec("s", "smart_plug", "loc", ("x",))  # type: ignore[arg-type]
    layout = make(model.network_id, model.variant_id, None, "ref", (s1,), (a, b))
    assert (
        layout.digest()
        == make(model.network_id, model.variant_id, None, "ref", (s1,), (a, b)).digest()
    )
    assert layout.digest() != replace(layout, channels=(a, replace(b, sign=-1.0))).digest()
    assert len(layout.digest()) == 64


def test_sample_key_validation() -> None:
    SampleKey("n", 0, 0, "study", 0, 0)
    with pytest.raises(ValueError, match="replicate"):
        SampleKey("n", 0, 0, "study", 0, -1)
    with pytest.raises(ValueError, match="network_id"):
        SampleKey("", 0, 0, "study", 0, 0)


def observations(**changes: object) -> ObservationSet:
    fields: dict[str, object] = {
        "layout_digest": "d" * 64,
        "channel_ids": ("a", "b", "c"),
        "z": np.array([230.0, 0.0, -5.0]),
        "sigma": np.array([0.5, 0.0, 1.0]),
        "present": np.array([True, False, True]),
        "sensor_online": np.array([True, False, True]),
    }
    return ObservationSet(**{**fields, **changes})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"z": np.array([np.nan, 0.0, 1.0])}, "finite"),
        ({"z": np.array([np.inf, 0.0, 1.0])}, "finite"),
        ({"sigma": np.array([np.nan, 0.0, 1.0])}, "finite"),
        ({"sigma": np.array([0.0, 0.0, 1.0])}, "> 0 on present"),
        ({"sigma": np.array([-0.1, 0.0, 1.0])}, ">= 0"),
        ({"sigma": np.array([0.5, -1.0, 1.0])}, ">= 0"),
        ({"z": np.array([230.0, 1.0, -5.0])}, "absent channel"),
        ({"z": np.array([230.0, -5.0])}, "shape"),
        ({"present": np.array([1, 0, 1])}, "boolean"),
        ({"sensor_online": np.array([True, False, False])}, "online"),
        ({"channel_ids": ("a", "a", "c")}, "repeated channel id"),
        ({"layout_digest": ""}, "layout_digest"),
    ],
)
def test_observation_validation(changes: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        observations(**changes)


def test_observations_are_read_only_copies() -> None:
    z = np.array([230.0, 0.0, -5.0])
    obs = observations(z=z)
    z[0] = 1.0
    assert obs.z[0] == 230.0
    for name in ("z", "sigma", "present", "sensor_online"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(obs, name)[0] = 0


def test_network_measurement_data_holds_topology_and_admittances_only() -> None:
    model = two_wire()
    data = NetworkMeasurementData.from_model(model)
    assert (data.n_nodes, data.node_buses, data.node_conductors) == (
        3,
        ("src", "cust", "cust"),
        ("a", "a", "n"),
    )
    np.testing.assert_array_equal(data.source_nodes, [0])
    np.testing.assert_array_equal(data.y_state.toarray(), model.ybus().toarray())
    assert data.pd_element_names == ("Line.service",)
    assert data.pd_terminals == (((0, GROUND), (1, 2)),)
    assert data.allowed_device_branches == ((1, 2),)
    assert data.unit_connections == (UnitConnection(1, "load", ((1, 2),), 1, False),)
    with pytest.raises(ValueError, match="read-only"):
        data.pd_yprims[0][0, 0] = 0
    with pytest.raises(ValueError, match="read-only"):
        data.base_v[0] = 0


def test_the_reference_frame_turns_the_reference_phase_real_and_positive() -> None:
    model = two_wire()  # one source node, phase a
    v = np.array([230.0 * np.exp(0.3j), 220.0 * np.exp(0.25j), 3.0 + 1.0j])
    turned = align_reference_frame(model, v, "source_phase_a")
    assert turned[0].imag == 0.0  # exactly real
    assert turned[0].real == pytest.approx(230.0, rel=1e-15, abs=0.0)
    np.testing.assert_allclose(turned, v * np.exp(-0.3j), rtol=1e-15)
    np.testing.assert_array_equal(align_reference_frame(model, v, "synchronized"), v)
    assert reference_source_node(model, "source_phase_a") == 0
    assert reference_source_node(model, "synchronized") is None
    for reference, match in (("source_phase_b", "0 source nodes"), ("phase_a", "unknown")):
        with pytest.raises(ValueError, match=match):
            align_reference_frame(model, v, reference)
    for bad in (0.0, 1e-3, np.nan):  # 1 mV of 230 V: below the 1e-4 pu floor
        with pytest.raises(ValueError, match="angle is undefined"):
            align_reference_frame(model, np.array([bad, 220.0, 0.0]), "source_phase_a")


def test_unit_connections_round_trip_through_json() -> None:
    connections = (
        UnitConnection(4, "load", ((4, 5, 6, 7),), 3, False),
        UnitConnection(8, "pvsystem", ((9, 11),), 1, False),
        UnitConnection(11, "load", ((14,),), None, None),
        UnitConnection(13, "storage", ((1, GROUND),), 1, False),
    )
    raw = encode_unit_connections(connections)
    assert json.loads(json.dumps(raw)) == raw  # plain lists, dicts, ints, strings, bools, None
    assert decode_unit_connections(json.loads(json.dumps(raw))) == connections
    assert decode_unit_connections([]) == ()


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"element_idx": True}, "wrong type"),
        ({"element_idx": 1.0}, "wrong type"),
        ({"terminals": [[1, "2"]]}, "wrong type"),
        ({"terminals": [(1, 2)]}, "wrong type"),
        ({"n_phases": "1"}, "wrong type"),
        ({"is_delta": 0}, "wrong type"),
        ({"element_class": "line"}, "not one of"),
        ({"element_idx": -1}, ">= 0"),
        ({"terminals": [[]]}, "terminal and conductor"),
        ({"terminals": [[1, -2]]}, "node indices"),
        ({"name": "Load.house"}, "exactly"),
    ],
)
def test_malformed_unit_connections_are_refused(change: dict[str, object], match: str) -> None:
    (item,) = encode_unit_connections([UnitConnection(1, "load", ((1, 2),), 1, False)])
    with pytest.raises(ValueError, match=match):
        decode_unit_connections([{**item, **change}])
    with pytest.raises(ValueError, match="must be a list"):
        decode_unit_connections((item,))
