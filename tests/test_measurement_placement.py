"""Tests for meter placement: feeder heads, service points, seeded nested selection, layouts."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse.linalg import splu

from gridfm_datakit_distr.measurements.operators import (
    compile_operators,
    evaluate_channels,
    reconcile_service_power,
)
from gridfm_datakit_distr.measurements.placement import (
    build_measurement_layout,
    enumerate_feeder_heads,
    enumerate_service_points,
    select_feeder_heads,
    select_services,
)
from gridfm_datakit_distr.measurements.types import ServicePoint
from gridfm_datakit_distr.model.electrical import GROUND, ZIP, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.model.powerflow import (
    BranchTable,
    branch_currents,
    node_injections,
    zbus_fixed_point,
)
from tests.test_measurement_operators import series_yprim

# 4x4 impedance (ohm) of a 0.2 km four-wire cable: phases a, b, c and neutral
Z_CABLE = 0.2 * (
    np.array(
        [[0.5, 0.1, 0.1, 0.1], [0.1, 0.5, 0.1, 0.1], [0.1, 0.1, 0.5, 0.1], [0.1, 0.1, 0.1, 0.6]]
    )
    + 1j
    * np.array(
        [[0.3, 0.1, 0.1, 0.1], [0.1, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.1], [0.1, 0.1, 0.1, 0.35]]
    )
)
Z_GROUND = 0.5 + 0.2j
ZIP_LOAD = ZIP(230.0, z_p=0.3, i_p=0.3, p_p=0.4, z_q=0.2, i_q=0.3, p_q=0.5)
E_SOURCE = 230.0 * np.exp(-2j * np.pi / 3 * np.arange(3))


def bus_nodes(start: int, bus: str, conductors: str, source: bool = False) -> list[Node]:
    labels = {"1": "a", "2": "b", "3": "c", "4": "n"}
    return [
        Node(start + k, bus, labels[c], f"{bus}.{c}", 0.23, is_source=source and c != "4")
        for k, c in enumerate(conductors)
    ]


def unit(idx: int, name: str, nodes: list[int], zip_: ZIP | None = None) -> Element:
    """A one-phase wye unit (load, PV system, storage) between ``nodes[0]`` and ``nodes[1]``."""
    cls = name.split(".")[0].lower()
    return Element(idx, name, cls, False, [nodes], zip=zip_, n_phases=1, is_delta=False)


def four_wire_feeder() -> tuple[ElectricalModel, dict[int, complex]]:
    """src (a, b, c sources; neutral grounded through ``Z_GROUND``) -> 0.2 km four-wire cable ->
    b1: phase a, a house and its PV exporting; phase b, two houses; phase c, a ZIP house and a
    charging battery. Returns the model and each unit's drawn power (VA, export negative)."""
    nodes = bus_nodes(0, "src", "1234", source=True) + bus_nodes(4, "b1", "1234")
    elements = [
        Element(0, "Reactor.gnd", "reactor", True, [[3], [GROUND]], series_yprim(Z_GROUND)),
        Element(1, "Line.l1", "line", True, [[0, 1, 2, 3], [4, 5, 6, 7]], series_yprim(Z_CABLE)),
        unit(2, "Load.h1", [4, 7]),
        unit(3, "PVSystem.pv1", [4, 7]),
        unit(4, "Load.h2a", [5, 7]),
        unit(5, "Load.h2b", [5, 7]),
        unit(6, "Load.h3", [6, 7], ZIP_LOAD),
        unit(7, "Storage.st3", [6, 7]),
    ]
    drawn = {
        2: 3000 + 1000j,
        3: -5000 + 0j,
        4: 2000 + 400j,
        5: 1500 + 300j,
        6: 2500 + 800j,
        7: 1200 + 0j,
    }
    return ElectricalModel("feeder", "feeder/v0000", nodes, elements), drawn


def solve(model: ElectricalModel, drawn: dict[int, complex]) -> NDArray[np.complex128]:
    """Z-bus power flow: the sources at ``E_SOURCE``, every unit drawing ``drawn``."""
    rows = []  # (a, b, share, zip or None)
    for idx, s in drawn.items():
        e = model.elements[idx]
        branches = unit_branches(model, e)
        assert branches is not None
        rows += [(a, b, s / len(branches), e.zip) for a, b in branches]
    zips = [k for k, row in enumerate(rows) if row[3] is not None]
    table = BranchTable(
        a=np.array([r[0] for r in rows], dtype=np.int64),
        b=np.array([r[1] for r in rows], dtype=np.int64),
        s=np.array([r[2] for r in rows], dtype=np.complex128),
        zip_idx=np.array(zips, dtype=np.int64),
        zip_v0=np.array([rows[k][3].v_rated_v for k in zips], dtype=np.float64),  # type: ignore[union-attr]
        zip_w=np.array([rows[k][3].weights for k in zips], dtype=np.float64).reshape(-1, 6),  # type: ignore[union-attr]
    )
    n, src = model.n_nodes, model.source_nodes()
    free = np.setdiff1d(np.arange(n), src)
    y = model.ybus().tocsc()
    lu = splu(y[free][:, free].tocsc())
    from_source = y[free][:, src] @ E_SOURCE

    def step(v: NDArray[np.complex128]) -> NDArray[np.complex128]:
        out = v.copy()
        out[free] = lu.solve(
            node_injections(table, branch_currents(table, v), n)[free] - from_source
        )
        return out

    v0 = np.zeros(n, dtype=np.complex128)
    v0[src] = E_SOURCE
    v0[free] = lu.solve(-from_source)
    v, _ = zbus_fixed_point(step, v0, tol_pu=1e-11, floor_pu=1e-10, max_iter=200)
    return v


Feeder = tuple[ElectricalModel, dict[int, complex], NDArray[np.complex128]]
"""The feeder model, each unit's drawn power, and its power-flow voltages."""


@pytest.fixture(scope="module")
def feeder() -> Feeder:
    model, drawn = four_wire_feeder()
    return model, drawn, solve(model, drawn)


def service_by_id(model: ElectricalModel) -> dict[str, ServicePoint]:
    services, exclusions = enumerate_service_points(model)
    assert exclusions == []
    return {s.service_id: s for s in services}


# ---------------------------------------------------------------- service points on the feeder


def test_feeder_service_points(feeder: Feeder) -> None:
    model, _, _ = feeder
    services = service_by_id(model)
    assert list(services) == ["svc:b1.1->b1.4", "svc:b1.2->b1.4", "svc:b1.3->b1.4"]
    a, b, c = services.values()
    assert (a.node_p, a.node_q, a.phase, a.bus) == (4, 7, "a", "b1")
    assert (a.load_element_indices, a.all_element_indices, a.multiplicity, a.has_der) == (
        (2,),
        (2, 3),
        1,
        True,
    )
    assert (b.load_element_indices, b.multiplicity, b.has_der) == ((4, 5), 2, False)
    assert (c.load_element_indices, c.all_element_indices, c.has_der) == ((6,), (6, 7), True)


def test_load_with_pv_exports_and_reconciles(feeder: Feeder) -> None:
    model, drawn, v = feeder
    svc = service_by_id(model)["svc:b1.1->b1.4"]
    layout = build_measurement_layout(model, services=[svc])
    h = dict(zip(layout.channel_ids, evaluate_channels(model, layout, v), strict=True))
    p = h["service_meter@svc:b1.1->b1.4/p_service"]
    q = h["service_meter@svc:b1.1->b1.4/q_service"]
    assert p == pytest.approx(-2000.0, rel=1e-9)  # 3 kW load, 5 kW PV: net export
    assert complex(p, q) == pytest.approx(reconcile_service_power(model, svc, drawn, v), rel=1e-9)
    # the meter reads phase to neutral; the neutral has risen, so phase to ground differs
    u = h["service_meter@svc:b1.1->b1.4/v_mag/b1.1-b1.4"]
    assert u == pytest.approx(abs(v[4] - v[7]), rel=1e-15)
    assert abs(v[7]) > 0.5
    assert abs(abs(v[4]) - u) > 0.1


def test_zip_load_with_charging_storage_reconciles(feeder: Feeder) -> None:
    model, drawn, v = feeder
    svc = service_by_id(model)["svc:b1.3->b1.4"]
    layout = build_measurement_layout(model, services=[svc])
    p, q = evaluate_channels(model, layout, v)[1:]
    reconciled = reconcile_service_power(model, svc, drawn, v)
    u = v[6] - v[7]
    assert complex(p, q) == pytest.approx(-u * np.conj((model.ybus() @ v)[6]), rel=1e-12)
    assert complex(p, q) == pytest.approx(reconciled, rel=1e-9)
    # the ZIP load draws off its setpoint, and the charging battery adds to the draw
    zip_draw = reconciled - drawn[7]
    assert abs(zip_draw - drawn[6]) > 10.0
    assert p == pytest.approx(zip_draw.real + 1200.0, rel=1e-9)


def test_two_customers_on_one_phase_read_as_one_aggregate(feeder: Feeder) -> None:
    model, drawn, v = feeder
    svc = service_by_id(model)["svc:b1.2->b1.4"]
    layout = build_measurement_layout(model, services=[svc])
    (sensor,) = layout.sensors
    assert (sensor.kind, sensor.multiplicity, sensor.element_indices) == (
        "service_meter",
        2,
        (4, 5),
    )
    assert [c.kind for c in layout.channels] == ["v_mag", "p_service", "q_service"]
    p, q = evaluate_channels(model, layout, v)[1:]
    assert complex(p, q) == pytest.approx(drawn[4] + drawn[5], rel=1e-9)


# ---------------------------------------------------------------- exclusions


def exclusion_model() -> ElectricalModel:
    """A source bus feeding buses x, y (four wires) and z (three, return to ground), each by
    its own line, with units placed to fail every eligibility rule."""
    nodes = (
        bus_nodes(0, "src", "1234", source=True)
        + bus_nodes(4, "x", "1234")
        + bus_nodes(8, "y", "1234")
        + bus_nodes(12, "z", "123")
    )
    line = series_yprim(np.eye(4) * (0.1 + 0.05j))
    elements = [
        Element(0, "Line.x", "line", True, [[0, 1, 2, 3], [4, 5, 6, 7]], line),
        Element(1, "Line.y", "line", True, [[0, 1, 2, 3], [8, 9, 10, 11]], line),
        Element(2, "Line.z", "line", True, [[0, 1, 2, GROUND], [12, 13, 14, GROUND]], line),
        unit(3, "Load.at_source", [0, 3]),
        # x.1: a three-phase wye load shares the phase with a single-phase house
        Element(4, "Load.three", "load", False, [[4, 5, 6, 7]], n_phases=3, is_delta=False),
        unit(5, "Load.x1", [4, 7]),
        # y.1: one load to the neutral, one to ground
        unit(6, "Load.y1n", [8, 11]),
        unit(7, "Load.y1g", [8, GROUND]),
        # y.2: a PV system alone
        unit(8, "PVSystem.y2", [9, 11]),
        # y.3: the one eligible service point
        unit(9, "Load.ok", [10, 11]),
        # z.1 - z.2: phase to phase, single phase
        Element(10, "Load.pp", "load", False, [[12, 13]], n_phases=1, is_delta=True),
        # z.3: a load whose connection unit_branches does not cover
        Element(11, "Load.odd", "load", False, [[14]]),
        Element(
            12, "Load.off", "load", False, [[10, 11]], n_phases=1, is_delta=False, enabled=False
        ),
    ]
    return ElectricalModel("excl", "excl/v0000", nodes, elements)


def test_every_ineligible_phase_node_is_recorded_with_its_reason() -> None:
    model = exclusion_model()
    services, exclusions = enumerate_service_points(model)
    assert [s.service_id for s in services] == ["svc:y.3->y.4"]
    reasons = {e.location_id: (e.reason, e.element_names) for e in exclusions}
    assert reasons == {
        "node:src.1": ("source_node", ("Load.at_source",)),
        "node:x.1": ("multiphase_device", ("Load.three", "Load.x1")),
        "node:x.2": ("multiphase_device", ("Load.three",)),
        "node:x.3": ("multiphase_device", ("Load.three",)),
        "node:y.1": ("ambiguous_return", ("Load.y1n", "Load.y1g")),
        "node:y.2": ("no_load", ("PVSystem.y2",)),
        "node:z.1": ("delta_or_phase_to_phase", ("Load.pp",)),
        "node:z.2": ("delta_or_phase_to_phase", ("Load.pp",)),
        "node:z.3": ("unsupported_connection", ("Load.odd",)),
    }
    x1 = next(e for e in exclusions if e.location_id == "node:x.1")
    assert (x1.bus, x1.phase) == ("x", "a")
    # every enabled unit is metered or named in an exclusion; the disabled one in neither
    accounted = {model.elements[i].name for s in services for i in s.all_element_indices}
    accounted |= {name for e in exclusions for name in e.element_names}
    units = {e.name for e in model.elements if not e.is_pd}
    assert accounted == units - {"Load.off"}


# ---------------------------------------------------------------- feeder heads


def test_the_unique_feeder_head(feeder: Feeder) -> None:
    model, _, _ = feeder
    heads, exclusions = select_feeder_heads(model)
    assert exclusions == []
    (head,) = heads
    assert head.head_id == "head:Line.l1:t0"
    assert (head.element_idx, head.terminal, head.source_bus) == (1, 0, "src")
    assert head.phase_nodes == (0, 1, 2)
    assert head.voltage_pairs == ((0, 3), (1, 3), (2, 3))  # against the source bus neutral
    assert select_feeder_heads(model, selector="none") == ([], [])


def test_ambiguous_feeder_heads_are_excluded_never_picked() -> None:
    model = exclusion_model()
    heads, _ = enumerate_feeder_heads(model)
    assert [h.head_id for h in heads] == ["head:Line.x:t0", "head:Line.y:t0", "head:Line.z:t0"]
    assert heads[2].voltage_pairs == ((0, 3), (1, 3), (2, 3))
    selected, exclusions = select_feeder_heads(model, selector="unique")
    assert selected == []
    (record,) = exclusions
    assert record.reason == "ambiguous_feeder_head"
    assert record.element_names == ("Line.x", "Line.y", "Line.z")


def test_no_feeder_head() -> None:
    nodes = bus_nodes(0, "src", "1", source=True) + bus_nodes(1, "b", "1")
    cap = Element(0, "Capacitor.c", "capacitor", True, [[0], [GROUND]], series_yprim(1j))
    model = ElectricalModel("n", "n/base", nodes, [cap])
    heads, exclusions = select_feeder_heads(model)
    assert heads == []
    assert [e.reason for e in exclusions] == ["no_feeder_head"]


def test_explicit_heads_are_exact_or_refused() -> None:
    model = exclusion_model()
    heads, exclusions = select_feeder_heads(model, selector="explicit", explicit=[("Line.y", 1)])
    assert exclusions == []
    assert [(h.head_id, h.source_bus, h.phase_nodes) for h in heads] == [
        ("head:Line.y:t1", "y", (8, 9, 10))
    ]
    for explicit, match in [
        ([("Line.nope", 0)], "no enabled PD element"),
        ([("line.y", 0)], "no enabled PD element"),  # names match exactly
        ([("Load.ok", 0)], "no enabled PD element"),
        ([("Line.y", 2)], "no terminal 2"),
        ([("Line.y", -1)], "no terminal -1"),
        ([("Line.y", 0), ("Line.y", 0)], "repeated"),
        ([], "at least one"),
        (None, "at least one"),
    ]:
        with pytest.raises(ValueError, match=match):
            select_feeder_heads(model, selector="explicit", explicit=explicit)
    with pytest.raises(ValueError, match="selector"):
        select_feeder_heads(model, selector="first")  # type: ignore[arg-type]


# ---------------------------------------------------------------- seeded selection


def synthetic_services(n: int, prefix: str = "b") -> list[ServicePoint]:
    return [
        ServicePoint(
            f"svc:{prefix}{k:02d}.1->{prefix}{k:02d}.4",
            f"{prefix}{k:02d}",
            "a",
            2 * k,
            2 * k + 1,
            (k,),
            (k,),
            1,
            False,
        )
        for k in range(n)
    ]


def chosen(services: list[ServicePoint], share: float, **key: int | str) -> list[str]:
    args: dict[str, int | str] = {
        "seed": 7,
        "network_id": "net_a",
        "variant_idx": 3,
        "placement_id": 0,
        **key,
    }
    selected, total = select_services(services, share=share, **args)  # type: ignore[arg-type]
    assert total == len(services)
    return [s.service_id for s in selected]


def test_shares_round_half_up_and_nest() -> None:
    services = synthetic_services(23)
    picks = {share: chosen(services, share) for share in (0.0, 0.1, 0.3, 0.6, 1.0)}
    assert {share: len(p) for share, p in picks.items()} == {
        0.0: 0,
        0.1: 2,
        0.3: 7,
        0.6: 14,
        1.0: 23,
    }
    shares = sorted(picks)
    for small, large in pairwise(shares):
        assert set(picks[small]) < set(picks[large])
    for p in picks.values():
        assert p == sorted(p)
    assert picks[1.0] == sorted(s.service_id for s in services)


def test_selection_replays_and_ignores_order_and_other_networks() -> None:
    services = synthetic_services(23)
    first = chosen(services, 0.3)
    shuffled = services.copy()
    random.Random(1).shuffle(shuffled)
    chosen(synthetic_services(40, prefix="o"), 0.3, network_id="net_other")  # another network
    assert chosen(shuffled, 0.3) == first
    assert chosen(services, 0.3) == first
    # adding services elsewhere keeps the priorities of the others: the old picks stay ranked
    more = chosen(services + synthetic_services(5, prefix="z"), 1.0)
    assert set(first) <= set(more)


def test_the_key_moves_the_selection() -> None:
    services = synthetic_services(23)
    base = chosen(services, 0.3)
    assert chosen(services, 0.3, placement_id=1) != base
    assert chosen(services, 0.3, network_id="net_b") != base
    assert chosen(services, 0.3, variant_idx=4) != base
    assert chosen(services, 0.3, seed=8) != base


@pytest.mark.parametrize(
    ("key", "match"),
    [
        ({"share": -0.1}, "share"),
        ({"share": 1.1}, "share"),
        ({"share": float("nan")}, "share"),
        ({"seed": -1}, "seed"),
        ({"variant_idx": -1}, "variant_idx"),
        ({"placement_id": -1}, "placement_id"),
    ],
)
def test_selection_validation(key: dict[str, float | int], match: str) -> None:
    args: dict[str, float | int | str] = {
        "share": 0.5,
        "seed": 7,
        "network_id": "n",
        "variant_idx": 0,
        "placement_id": 0,
        **key,
    }
    with pytest.raises(ValueError, match=match):
        select_services(synthetic_services(3), **args)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="repeated service ids"):
        select_services(
            synthetic_services(3) * 2,
            share=0.5,
            seed=7,
            network_id="n",
            variant_idx=0,
            placement_id=0,
        )


# ---------------------------------------------------------------- layout


def test_layout_ids_and_synchronized_channels(feeder: Feeder) -> None:
    model, _, v = feeder
    heads, _ = select_feeder_heads(model)
    services, _ = enumerate_service_points(model)
    plain = build_measurement_layout(model, state_id="s0", heads=heads, services=services)
    head_ids = [c for c in plain.channel_ids if c.startswith("head_scada@")]
    assert head_ids == [
        "head_scada@head:Line.l1:t0/v_mag/src.1-src.4",
        "head_scada@head:Line.l1:t0/v_mag/src.2-src.4",
        "head_scada@head:Line.l1:t0/v_mag/src.3-src.4",
        *(f"head_scada@head:Line.l1:t0/i_mag/c{k}" for k in range(4)),
        "head_scada@head:Line.l1:t0/p_terminal",
        "head_scada@head:Line.l1:t0/q_terminal",
    ]
    assert len(plain.channels) == 9 + 3 * 3
    assert {s.clock_reference for s in plain.sensors} == {"unsynchronized"}
    assert (
        plain.digest()
        == build_measurement_layout(model, state_id="s0", heads=heads, services=services).digest()
    )

    sync = build_measurement_layout(model, heads=heads, services=services, synchronized=True)
    kinds = [c.kind for c in sync.channels if c.sensor_id.startswith("pmu@")]
    assert kinds == ["v_re"] * 3 + ["v_im"] * 3 + ["i_re"] * 4 + ["i_im"] * 4 + [
        "p_terminal",
        "q_terminal",
    ]
    assert {c.reference for c in sync.channels if c.kind in ("v_re", "i_im")} == {"source_phase_a"}
    assert {c.reference for c in sync.channels if c.kind == "p_service"} == {"unsynchronized"}
    # the phasors and the magnitudes agree
    h = dict(zip(sync.channel_ids, compile_operators(model, sync).evaluate(v), strict=True))
    g = dict(zip(plain.channel_ids, compile_operators(model, plain).evaluate(v), strict=True))
    for k in range(4):
        re, im = (h[f"pmu@head:Line.l1:t0/{part}/c{k}"] for part in ("i_re", "i_im"))
        assert np.hypot(re, im) == pytest.approx(g[f"head_scada@head:Line.l1:t0/i_mag/c{k}"])


def test_layout_channel_selection() -> None:
    model, _ = four_wire_feeder()
    heads, _ = select_feeder_heads(model)
    services, _ = enumerate_service_points(model)
    only_power = build_measurement_layout(
        model,
        heads=heads,
        services=services,
        head_channels=("p_terminal",),
        service_channels=("p_service", "q_service"),
    )
    assert [c.kind for c in only_power.channels] == ["p_terminal"] + ["p_service", "q_service"] * 3
    no_heads = build_measurement_layout(model, heads=heads, services=services, head_channels=())
    assert all(s.kind == "service_meter" for s in no_heads.sensors)
    with pytest.raises(ValueError, match="not one of"):
        build_measurement_layout(model, heads=heads, head_channels=("p_service",))
    with pytest.raises(ValueError, match="repeated sensor id"):
        build_measurement_layout(model, services=services + services)


# ---------------------------------------------------------------- against OpenDSS

METERED = {
    "master.dss": """\
Clear
New Circuit.metered basekv=0.4 pu=1.0 phases=3 bus1=src.1.2.3 angle=0 MVAsc3=100 MVAsc1=100
New Reactor.ground phases=1 bus1=src.4 bus2=src.0 R=0.5 X=0.2
New Linecode.lc4 nphases=4 units=km
~ rmatrix=(0.5 | 0.1 0.5 | 0.1 0.1 0.5 | 0.1 0.1 0.1 0.6)
~ xmatrix=(0.3 | 0.1 0.3 | 0.1 0.1 0.3 | 0.1 0.1 0.1 0.35)
~ cmatrix=(0 | 0 0 | 0 0 0 | 0 0 0 0)
New Line.l1 bus1=src.1.2.3.4 bus2=b1.1.2.3.4 phases=4 linecode=lc4 length=0.2 units=km
New Load.house bus1=b1.1.4 phases=1 kV=0.23 kW=3 kvar=1 model=1
New Load.zip bus1=b1.2.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=8 ZIPV=[0.3 0.3 0.4 0.2 0.3 0.5 0]
New Load.z bus1=b1.3.4 phases=1 kV=0.23 kW=4 kvar=1 model=2
Set VoltageBases=[0.4]
CalcVoltageBases
""",
}


def test_operators_match_opendss_on_an_extracted_feeder(tmp_path: Path) -> None:
    from gridfm_datakit_distr.engine.context import DssContext, complex_from_interleaved
    from gridfm_datakit_distr.extract.extract_electrical import extract_electrical
    from tests.circuits import write_circuit

    ctx = DssContext.new()
    ctx.load(write_circuit(tmp_path, METERED))
    ctx.set_options(tolerance=1e-12)
    assert ctx.solve().converged
    model = extract_electrical(ctx, "metered", "metered/base")
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]

    def engine(name: str, what: str) -> NDArray[np.complex128]:
        ctx.activate_element(name)
        return complex_from_interleaved(getattr(ctx.api.CktElement, what)())

    heads, head_exclusions = select_feeder_heads(model)
    services, service_exclusions = enumerate_service_points(model)
    assert head_exclusions == service_exclusions == []
    assert [h.element_name.lower() for h in heads] == ["line.l1"]
    assert [s.service_id for s in services] == [
        "svc:b1.1->b1.4",
        "svc:b1.2->b1.4",
        "svc:b1.3->b1.4",
    ]
    layout = build_measurement_layout(model, heads=heads, services=services)
    h = dict(zip(layout.channel_ids, compile_operators(model, layout).evaluate(v), strict=True))

    sensor = f"head_scada@{heads[0].head_id}"
    currents = engine(heads[0].element_name, "Currents")[:4]  # terminal 1 of the engine
    s_head = engine(heads[0].element_name, "Powers")[:4].sum() * 1e3
    for k in range(4):
        assert h[f"{sensor}/i_mag/c{k}"] == pytest.approx(abs(currents[k]), rel=1e-9, abs=1e-9)
    assert h[f"{sensor}/p_terminal"] == pytest.approx(s_head.real, rel=1e-9)
    assert h[f"{sensor}/q_terminal"] == pytest.approx(s_head.imag, rel=1e-9)
    for svc, load in zip(services, ("Load.house", "Load.zip", "Load.z"), strict=True):
        s_load = engine(load, "Powers").sum() * 1e3
        meter = f"service_meter@{svc.service_id}"
        assert h[f"{meter}/p_service"] == pytest.approx(s_load.real, rel=1e-8)
        assert h[f"{meter}/q_service"] == pytest.approx(s_load.imag, rel=1e-8)
    assert h["service_meter@svc:b1.1->b1.4/p_service"] == pytest.approx(3000.0, rel=1e-8)


@pytest.mark.network_data
@pytest.mark.parametrize(
    ("network_id", "head", "n_services", "n_metered_30", "excluded"),
    [
        (
            "ieee13",
            "Transformer.sub",
            12,
            4,
            {"delta_or_phase_to_phase": 4, "multiphase_device": 3},
        ),
        ("csiro_enwl/n02_f5", "Line.line0", 23, 7, {}),
    ],
)
def test_catalog_network_placement_matches_opendss(
    network_master: Callable[[str], Path],
    network_id: str,
    head: str,
    n_services: int,
    n_metered_30: int,
    excluded: dict[str, int],
) -> None:
    from gridfm_datakit_distr.engine.context import complex_from_interleaved
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.networks.prepare import load_network

    network_master(network_id)  # skips without the cache
    loaded = load_network(load_catalog().network(network_id))
    ctx, model = loaded.ctx, loaded.model
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]

    def engine_power(name: str, positions: slice = slice(None)) -> complex:
        ctx.activate_element(name)
        return complex(complex_from_interleaved(ctx.api.CktElement.Powers())[positions].sum() * 1e3)

    heads, head_exclusions = select_feeder_heads(model)
    services, exclusions = enumerate_service_points(model)
    assert head_exclusions == []
    assert [h.element_name for h in heads] == [head]
    assert len(services) == n_services
    assert Counter(e.reason for e in exclusions) == excluded
    layout = build_measurement_layout(model, heads=heads, services=services)
    h = dict(zip(layout.channel_ids, compile_operators(model, layout).evaluate(v), strict=True))

    (meter,) = heads
    n_cond = model.elements[meter.element_idx].n_conductors
    s_head = engine_power(head, slice(meter.terminal * n_cond, (meter.terminal + 1) * n_cond))
    reading = complex(*(h[f"head_scada@{meter.head_id}/{k}_terminal"] for k in "pq"))
    assert reading == pytest.approx(s_head, rel=1e-8)
    for svc in services:
        s_units = sum(engine_power(model.elements[i].name) for i in svc.all_element_indices)
        reading = complex(*(h[f"service_meter@{svc.service_id}/{k}_service"] for k in "pq"))
        assert reading == pytest.approx(s_units, rel=1e-8), svc.service_id
    chosen_30, total = select_services(
        services, share=0.3, seed=0, network_id=network_id, variant_idx=0, placement_id=0
    )
    assert (len(chosen_30), total) == (n_metered_30, n_services)
