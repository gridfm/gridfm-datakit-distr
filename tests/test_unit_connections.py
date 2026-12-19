"""The branches of loads, generators, PV systems and storage units against OpenDSS: each
connection, phase count and node order of a compiled circuit gives the engine's branches, so that
the currents they draw at the solved voltages, an equal share of the unit's power each, are the
engine's terminal currents."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gridfm_datakit_distr.engine.context import complex_from_interleaved
from gridfm_datakit_distr.model.classes import UNIT_CLASSES
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.pairs import unit_branches
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, PrepareOptions, prepare_network
from tests.circuits import write_circuit

# 0.4 kV four-wire bus b1 (conductors a, b, c and an ungrounded neutral n) with loads and
# generators of every connection. vminpu 0.5: a delta branch to the neutral or to ground has 0.58
# of the delta's rated voltage. kV 0.69282 for the wye whose star is phase c: its branches have
# the line-to-line voltage, its rated voltage is kV / sqrt(3).
UNITS = """\
New Load.d2_abc bus1=b1.1.2.3 phases=2 conn=delta kV=0.4 kW=8 kvar=3 model=1
New Load.d2_cab bus1=b1.3.1.2 phases=2 conn=delta kV=0.4 kW=7 kvar=2 model=1
New Load.d2_acb bus1=b1.1.3.2 phases=2 conn=delta kV=0.4 kW=6 kvar=1 model=1
New Load.d2_abn bus1=b1.1.2.4 phases=2 conn=delta kV=0.4 kW=5 kvar=2 model=1
New Load.d2_ab0 bus1=b1.2.1 phases=2 conn=delta kV=0.4 kW=4 kvar=1 model=1
New Load.w2_abn bus1=b1.1.2.4 phases=2 conn=wye kV=0.4 kW=6 kvar=2 model=1
New Load.w2_ba0 bus1=b1.2.1 phases=2 conn=wye kV=0.4 kW=5 kvar=1 model=1
New Load.w2_abc bus1=b1.1.2.3 phases=2 conn=wye kV=0.69282 kW=3 kvar=1 model=1
New Load.d1_ca bus1=b1.3.1 phases=1 conn=delta kV=0.4 kW=4 kvar=1 model=1
New Load.d1_bn bus1=b1.2.4 phases=1 conn=delta kV=0.23094 kW=3 kvar=1 model=1
New Load.w1_cn bus1=b1.3.4 phases=1 conn=wye kV=0.23094 kW=2 kvar=1 model=1
New Load.d3 bus1=b1.2.3.1 phases=3 conn=delta kV=0.4 kW=9 kvar=3 model=1
New Load.w3 bus1=b1.1.2.3.4 phases=3 conn=wye kV=0.4 kW=9 kvar=3 model=1
New Generator.g_d2 bus1=b1.2.3.1 phases=2 conn=delta kV=0.4 kW=4 kvar=1 model=1
New Generator.g_w2 bus1=b1.1.3.4 phases=2 conn=wye kV=0.4 kW=3 kvar=1 model=1
New Generator.g_d3 bus1=b1.1.2.3 phases=3 conn=delta kV=0.4 kW=5 kvar=2 model=1
New Load.d3_abn bus1=b1.1.2.4 phases=3 conn=delta kV=0.4 kW=5 kvar=2 model=1
New Load.d3_ca0 bus1=b1.3.1.0 phases=3 conn=delta kV=0.4 kW=4 kvar=1 model=1
New Load.d2_anb bus1=b1.1.4.2 phases=2 conn=delta kV=0.4 kW=3 kvar=1 model=1
New Load.d2_nab bus1=b1.4.1.2 phases=2 conn=delta kV=0.4 kW=3 kvar=1 model=1
New Load.d1_na bus1=b1.4.1 phases=1 conn=delta kV=0.23094 kW=2 kvar=1 model=1
New Generator.g_d3_nbc bus1=b1.4.2.3 phases=3 conn=delta kV=0.4 kW=3 kvar=1 model=1 vminpu=0.5
New Load.off bus1=b1.1.2.3 phases=2 conn=delta kV=0.4 kW=5 kvar=2 model=1 enabled=no
New PVSystem.pv_w1_an bus1=b1.1.4 phases=1 kV=0.23094 kVA=5 Pmpp=4 irradiance=1
New PVSystem.pv_w1_b0 bus1=b1.2 phases=1 kV=0.23094 kVA=5 Pmpp=4 irradiance=0.7 pf=0.9
New PVSystem.pv_w3 bus1=b1.1.2.3.4 phases=3 kV=0.4 kVA=12 Pmpp=10 irradiance=0.9 EffCurve=eff
New PVSystem.pv_w3_0 bus1=b1.1.2.3 phases=3 kV=0.4 kVA=9 Pmpp=10 irradiance=1 kvar=4
New PVSystem.pv_d3 bus1=b1.1.2.3 phases=3 conn=delta kV=0.4 kVA=12 Pmpp=10 irradiance=0.8 pf=-0.95
New PVSystem.pv_d2 bus1=b1.1.2.3 phases=2 conn=delta kV=0.4 kVA=8 Pmpp=6 irradiance=0.9
New PVSystem.pv_d1_ca bus1=b1.3.1 phases=1 conn=delta kV=0.4 kVA=4 Pmpp=3 irradiance=1
New PVSystem.pv_d2_anb bus1=b1.1.4.2 phases=2 conn=delta kV=0.4 kVA=6 Pmpp=5 irradiance=1
~ vminpu=0.5
New PVSystem.pv_cut bus1=b1.1.2.3 phases=3 kV=0.4 kVA=6 Pmpp=5 irradiance=0.05 %cutin=10
~ %cutout=10
New PVSystem.pv_off bus1=b1.1.2.3 phases=3 kV=0.4 kVA=6 Pmpp=5 irradiance=1 enabled=no
New Storage.st_w3_dis bus1=b1.1.2.3.4 phases=3 kV=0.4 kWrated=10 kWhrated=40 %stored=50
~ State=DISCHARGING %Discharge=60 kvar=2
New Storage.st_d3_chg bus1=b1.1.2.3 phases=3 conn=delta kV=0.4 kWrated=10 kWhrated=40
~ %stored=50 State=CHARGING %Charge=50
New Storage.st_d2_idl bus1=b1.3.1.2 phases=2 conn=delta kV=0.4 kWrated=10 kWhrated=40
~ %stored=50 State=IDLING
New Storage.st_w1_bn bus1=b1.2.4 phases=1 kV=0.23094 kWrated=4 kWhrated=8 %stored=50
~ State=DISCHARGING
New Storage.st_d3_abn bus1=b1.1.2.4 phases=3 conn=delta kV=0.4 kWrated=6 kWhrated=20 %stored=50
~ State=CHARGING vminpu=0.5
"""
CIRCUIT = {
    "master.dss": """\
Clear
New Circuit.units basekv=0.4 pu=1.0 phases=3 bus1=src.1.2.3 angle=0 MVAsc3=200 MVAsc1=200
New Reactor.ground phases=1 bus1=src.4 bus2=src.0 R=0.5 X=0.2
New Linecode.lc4 nphases=4 units=km
~ rmatrix=(0.2 | 0.05 0.2 | 0.05 0.05 0.2 | 0.05 0.05 0.05 0.3)
~ xmatrix=(0.1 | 0.03 0.1 | 0.03 0.03 0.1 | 0.03 0.03 0.03 0.15)
~ cmatrix=(0 | 0 0 | 0 0 0 | 0 0 0 0)
New Line.l1 bus1=src.1.2.3.4 bus2=b1.1.2.3.4 phases=4 linecode=lc4 length=0.05 units=km
New XYCurve.eff npts=4 xarray=[0.1 0.2 0.4 1.0] yarray=[0.86 0.9 0.93 0.97]
"""
    + UNITS
    + "Set VoltageBases=[0.4]\nCalcVoltageBases\n"
}

EXPECTED = {
    # element: (OpenDSS Phases, delta, branches as bus.conductor pairs, "0" for ground)
    "load.d2_abc": (2, True, [("a", "b"), ("b", "c")]),
    "load.d2_cab": (2, True, [("c", "a"), ("a", "b")]),
    "load.d2_acb": (2, True, [("a", "c"), ("c", "b")]),
    "load.d2_abn": (2, True, [("a", "b"), ("b", "n")]),
    "load.d2_ab0": (2, True, [("b", "a"), ("a", "0")]),
    "load.w2_abn": (2, False, [("a", "n"), ("b", "n")]),
    "load.w2_ba0": (2, False, [("b", "0"), ("a", "0")]),
    "load.w2_abc": (2, False, [("a", "c"), ("b", "c")]),
    "load.d1_ca": (1, True, [("c", "a")]),
    "load.d1_bn": (1, True, [("b", "n")]),
    "load.w1_cn": (1, False, [("c", "n")]),
    "load.d3": (3, True, [("b", "c"), ("c", "a"), ("a", "b")]),
    "load.w3": (3, False, [("a", "n"), ("b", "n"), ("c", "n")]),
    "generator.g_d2": (2, True, [("b", "c"), ("c", "a")]),
    "generator.g_w2": (2, False, [("a", "n"), ("c", "n")]),
    "generator.g_d3": (3, True, [("a", "b"), ("b", "c"), ("c", "a")]),
    # a delta through the neutral or ground: its branch from it turned round, in its place
    "load.d3_abn": (3, True, [("a", "b"), ("b", "n"), ("a", "n")]),
    "load.d3_ca0": (3, True, [("c", "a"), ("a", "0"), ("c", "0")]),
    "load.d2_anb": (2, True, [("a", "n"), ("b", "n")]),
    "load.d2_nab": (2, True, [("a", "n"), ("a", "b")]),
    "load.d1_na": (1, True, [("a", "n")]),
    "generator.g_d3_nbc": (3, True, [("b", "n"), ("b", "c"), ("c", "n")]),
    # PV systems and storage units (model=1, balanced=no) connect as loads do
    "pvsystem.pv_w1_an": (1, False, [("a", "n")]),
    "pvsystem.pv_w1_b0": (1, False, [("b", "0")]),
    "pvsystem.pv_w3": (3, False, [("a", "n"), ("b", "n"), ("c", "n")]),
    "pvsystem.pv_w3_0": (3, False, [("a", "0"), ("b", "0"), ("c", "0")]),
    "pvsystem.pv_d3": (3, True, [("a", "b"), ("b", "c"), ("c", "a")]),
    "pvsystem.pv_d2": (2, True, [("a", "b"), ("b", "c")]),
    "pvsystem.pv_d1_ca": (1, True, [("c", "a")]),
    "pvsystem.pv_d2_anb": (2, True, [("a", "n"), ("b", "n")]),
    "pvsystem.pv_cut": (3, False, [("a", "0"), ("b", "0"), ("c", "0")]),
    "storage.st_w3_dis": (3, False, [("a", "n"), ("b", "n"), ("c", "n")]),
    "storage.st_d3_chg": (3, True, [("a", "b"), ("b", "c"), ("c", "a")]),
    "storage.st_d2_idl": (2, True, [("c", "a"), ("a", "b")]),
    "storage.st_w1_bn": (1, False, [("b", "n")]),
    "storage.st_d3_abn": (3, True, [("a", "b"), ("b", "n"), ("a", "n")]),
}
MISREAD = {d for d in EXPECTED if d.split(".")[1].startswith(("d2_", "g_d2", "d3_a", "d3_c"))} | {
    "load.w2_abc",
    "load.d1_na",
    "generator.g_d3_nbc",
}
"""Read from their nodes alone (files before schema 2.2.0), these get other branches or none: a
two-phase delta becomes a closed delta or a wye, a two-phase wye with its star point on a phase a
closed delta, a three-phase delta closed through a neutral or ground a wye of two branches, and a
delta with the neutral first has no reading."""


@pytest.fixture(scope="module")
def solved(tmp_path_factory: pytest.TempPathFactory) -> PreparedNetwork:
    root = tmp_path_factory.mktemp("units")
    write_circuit(root / "src", CIRCUIT)
    network = Network(id="t/units", source="src", master="master.dss")
    return prepare_network(network, PrepareOptions(vminpu=0.5), root)


def label(model: ElectricalModel, node: int) -> str:
    return "0" if node == GROUND else model.nodes[node].conductor


def units(model: ElectricalModel) -> dict[str, Element]:
    return {e.name.lower(): e for e in model.elements if e.element_class in UNIT_CLASSES}


def test_the_engine_holds_every_unit_at_its_setpoint(solved: PreparedNetwork) -> None:
    assert solved.setpoints.off == ()
    assert set(units(solved.model)) == set(EXPECTED)  # the disabled load is left out


def test_each_unit_keeps_its_phases_and_connection(solved: PreparedNetwork) -> None:
    model = solved.model
    for name, e in units(model).items():
        phases, delta, pairs = EXPECTED[name]
        assert (e.n_phases, e.is_delta) == (phases, delta), name
        found = unit_branches(model, e)
        assert found is not None, name
        assert [(label(model, p), label(model, q)) for p, q in found] == pairs, name
    others = [e for e in model.elements if e.element_class not in UNIT_CLASSES]
    assert others
    assert all(e.n_phases is None and e.is_delta is None for e in others)


def test_equal_shares_of_the_branches_draw_the_engine_currents(solved: PreparedNetwork) -> None:
    """Per unit: the branch currents ``conj(S / n / (V_p - V_q))`` at the solved voltages, S the
    power the engine reports, summed into the unit's conductors, are its terminal currents."""
    model, ctx = solved.model, solved.ctx
    by_name = dict(zip(ctx.ynode_order(), ctx.ynode_voltages(), strict=True))
    v = np.array([by_name[n.opendss_node] for n in model.nodes])
    for name, e in units(model).items():
        ctx.activate_element(e.name)
        engine = complex_from_interleaved(ctx.api.CktElement.Currents())
        s = complex_from_interleaved(ctx.api.CktElement.Powers()).sum() * 1e3  # VA consumed
        branches = unit_branches(model, e)
        assert branches is not None
        terminal = e.terminals[0]
        mine = np.zeros(len(terminal), dtype=np.complex128)
        for p, q in branches:
            dv = v[p] - (0.0 if q == GROUND else v[q])
            i = np.conj(s / len(branches) / dv)
            mine[terminal.index(p)] += i
            mine[terminal.index(q)] -= i
        assert np.abs(mine - engine).max() <= 1e-9 * np.abs(engine).max(), name


def test_the_connection_only_changes_misread_units(solved: PreparedNetwork) -> None:
    """Without the connection (files before schema 2.2.0) the nodes decide: the same branches,
    in the same order, for every load and generator but those :data:`MISREAD` (no PV system or
    storage unit was a unit then)."""
    model = solved.model
    for name, e in units(model).items():
        if e.element_class not in ("load", "generator"):
            continue
        legacy = unit_branches(model, replace(e, n_phases=None, is_delta=None))
        if name in MISREAD:
            assert legacy != unit_branches(model, e), name
        else:
            assert legacy == unit_branches(model, e), name


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"n_phases": 2}, "together"),
        ({"is_delta": True}, "together"),
        ({"n_phases": 1, "is_delta": True}, "conductors"),
        ({"n_phases": 3, "is_delta": False}, "conductors"),
        ({"n_phases": 0, "is_delta": False}, "conductors"),
    ],
)
def test_an_inconsistent_connection_is_refused(fields: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Element(0, "Load.x", "load", False, [[0, 1, 2]], **fields)  # type: ignore[arg-type]


def test_only_loads_and_generators_have_a_connection() -> None:
    with pytest.raises(ValueError, match="load, generator, PV system or storage unit"):
        Element(0, "Line.x", "line", True, [[0], [1]], n_phases=1, is_delta=True)
    for cls in ("pvsystem", "storage"):
        unit = Element(0, f"{cls}.x", cls, False, [[0, 1, 2]], n_phases=2, is_delta=True)
        assert (unit.n_phases, unit.is_delta) == (2, True)
    with pytest.raises(ValueError, match="one terminal"):
        Element(0, "Generator.x", "generator", False, [[0], [1]], n_phases=1, is_delta=True)
    unit = Element(0, "Load.x", "load", False, [[0, 1, 2]], n_phases=2, is_delta=True)
    assert (unit.n_phases, unit.is_delta) == (2, True)
    assert Element(0, "Load.x", "load", False, [[0, 1, 2]]).n_phases is None  # as before


def test_a_degenerate_branch_is_not_covered() -> None:
    nodes = [Node(i, "b", c, f"b.{i + 1}", 0.23) for i, c in enumerate("abc")]
    model = ElectricalModel("t", "t/v0000", nodes, [])
    twice = Element(0, "Load.x", "load", False, [[0, 0, 1]], n_phases=2, is_delta=True)
    grounded_first = Element(1, "Load.y", "load", False, [[GROUND, 1]], n_phases=1, is_delta=False)
    assert unit_branches(model, twice) is None
    assert unit_branches(model, grounded_first) is None


def test_a_delta_ends_its_branch_from_a_reference_on_it() -> None:
    """A delta's branch from a neutral or ground (OpenDSS's ``(x_k, x_k+1)``) draws the same
    current turned round: kept in its place with the reference second, the order of the branches
    unchanged. A wye from its reference, or a branch between two references, has no reading."""
    nodes = [Node(i, "b", c, f"b.{i + 1}", 0.23) for i, c in enumerate("abcn")]
    model = ElectricalModel("t", "t/v0000", nodes, [])

    def branches(terminal: list[int], n: int, delta: bool) -> list[tuple[int, int]] | None:
        unit = Element(0, "Load.x", "load", False, [terminal], n_phases=n, is_delta=delta)
        return unit_branches(model, unit)

    assert branches([0, 1, 3], 3, True) == [(0, 1), (1, 3), (0, 3)]
    assert branches([3, 0, 1], 2, True) == [(0, 3), (0, 1)]
    assert branches([0, GROUND, 1], 2, True) == [(0, GROUND), (1, GROUND)]
    assert branches([3, 0], 1, True) == [(0, 3)]
    assert branches([3, 0], 1, False) is None  # a wye from its neutral
    assert branches([3, GROUND], 1, True) is None  # between two references
    assert branches([3, 0, GROUND], 3, True) is None


def test_protection_reads_a_delta_on_its_branches_alone() -> None:
    """Phase to phase is added for a wye on several phases (EN 50549-1 4.9.3), not for a delta
    whose branches end on its reference after turning round."""
    from gridfm_datakit_distr.scenarios.der import protection_pairs

    nodes = [Node(i, "b", c, f"b.{i + 1}", 0.23) for i, c in enumerate("abcn")]
    model = ElectricalModel("t", "t/v0000", nodes, [])
    delta = Element(0, "Generator.x", "generator", False, [[0, 3, 1]], n_phases=2, is_delta=True)
    wye = Element(0, "Generator.x", "generator", False, [[0, 1, 3]], n_phases=2, is_delta=False)
    assert unit_branches(model, delta) == unit_branches(model, wye) == [(0, 3), (1, 3)]
    assert protection_pairs(model, delta) == [(0, 3), (1, 3)]
    assert protection_pairs(model, wye) == [(0, 3), (1, 3), (0, 1)]


def test_generate_refuses_the_units_the_dataset_cannot_store() -> None:
    """The reader's criterion, before a dataset is written: an enabled unit with a wye's phase on a
    neutral or ground, a branch between two of them or from a node to itself is refused with its
    connection; a delta closed or joined by them, a wye whose star is a phase and a disabled unit
    pass."""
    from gridfm_datakit_distr.solve.executor import GenerationError, check_units

    nodes = [Node(i, "b", c, f"b.{i + 1}", 0.23) for i, c in enumerate("abcn")]

    def model(terminal: list[int], n: int, delta: bool, enabled: bool = True) -> ElectricalModel:
        unit = Element(0, "Load.x", "load", False, [terminal], enabled=enabled, n_phases=n,
                       is_delta=delta)  # fmt: skip
        return ElectricalModel("t", "t/v0000", nodes, [unit])

    refused = [
        ([GROUND, 0, 1], 2, False, "phases=2 conn=wye bus1=b.0.1.2"),
        ([3, GROUND], 1, True, "phases=1 conn=delta bus1=b.4.0"),
        ([0, 0, 1], 2, True, "phases=2 conn=delta bus1=b.1.1.2"),
    ]
    for terminal, n, delta, facts in refused:
        with pytest.raises(GenerationError, match=rf"^t/x: Load\.x \({facts}\) has a branch"):
            check_units("t/x", model(terminal, n, delta), None)
        check_units("t/x", model(terminal, n, delta, enabled=False), None)
    for terminal, n, delta in (
        ([0, GROUND, 1], 2, True),
        ([3, 0, 1], 3, True),
        ([0, 1, 2], 2, False),
    ):
        check_units("t/x", model(terminal, n, delta), None)


@pytest.mark.parametrize(
    ("unit", "found"),
    [
        ("PVSystem.p bus1=b1.1.2.3 phases=3 kV=0.4 kVA=5 Pmpp=4 model=2", (2, False)),
        ("PVSystem.p bus1=b1.1.2.3.4 phases=3 kV=0.4 kVA=5 Pmpp=4 balanced=yes", (1, True)),
        ("Storage.s bus1=b1.1.2 phases=1 conn=delta kV=0.4 kWrated=5 model=2", (2, False)),
        ("Storage.s bus1=b1.1.2.3 phases=3 conn=delta kV=0.4 kWrated=5 balanced=yes", (1, True)),
    ],
)  # fmt: skip
def test_generate_refuses_a_pv_system_or_storage_unit_of_another_model(
    tmp_path: Path, unit: str, found: tuple[int, bool]
) -> None:
    """A PV system or storage unit whose power does not split equally over its branches
    (``model`` other than 1, ``balanced=yes``) is refused with its name, model and balance, and
    left as it is in the circuit; the connections alone pass, and so does a generator of another
    model (the setpoint check holds it)."""
    from gridfm_datakit_distr.extract.extract_electrical import unit_models
    from gridfm_datakit_distr.networks.prepare import load_network
    from gridfm_datakit_distr.solve.executor import GenerationError, check_units

    name = unit.split()[0]
    lines = [f"New {unit}", "New Generator.g bus1=b1.1.2.3 phases=3 kV=0.4 kW=1 model=3"]
    files = {"master.dss": CIRCUIT["master.dss"].replace(UNITS, "\n".join(lines) + "\n")}
    write_circuit(tmp_path / "src", files)
    loaded = load_network(Network(id="t/x", source="src", master="master.dss"), root=tmp_path)
    balanced = "yes" if found[1] else "no"
    with pytest.raises(GenerationError, match=rf"^t/x: {name} has model={found[0]} "
                                              rf"balanced={balanced}: a PV system"):  # fmt: skip
        check_units("t/x", loaded.model, loaded.ctx)
    models = unit_models(loaded.ctx)
    assert models[name.lower()] == found
    assert models["generator.g"] == (3, False)
    check_units("t/x", loaded.model, None)


BALANCES = "model=7 balanced=yes"
FOLLOWS = "model={} on {} phases: its branches' powers follow their voltages"


@pytest.mark.parametrize(
    ("unit", "refusal"),
    [
        ("bus1=b1.1.2.3.4 phases=3 model=7 balanced=yes", BALANCES),
        ("bus1=b1.1.2.3 phases=3 model=7 balanced=yes", BALANCES),
        ("bus1=b1.1.2.3 phases=3 conn=delta model=7 balanced=yes", BALANCES),
        ("bus1=b1.1.2.3.4 phases=3 model=2", FOLLOWS.format(2, 3)),
        ("bus1=b1.1.2.3 phases=3 conn=delta model=5", FOLLOWS.format(5, 3)),
        ("bus1=b1.1.2.4 phases=2 model=2", FOLLOWS.format(2, 2)),
        ("bus1=b1.1.2.3.4 phases=3 model=7", None),
        ("bus1=b1.1.2.3.4 phases=3 model=1 balanced=yes", None),
        ("bus1=b1.1.2.3.4 phases=3 model=3", None),
        ("bus1=b1.1.2.3.4 phases=3 model=4", None),
        ("bus1=b1.1.2.4 phases=2 model=7 balanced=yes", None),
        ("bus1=b1.1.4 phases=1 kV=0.23094 model=7 balanced=yes", None),
        ("bus1=b1.1.4 phases=1 kV=0.23094 model=2", None),
        ("bus1=b1.1.2 phases=1 conn=delta model=5", None),
    ],
)  # fmt: skip
def test_generate_refuses_a_generator_whose_power_does_not_split_equally(
    tmp_path: Path, unit: str, refusal: str | None
) -> None:
    """A generator of two or three phases at ``model=2`` or ``5`` draws on each branch a power
    that follows its voltage, and a three-phase one at ``model=7 balanced=yes`` balanced currents
    (OpenDSS reads ``balanced`` at that model on three phases only): their total can meet the set
    point, so the setpoint check passes while the branches' shares differ. Such a generator is
    refused with its name; another one passes, its power split equally (``model=1``, ``3``, ``4``,
    ``7`` without ``balanced``, or one branch) or its total caught by the setpoint check."""
    from gridfm_datakit_distr.networks.prepare import load_network
    from gridfm_datakit_distr.solve.executor import GenerationError, check_units

    kv = "" if "kV=" in unit else "kV=0.4 "
    files = {"master.dss": CIRCUIT["master.dss"].replace(
        UNITS, f"New Load.ld bus1=b1.1.4 phases=1 kV=0.23094 kW=9 kvar=3\n"
               f"New Generator.g {unit} {kv}kW=10 kvar=1 kVA=20\n")}  # fmt: skip
    write_circuit(tmp_path / "src", files)
    loaded = load_network(Network(id="t/x", source="src", master="master.dss"), root=tmp_path)
    if refusal is not None:
        with pytest.raises(GenerationError, match=rf"^t/x: Generator\.g has {refusal}"):
            check_units("t/x", loaded.model, loaded.ctx)
    else:
        check_units("t/x", loaded.model, loaded.ctx)
    check_units("t/x", loaded.model, None)
