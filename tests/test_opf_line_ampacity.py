"""Declared line ampacities bound the OPF on every conductor, phases and neutral, at both ends
of every rated line or switch (needs the ``opf`` extra)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.engine.context import complex_from_interleaved
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND, Element
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.opf.labels import FIXED_FEASIBLE, NO_FREE_VARIABLE
from gridfm_datakit_distr.opf.problem import SOLVED, OPFProblem, OPFResult, economic, power_base
from gridfm_datakit_distr.opf.support import line_loading, rated_lines
from gridfm_datakit_distr.opf.verify import verify
from gridfm_datakit_distr.solve.executor import generate
from tests.circuits import OPF_FEEDER, closed_switch, line_catalog, rated_line, write_circuit
from tests.test_opf_devices import WIDE, Case
from tests.test_opf_labels import config, read

LIMITS = (0.94, 1.10)
AMPS = 60.0
"""Rating of ``Line.l2``: without it the PV units reach the upper voltage bound at about 113 A
per phase; with it, phases 2 and 3 carry 60 A, the neutral less, every voltage below its bound."""
FEEDER = rated_line(OPF_FEEDER, "Line.l2", AMPS)

# One PV unit exports on phase 2 while a load draws on phase 3: the neutral carries
# |I_2 + I_3| = sqrt(a^2 + b^2 + ab), more than either phase.
NEUTRAL = {
    "master.dss": "\n".join(
        line.replace("kW=1 kvar=0.2", "kW=8 kvar=2")
        for line in FEEDER["master.dss"].splitlines()
        if "pv_h3" not in line
    )
    + "\n"
}

# An 11 kV cable of 10 km (300 nF/km), about 3 A of charging current per half: exporting, the
# source end carries the charging current of both halves, the far end that of one.
CABLE = {
    "master.dss": """\
Clear
New Circuit.cable basekv=11 pu=1.0 phases=3 bus1=src angle=0 MVAsc3=200 MVAsc1=150
New Line.cable bus1=src.1.2.3 bus2=far.1.2.3 phases=3 r1=0.2 x1=0.1 r0=0.4 x0=0.3 c1=300 c0=300
~ length=10 units=km normamps=20
New Load.far bus1=far.1.2.3 phases=3 kV=11 kW=50 kvar=10 model=1
New Generator.pv_far bus1=far.1.2.3 phases=3 kV=11 kW=500 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5
Set VoltageBases=[11]
CalcVoltageBases
""",
}

# A rated tie switch between b1 and b2, open at one end: only its own near-zero shunt current.
OPEN_SWITCH = {
    "master.dss": FEEDER["master.dss"].replace(
        "New Load.h1",
        "New Line.tie bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 switch=yes normamps=10\n"
        "Open Line.tie 1\nNew Load.h1",
    )
}


# A rated closed switch between b1 and Line.l2, in impedance form: its rows read its current I_e.
CLOSED_SWITCH = closed_switch(OPF_FEEDER, amps=AMPS)


def build(root: Path, circuit: dict[str, str], limits: tuple[float, float] = LIMITS) -> Case:
    write_circuit(root / "src", circuit)
    prepared = prepare_network(Network(id="t/amp", source="src", master="master.dss"), root=root)
    s_base = power_base([abs(complex(c.p_w, c.q_var)) for c in customers_of(prepared)])
    source = read_source(prepared.ctx, prepared.model)
    return Case(prepared, OPFProblem(prepared.model, source, *limits, 300.0, s_base))


def solve(case: Case, p_avail_w: list[float], q_max_var: list[float] | None = None) -> OPFResult:
    """Every PV unit rated at its available power; ``q_max_var`` None: the rating alone bounds
    ``q``."""
    customers = customers_of(case.prepared)
    assert tuple(c.element for c in customers) == case.problem.load_names
    return case.problem.solve(
        source_v_pu=1.0, load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers], pv_p_avail_w=p_avail_w,
        pv_s_rated_va=p_avail_w, costs=economic(len(p_avail_w)), pv_q_max_var=q_max_var,
    )  # fmt: skip


def line(case: Case, name: str) -> Element:
    (e,) = [e for e in case.prepared.model.elements if e.name == name]
    return e


def currents(e: Element, v: np.ndarray) -> np.ndarray:
    """Conductor currents (A) at both ends, ``Yprim V``."""
    assert e.yprim is not None
    local = np.array([0.0 if n == GROUND else v[n] for n in e.local_nodes()])
    return np.asarray(np.abs(e.yprim @ local))


def engine_loading(case: Case, result: OPFResult, name: str) -> float:
    """``max |I| / rating_a`` of ``name`` in OpenDSS, at the dispatch of ``result``."""
    ctx = case.prepared.ctx
    api = ctx.api
    for gen, p_w, q_var in zip(case.problem.pv_names, result.pv_p_w, result.pv_q_var, strict=True):
        api.Generators.Name(gen.split(".", 1)[1])
        api.Generators.kW(float(p_w) / 1e3)
        api.Generators.kvar(float(q_var) / 1e3)
    assert ctx.solve().converged
    ctx.activate_element(name)
    amps = np.abs(complex_from_interleaved(api.CktElement.Currents()))
    rating = line(case, name).rating_a
    assert rating is not None
    return float(np.max(amps) / rating)


def test_a_phase_conductor_ampacity_curtails_the_pv(tmp_path: Path) -> None:
    case = build(tmp_path, FEEDER)
    assert case.problem.line_names == ("Line.l2",)
    result = solve(case, [30e3, 30e3])
    assert result.status == SOLVED
    assert result.pv_p_w.sum() < 40e3  # curtailed
    l2 = line(case, "Line.l2")
    assert line_loading(l2, result.v) == pytest.approx(1.0, rel=1e-6)
    i = currents(l2, result.v) / AMPS
    np.testing.assert_allclose(i[[1, 2]], 1.0, rtol=1e-6)  # phases 2 and 3 (no shunt: ends equal)
    assert i[3] < 1.0 - 1e-3  # the neutral
    pairs = case.problem.pairs
    vpn = np.abs(result.v[pairs[:, 0]] - np.where(pairs[:, 1] == GROUND, 0, result.v[pairs[:, 1]]))
    assert np.max(vpn / case.problem.vpn_hi_v) < 0.999  # the line binds, not the voltages
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.verified, check.reason
    assert engine_loading(case, result, "Line.l2") == pytest.approx(1.0, rel=1e-6)


def test_a_neutral_conductor_ampacity_binds_before_the_phases(tmp_path: Path) -> None:
    case = build(tmp_path, NEUTRAL, WIDE)
    result = solve(case, [30e3], q_max_var=[0.0])
    assert result.status == SOLVED
    l2 = line(case, "Line.l2")
    i = currents(l2, result.v) / AMPS
    assert np.max(i) == pytest.approx(1.0, rel=1e-6)
    assert i[3] == pytest.approx(1.0, rel=1e-6)  # the neutral
    assert np.max(i[[0, 1, 2]]) < 0.9
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.verified, check.reason


def test_both_ends_of_a_line_with_shunt_capacitance_are_bounded(tmp_path: Path) -> None:
    case = build(tmp_path, CABLE, WIDE)
    result = solve(case, [500e3], q_max_var=[0.0])
    assert result.status == SOLVED
    cable = line(case, "Line.cable")
    i = currents(cable, result.v) / 20.0
    assert np.max(i[:3]) == pytest.approx(1.0, rel=1e-6)  # the source end binds
    assert np.max(i[3:]) < 0.99  # the far end, with half the charging current, does not
    assert line_loading(cable, result.v) <= 1.0 + 1e-6
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.verified, check.reason


def test_an_open_rated_switch_constrains_nothing(tmp_path: Path) -> None:
    case = build(tmp_path, OPEN_SWITCH)
    tie = line(case, "Line.tie")
    assert (tie.element_class, tie.rating_a) == ("switch", 10.0)
    assert [e.name for e in rated_lines(case.prepared.model)] == ["Line.l2", "Line.tie"]
    result = solve(case, [30e3, 30e3])
    assert result.status == SOLVED
    assert line_loading(tie, result.v) < 1e-6  # its rows hold only its own tiny shunt
    assert line_loading(line(case, "Line.l2"), result.v) == pytest.approx(1.0, rel=1e-6)
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.verified, check.reason


def test_a_closed_rated_switch_is_bounded_through_its_branch_current(tmp_path: Path) -> None:
    """The switch in impedance form carries ``I_e`` plus its tiny shunt's current: bounded by its
    ampacity as ``Line.l2`` is (curtailing the PV to it), and OpenDSS reads it at its rating."""
    case = build(tmp_path, CLOSED_SWITCH)
    assert [e.name for e in case.problem._switches] == ["Line.sw"]
    assert case.problem.line_names == ("Line.sw",)
    result = solve(case, [30e3, 30e3])
    assert result.status == SOLVED
    assert result.pv_p_w.sum() < 40e3  # curtailed
    check = verify(case.prepared.ctx, case.prepared.model, case.problem.bounds, result)
    assert check.verified, check.reason
    assert engine_loading(case, result, "Line.sw") == pytest.approx(1.0, rel=1e-6)


def test_a_dispatch_over_a_line_ampacity_is_not_verified(tmp_path: Path) -> None:
    case = build(tmp_path, FEEDER)
    result = solve(case, [30e3, 30e3])
    assert result.status == SOLVED
    model = case.prepared.model
    l2 = line(case, "Line.l2")
    lower = dataclasses.replace(l2, rating_a=0.95 * AMPS)
    derated = dataclasses.replace(model, elements=[lower if e is l2 else e for e in model.elements])
    check = verify(case.prepared.ctx, derated, case.problem.bounds, result)
    assert not check.verified
    assert check.reason is not None
    assert "line ampacity exceeded: Line.l2" in check.reason


WIDE_LIMITS = {"vmin_pu": 0.5, "vmax_pu": 1.5}
"""Voltage limits that never bind here: only the line's ampacity does."""


def test_the_labeller_curtails_to_the_line_ampacity(tmp_path: Path) -> None:
    out = tmp_path / "out"
    data = config(**{"networks.include": ["t/lv"], "networks.voltage_limits": WIDE_LIMITS})
    generate(data, out, catalog=line_catalog(tmp_path, AMPS), root=tmp_path)
    rows = read(out, "opf/opf_meta").to_pylist()
    congested = [r for r in rows if r["opf_class"] == "B"]
    assert congested  # the uncontrolled PV overloads the line
    for r in congested:
        assert (r["opf_status"], r["verified"]) == (SOLVED, True), r["verify_reason"]
        assert r["curtailment_w"] > 0.0
        assert r["n_rating_active"] == 1  # the one rated line; no transformer
        assert (r["n_vmin_active"], r["n_vmax_active"]) == (0, 0)


@pytest.mark.parametrize(
    ("amps", "opf_class", "status"),
    [(0.1, "B", NO_FREE_VARIABLE), (500.0, "A", FIXED_FEASIBLE)],
)
def test_without_pv_the_line_ampacity_sets_the_class(
    tmp_path: Path, amps: float, opf_class: str, status: str
) -> None:
    out = tmp_path / "out"
    data = config(**{"pv.penetration": 0.0, "networks.include": ["t/lv"],
                     "networks.voltage_limits": WIDE_LIMITS})  # fmt: skip
    generate(data, out, catalog=line_catalog(tmp_path, amps), root=tmp_path)
    rows = read(out, "opf/opf_meta").to_pylist()
    assert {(r["opf_class"], r["opf_status"]) for r in rows} == {(opf_class, status)}
    if status == FIXED_FEASIBLE:
        assert all(r["verified"] for r in rows)
