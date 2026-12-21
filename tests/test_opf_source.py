"""The OPF's voltage source on every layout the model accepts (three phases with a neutral
bonded to earth through a reactor, not an ideal ground; three wires with unequal sequence
impedances, a non-symmetric ``Y_s``; one phase) and at the extremes of
``variants.source_impedance_scale``. In each: the solve verifies in OpenDSS, its source current
``I_s`` is the current the network draws at the source and satisfies ``V_s + Z_s I_s = E``, the
source's power is that current's at the terminal plus the loss on ``Z_s`` at the ideal voltages,
the objective's gradient at the flat start is that of ``E``, and the stored ``E`` is OpenDSS's.
A model with two Vsources, or a Vsource whose star point is not ground, is refused upstream
(:func:`~gridfm_datakit_distr.model.source.vsource_of`); a Vsource of two phases (OpenDSS's
split-phase supply, legs 180° apart) or of four is refused when the network loads, before its
voltage bases are checked."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.io.model_parquet import source_columns, source_from_row
from gridfm_datakit_distr.model.source import scenario_e
from gridfm_datakit_distr.networks import prepare
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import load_network, prepare_network
from gridfm_datakit_distr.opf.problem import OPFProblem, OPFResult, economic
from gridfm_datakit_distr.opf.support import SOLVED
from gridfm_datakit_distr.opf.verify import verify
from gridfm_datakit_distr.variants.targets import collect_targets
from tests.circuits import OPF_FEEDER, write_circuit
from tests.test_opf_objective import Feeder, feeder
from tests.test_source_unbalance import thevenin

ANGLE_RAD = 1.0
"""Angle of the source's negative sequence where one is drawn."""
CURRENT_REL = 1e-8
"""``I_s`` against the network's current at the source and ``Y_s (E - V_s)``, relative to the
largest: the KCL and Thevenin rows hold to Ipopt's tolerance."""
POWER_REL = 1e-9
"""The NLP's source power against the network current's (as in ``test_opf_objective``)."""

LAYOUTS = {
    # 0.4 kV, four wires: the source on 1.2.3, its bus's neutral bonded through 0.01 ohm
    "three_phase_neutral": OPF_FEEDER["master.dss"],
    # 11 kV, three wires, Z2 != Z1: OpenDSS's Y_s is not symmetric
    "three_wire_asymmetric": """\
Clear
New Circuit.mv basekv=11 pu=1.0 phases=3 bus1=src angle=0 Z1=[0.5, 2] Z2=[0.6, 2.4] Z0=[1, 3]
New Line.l1 bus1=src.1.2.3 bus2=b1.1.2.3 phases=3 r1=0.3 x1=0.3 r0=0.6 x0=1.0 c1=0 c0=0
~ length=2 units=km
New Load.d bus1=b1.1.2.3 phases=3 conn=delta kV=11 kW=300 kvar=100 model=1
New Load.a bus1=b1.1 phases=1 kV=6.351 kW=100 kvar=30 model=1
New Generator.pv_b1 bus1=b1.2 phases=1 kV=6.351 kW=100 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5
New Generator.pv_b1abc bus1=b1.1.2.3 phases=3 kV=11 kW=150 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5
Set VoltageBases=[11]
CalcVoltageBases
""",
    "one_phase": """\
Clear
New Circuit.one basekv=0.23 pu=1.0 phases=1 bus1=src.1 MVAsc1=10
New Line.l bus1=src.1 bus2=b.1 phases=1 r1=0.1 x1=0.05 r0=0.1 x0=0.05 c1=0 c0=0 length=1
New Load.h bus1=b.1 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
New Generator.pv_b bus1=b.1 phases=1 kV=0.23 kW=2 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5
Set VoltageBases=[0.23]
CalcVoltageBases
""",
}


class _Recorder:
    """The problem's solver, keeping the solution ``x`` of its last call."""

    def __init__(self, solver: Any) -> None:
        self.solver, self.x = solver, np.zeros(0)

    def __call__(self, **kwargs: Any) -> Any:
        sol = self.solver(**kwargs)
        self.x = np.asarray(sol["x"], dtype=np.float64).ravel()
        return sol

    def stats(self) -> Any:
        return self.solver.stats()


class _Started(Exception):
    pass


def inputs(f: Feeder, problem: OPFProblem, u2: float) -> dict[str, Any]:
    """The compiled loads; PV available at ten times its compiled output (overvoltage where the
    source is weak), rated 1.1 times that."""
    api, avail = f.prepared.ctx.api, []
    for name in problem.pv_names:
        api.Generators.Name(name.split(".", 1)[1])
        avail.append(10e3 * float(api.Generators.kW()))
    return {"source_v_pu": 1.0, "source_u2": u2, "source_u2_angle_rad": ANGLE_RAD, **f.loads(),
            "pv_p_avail_w": avail, "pv_s_rated_va": [1.1 * p for p in avail],
            "costs": economic(len(avail))}  # fmt: skip


def gradient_at_start(f: Feeder, at: str, u2: float) -> tuple[float, float]:
    """``max |∇f(x0)|`` over the free variables at the flat start (Ipopt scales the objective by
    ``min(1, 100 / max |∇f(x0)|)``) and the largest real or imaginary part of ``E`` (pu)."""
    problem = f.problem(source_power_at=at)
    solver, seen = problem._solver, {}

    def capture(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Started

    problem._solver = capture
    with pytest.raises(_Started):
        problem.solve(**inputs(f, problem, u2))
    grad = np.asarray(solver.get_function("nlp_grad_f")(seen["x0"], seen["p"])[1]).ravel()
    free = np.asarray(seen["lbx"]).ravel() < np.asarray(seen["ubx"]).ravel()
    e = problem._source_e(np.asarray(seen["p"]).ravel())
    return float(np.abs(grad[free]).max()), float(max(np.abs(e.real).max(), np.abs(e.imag).max()))


def solve(f: Feeder, at: str) -> tuple[OPFProblem, OPFResult, np.ndarray]:
    """The OPF at the compiled state, its result and the source current variable ``I_s`` (A)."""
    problem = f.problem(source_power_at=at)
    recorder = _Recorder(problem._solver)
    problem._solver = recorder
    r = problem.solve(**inputs(f, problem, 0.0))
    nodes, o = problem._source.nodes, problem._o_s
    k = nodes.size
    i_s = (recorder.x[o : o + k] + 1j * recorder.x[o + k : o + 2 * k]) * (
        problem.s_base_va / problem._vb[nodes]
    )
    return problem, r, i_s


def check_source(f: Feeder, *, three_phase: bool) -> None:
    """Every invariant of the source on ``f`` (see the module's docstring)."""
    src, model, ctx = f.source, f.model, f.prepared.ctx
    # the stored E is the engine's: V_s + Z_s I_s of a solved state
    assert ctx.solve().converged
    stored = source_from_row(source_columns(model, src))
    np.testing.assert_array_equal(stored.nodes, src.nodes)
    engine = thevenin(ctx, model, stored)
    assert np.abs(engine - stored.e_v).max() <= 1e-13 * np.abs(stored.e_v).max()
    # the objective's gradient at the flat start holds E, no admittance
    for at in ("terminal", "ideal"):
        for u2 in (0.0, 0.02) if three_phase else (0.0,):
            grad, largest = gradient_at_start(f, at, u2)
            assert grad == pytest.approx(largest, rel=1e-12)
    for at in ("terminal", "ideal"):
        problem, r, i_s = solve(f, at)
        assert r.status == SOLVED
        assert r.iterations < 100
        check = verify(ctx, model, problem.bounds, r)
        assert check.verified, check.reason
        np.testing.assert_array_equal(problem._source.nodes, src.nodes)  # no ideal ground here
        v_s = r.v[src.nodes]
        i_net = (model.ybus() @ r.v)[src.nodes]  # no unit at the source's bus
        scale = np.abs(i_net).max()
        assert np.abs(i_s - i_net).max() <= CURRENT_REL * scale
        thevenin_i = src.y_s @ (scenario_e(src.e_v, 1.0) - v_s)
        assert np.abs(thevenin_i - i_net).max() <= CURRENT_REL * scale
        terminal = float(np.real(np.vdot(v_s, i_net)))
        loss = float(np.real(np.vdot(i_net, np.linalg.solve(src.y_s, i_net))))
        assert loss > 0
        expected = terminal if at == "terminal" else terminal + loss
        assert r.source_p_w == pytest.approx(expected, rel=POWER_REL)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_every_source_layout_solves_with_the_networks_current(tmp_path: Path, layout: str) -> None:
    f = feeder(tmp_path, LAYOUTS[layout])
    check_source(f, three_phase=f.source.nodes.size == 3)
    if layout == "three_wire_asymmetric":  # the case that tells Z_s from its transpose
        y = f.source.y_s
        assert np.abs(y - y.T).max() > 0.05 * np.abs(y).max()


@pytest.mark.parametrize("scale", [1e-2, 1e2])
def test_the_source_impedance_scale_leaves_the_opf_well_posed(tmp_path: Path, scale: float) -> None:
    """``variants.source_impedance_scale`` ``s`` divides ``Y_s`` by ``s`` (its only edit:
    ``Z1``, ``Z2``, ``Z0`` times ``s``), so ``cond(Y_s)`` does not change; at ``s = 1e-2`` and
    ``1e2`` the OPF keeps every invariant of the source."""
    master = OPF_FEEDER["master.dss"]
    write_circuit(tmp_path / "base" / "src", {"master.dss": master})
    base = prepare_network(Network(id="t/obj", source="src", master="master.dss"),
                           root=tmp_path / "base")  # fmt: skip
    target = collect_targets(base).source
    assert target is not None
    f = feeder(tmp_path / "scaled", master, (target.edit(scale),))
    np.testing.assert_allclose(f.source.y_s, target.y_s / scale, rtol=1e-12, atol=0)
    assert np.linalg.cond(f.source.y_s) == pytest.approx(np.linalg.cond(target.y_s), rel=1e-9)
    check_source(f, three_phase=True)


UNSUPPORTED = {
    # 2 x 230 V at 0 and 180 degrees (OpenDSS's two-phase Vsource), loads to ground and across
    "two_phase": """\
Clear
New Circuit.two basekv=0.46 pu=1.0 phases=2 bus1=src.1.2 angle=0 MVAsc3=5 MVAsc1=5
New Line.l bus1=src.1.2 bus2=b.1.2 phases=2 r1=0.1 x1=0.05 r0=0.2 x0=0.1 c1=0 c0=0
~ length=0.2 units=km
New Load.h1 bus1=b.1 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
New Load.h12 bus1=b.1.2 phases=1 kV=0.46 kW=4 kvar=1 model=1
Set VoltageBases=[0.398371686]
CalcVoltageBases
""",
    # four conductors 90 degrees apart
    "four_phase": """\
Clear
New Circuit.four basekv=0.4 pu=1.0 phases=4 bus1=src.1.2.3.4 angle=0 MVAsc3=5 MVAsc1=5
New Line.l bus1=src.1.2.3.4 bus2=b.1.2.3.4 phases=4 length=0.2 units=km
New Load.h1 bus1=b.1 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
Set VoltageBases=[0.4]
CalcVoltageBases
""",
}


@pytest.mark.parametrize(("layout", "phases"), [("two_phase", 2), ("four_phase", 4)])
def test_a_source_of_other_than_one_or_three_phases_is_refused_at_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, phases: int
) -> None:
    """Refused before the voltage bases are checked (and the source zone re-based)."""

    def no_base_check(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the bases were checked before the source")

    monkeypatch.setattr(prepare, "check_bases", no_base_check)
    write_circuit(tmp_path / "src", {"master.dss": UNSUPPORTED[layout]})
    network = Network(id="t/src", source="src", master="master.dss")
    with pytest.raises(ValueError, match=rf"has {phases} phases; only one- and three-phase"):
        load_network(network, root=tmp_path)


# --------------------------------------------------------------------------- Bug 2 regression


def test_live_source_filtering_consistent() -> None:
    """Bug 2: evaluation/opf.py and views/factor_graph.py apply live_source() filtering
    (strip ideal-ground source nodes) consistently with opf/problem.py."""
    import inspect

    from gridfm_datakit_distr.evaluation.opf import evaluate_opf_dispatch, evaluate_opf_scenario
    from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset

    # evaluation/opf.py must apply live_source
    src_dispatch = inspect.getsource(evaluate_opf_dispatch)
    assert "live_source" in src_dispatch, "evaluate_opf_dispatch must apply live_source"
    src_scenario = inspect.getsource(evaluate_opf_scenario)
    assert "live_source" in src_scenario, "evaluate_opf_scenario must apply live_source"

    # factor_graph.py _build must strip ideal grounds
    src_build = inspect.getsource(FactorGraphDataset._build)
    assert "ideal_grounds" in src_build, "_build must strip ideal grounds from the source"
