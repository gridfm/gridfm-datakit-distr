"""The OPF's objective and the controls it gained (needs the ``opf`` extra): the quadratic
tie-break, the source's export price, the ZIP loads' objective, the dispatchable generators'
capability circle, the storage units' reactive power and the source's power at its terminal;
each as the NLP, the stored labels, ``OPFScenarioSpec`` and the factor graph see it."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario
from gridfm_datakit_distr.evaluation.factor_graph import denormalize_opf_dispatch, evaluate_opf
from gridfm_datakit_distr.evaluation.opf import control_bound_excess, inverter_excess
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.source import Source, source_active_power
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf.labels import OPFLabeller, OPFRow
from gridfm_datakit_distr.opf.problem import (
    Costs,
    OPFProblem,
    OPFResult,
    PowerFlowStart,
    economic,
)
from gridfm_datakit_distr.opf.support import (
    LABEL_STATUSES,
    NO_FREE_VARIABLE,
    SOLVED,
    source_cost,
    tiebreak,
    zip_deviation_w,
)
from gridfm_datakit_distr.opf.verify import verify
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome
from gridfm_datakit_distr.views.factor_graph import (
    DEVICE_KINDS,
    FactorGraph,
    FactorGraphDataset,
    opf_objective,
    source_power_pu,
)
from tests.circuits import OPF_DEVICES, OPF_FEEDER, dg_catalog, opf_catalog, write_circuit
from tests.test_zip_loads import loads_of, zip_edit

VMIN_PU, VMAX_PU = 0.94, 1.10
PARITY_REL = 1e-10
"""Spec, factor graph and NLP objectives at the same float64 point: the same function."""


@dataclass
class Feeder:
    prepared: PreparedNetwork
    source: Source

    @property
    def model(self) -> ElectricalModel:
        return self.prepared.model

    def problem(self, **options: Any) -> OPFProblem:
        return OPFProblem(self.model, self.source, VMIN_PU, VMAX_PU, **options)

    def loads(self, scale: float = 1.0) -> dict[str, list[float]]:
        customers = customers_of(self.prepared)
        return {"load_p_w": [scale * c.p_w for c in customers],
                "load_q_var": [scale * c.q_var for c in customers]}  # fmt: skip

    def power_flow(self) -> np.ndarray:
        """OpenDSS's node voltages (V) at the compiled set-points, in the model's order."""
        ctx = self.prepared.ctx
        assert ctx.solve().converged
        order = {name: j for j, name in enumerate(ctx.ynode_order())}
        return ctx.ynode_voltages()[[order[n.opendss_node.lower()] for n in self.model.nodes]]


def feeder(root: Path, master: str, edits: tuple[str, ...] = ()) -> Feeder:
    write_circuit(root / "src", {"master.dss": master})
    prepared = prepare_network(
        Network(id="t/obj", source="src", master="master.dss"), root=root, edits=list(edits)
    )
    return Feeder(prepared, read_source(prepared.ctx, prepared.model))


def add(master: str, *rows: str) -> str:
    return master.replace("Set VoltageBases", "\n".join([*rows, "Set VoltageBases"]))


# ------------------------------------------------------------------------ the tie-break

# A twin of pv_h2 on its node, and two identical generators on pv_h3's node.
TWINS = add(
    OPF_FEEDER["master.dss"],
    "New Generator.pv_h2b bus1=b2.2.4 phases=1 kV=0.23 kW=2 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5",
    "New Generator.dg_a bus1=b2.3.4 phases=1 kV=0.23 kW=1 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5",
    "New Generator.dg_b bus1=b2.3.4 phases=1 kV=0.23 kW=1 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5",
)
PV_S, DG_S = 33e3, 22e3


def solve_twins(f: Feeder, costs: Costs, start: PowerFlowStart | None) -> OPFResult:
    """30 kW of PV on each unit: overvoltage, the PV units curtailed; the generators (10 times
    cheaper than the source) dispatched up to the voltage bound."""
    problem = f.problem()
    assert problem.pv_names == ("Generator.pv_h2", "Generator.pv_h2b", "Generator.pv_h3")
    assert problem.dg_names == ("Generator.dg_a", "Generator.dg_b")
    result = problem.solve(
        source_v_pu=1.0, **f.loads(), pv_p_avail_w=[30e3] * 3, pv_s_rated_va=[PV_S] * 3,
        pv_q_max_var=[0.44 * PV_S] * 3, costs=costs, start=start, dg_p_max_w=[20e3] * 2,
        dg_s_rated_va=[DG_S] * 2, dg_q_max_var=[0.44 * DG_S] * 2,
    )  # fmt: skip
    assert result.status == SOLVED
    return result


def test_the_tiebreak_splits_co_located_units_uniquely(tmp_path: Path) -> None:
    """Units on one node act on the network through their sum alone, so without the tie-break any
    split of it is optimal and the solver's path picks one. With ``cq = eps / S`` the split of an
    unbounded sum minimises ``sum q_k² / S_k``: ``q_k ∝ S_k``, from any start; twins split
    equally."""
    f = feeder(tmp_path, TWINS)
    s_ref = np.r_[[PV_S] * 3, [DG_S] * 2]
    c1 = economic(3, 2).c1
    p2, cq = np.r_[0.0, tiebreak(1e-4, s_ref)], tiebreak(1e-5, s_ref)
    v = f.power_flow()
    away = PowerFlowStart(v, np.array([25e3, 1e3, 5e3]), np.array([3e3, -3e3, 0.0]),
                          np.array([18e3, 1e3]), np.array([4e3, -4e3]))  # fmt: skip
    results = [solve_twins(f, Costs(c1, p2, cq), start) for start in (None, away)]
    for r in results:
        np.testing.assert_allclose(r.pv_p_w[0], r.pv_p_w[1], rtol=1e-8)  # the twins
        np.testing.assert_allclose(r.pv_q_var[0], r.pv_q_var[1], rtol=1e-8)
        np.testing.assert_allclose(r.dg_p_w[0], r.dg_p_w[1], rtol=1e-8)
        np.testing.assert_allclose(r.dg_q_var[0], r.dg_q_var[1], rtol=1e-8)
        assert r.pv_p_w[0] < 30e3 - 100.0  # curtailed: the split of p is free too
        # pv_h3 and the generators share a node, none at a reactive bound: q / S is the same
        shares = np.r_[r.pv_q_var[2] / PV_S, r.dg_q_var / DG_S]
        assert abs(r.pv_q_var[2]) < 0.44 * PV_S
        assert np.all(np.abs(r.dg_q_var) < 0.44 * DG_S)
        # to the solver's tolerance on a cost of 1e-5 per unit: without it they differ by 10 %
        np.testing.assert_allclose(shares, shares[0], rtol=1e-4)
        assert abs(shares[0]) > 0.05
    np.testing.assert_allclose(results[0].pv_q_var, results[1].pv_q_var, rtol=1e-4)
    np.testing.assert_allclose(results[0].dg_q_var, results[1].dg_q_var, rtol=1e-4)
    # without it the solver's barrier picks the split: not in proportion to the ratings
    r = solve_twins(f, Costs(c1, np.zeros(6)), None)
    assert abs(r.pv_q_var[2] / PV_S - r.dg_q_var[0] / DG_S) > 1e-2 * abs(r.dg_q_var[0] / DG_S)
    # the tie-break costs little: within eps of the rating per unit
    assert results[0].objective - r.objective < 1e-4 * (3 * PV_S + 2 * DG_S)


# ------------------------------------------------------------------- the ZIP objective


# ------------------------------------------------------------------------ the export price

# A 3 kW generator on h1's node; the PV units at 6 kW each against 5 kW of load: they alone export.
EXPORT = add(
    OPF_FEEDER["master.dss"],
    "New Generator.dg_h1 bus1=b1.1.4 phases=1 kV=0.23 kW=3 kvar=0 model=1 vminpu=0.6 vmaxpu=1.5",
)


def solve_export(f: Feeder, costs: Costs) -> OPFResult:
    """Wide voltage bounds: only the units' limits bind."""
    problem = OPFProblem(f.model, f.source, 0.5, 1.5, export_split=costs.export_split)
    assert problem.pv_names == ("Generator.pv_h2", "Generator.pv_h3")
    assert problem.dg_names == ("Generator.dg_h1",)
    result = problem.solve(
        source_v_pu=1.0, **f.loads(), pv_p_avail_w=[6e3] * 2, pv_s_rated_va=[6.6e3] * 2,
        pv_q_max_var=[0.44 * 6.6e3] * 2, costs=costs, dg_p_max_w=[3e3],
        dg_s_rated_va=[3.3e3], dg_q_max_var=[0.44 * 3.3e3],
    )  # fmt: skip
    assert result.status == SOLVED
    return result


def test_an_export_price_below_the_generators_cost_stops_their_export(tmp_path: Path) -> None:
    """Export at the import price (ratio 1): the generator (0.1 per W) runs at its capacity and
    the source exports. At 0.05 of it, below the generator's cost, the generator stops while the
    PV units (0 per W) still export at their available power; the objective is the two-piece
    cost at the solution (import and export never both above 0)."""
    f = feeder(tmp_path, EXPORT)
    linear = economic(2, 1)
    assert not linear.export_split  # the NLP of before
    r1 = solve_export(f, linear)
    assert r1.dg_p_w[0] == pytest.approx(3e3, rel=1e-6)
    np.testing.assert_allclose(r1.pv_p_w, 6e3, rtol=1e-6)
    cheap = replace(linear, source_c1_export=0.05)
    assert cheap.export_split
    r = solve_export(f, cheap)
    assert r.dg_p_w[0] < 1e-3 * 3e3
    np.testing.assert_allclose(r.pv_p_w, 6e3, rtol=1e-6)
    assert r.source_p_w < -5e3
    expected = source_cost(r.source_p_w, 1.0, 0.0, 0.05, 0.0) + 0.1 * r.dg_p_w[0]
    # the function itself: not Ipopt's f, which counts the inactive import's leftover too
    assert r.objective == pytest.approx(float(expected), rel=PARITY_REL)


def test_the_source_c2_does_not_penalise_export(tmp_path: Path) -> None:
    """A source ``c2`` of 1e-4 per W²: one quadratic for import and export would cap the export
    at ``c1 / (2 c2)`` = 5 kW, curtailing the PV units; the two-piece cost puts ``c2`` on import
    alone, so every unit runs at its capacity and the source exports more."""
    f = feeder(tmp_path, EXPORT)
    costs = replace(economic(2, 1), c2=np.array([1e-4, 0.0, 0.0, 0.0]))
    assert costs.export_split
    r = solve_export(f, costs)
    np.testing.assert_allclose(r.pv_p_w, 6e3, rtol=1e-6)
    assert r.dg_p_w[0] == pytest.approx(3e3, rel=1e-6)
    assert r.source_p_w < -5.5e3
    assert r.objective == pytest.approx(r.source_p_w + 0.1 * r.dg_p_w[0], rel=PARITY_REL)


def test_the_export_costs_are_checked() -> None:
    """The cost is convex: an export price within [0, the import price], a ``c2`` of export at
    least 0; a problem refuses costs of the other form."""
    with pytest.raises(ValueError, match="source_c1_export"):
        replace(economic(1), source_c1_export=1.5)
    with pytest.raises(ValueError, match="source_c1_export"):
        replace(economic(1), source_c1_export=-0.1)
    with pytest.raises(ValueError, match="source_c2_export"):
        replace(economic(1), source_c2_export=-1e-6)
    assert source_cost(-2.0, 1.0, 3.0, 0.5, 0.25) == pytest.approx(-0.5 * 2 + 0.25 * 4)
    assert source_cost(2.0, 1.0, 3.0, 0.5, 0.25) == pytest.approx(2 + 3 * 4)


def test_import_cost_lowers_the_voltages_and_loss_aware_does_not(tmp_path: Path) -> None:
    """Loads of constant-current ``P``: their power falls with the voltage. ``import_cost``
    minimises the source's power and so absorbs reactive power to shed load (conservation voltage
    reduction); ``loss_aware`` counts the shed load as no saving and keeps the voltages higher.
    Each solution is optimal for its own objective against the other's dispatch, and each
    objective is the stored source power less ``c1`` times ``zip_deviation_w``."""
    edits = tuple(zip_edit(n, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)) for n in loads_of(OPF_FEEDER))
    f = feeder(tmp_path, OPF_FEEDER["master.dss"], edits)
    loads = f.loads(8.0)
    out = {}
    for mode in ("import_cost", "loss_aware"):
        problem = f.problem(zip_objective=mode)
        r = problem.solve(
            source_v_pu=1.05, **loads, pv_p_avail_w=[1e3] * 2, pv_s_rated_va=[20e3] * 2,
            pv_q_max_var=[0.44 * 20e3] * 2, costs=economic(2),
        )  # fmt: skip
        assert r.status == SOLVED
        dev = zip_deviation_w(f.model, r.v, problem.load_names, loads["load_p_w"])
        expected = r.source_p_w - (dev if mode == "loss_aware" else 0.0)
        assert r.objective == pytest.approx(expected, rel=PARITY_REL)
        out[mode] = (r, dev)
    (cvr, dev_cvr), (la, dev_la) = out["import_cost"], out["loss_aware"]
    assert dev_cvr < dev_la - 50.0  # W: the loads draw less at the lower voltages
    assert cvr.source_p_w <= la.source_p_w  # import_cost's own optimum
    assert la.objective <= cvr.source_p_w - dev_cvr  # loss_aware's own optimum
    assert np.min(cvr.pv_q_var) < -500.0  # absorbing to lower the voltages


# --------------------------------------------------------------- the source's power


def test_the_source_power_at_the_terminal_lacks_the_source_losses(tmp_path: Path) -> None:
    """``ideal - terminal = Re(I_sᴴ Z_s I_s) > 0`` at any voltages (here OpenDSS's), and the NLP,
    ``source_active_power`` and their per-unit factor-graph twin agree at the NLP's solution."""
    f = feeder(tmp_path, OPF_FEEDER["master.dss"])
    v = f.power_flow()
    src = f.source
    ideal = source_active_power(src, v, 1.0, at="ideal")
    terminal = source_active_power(src, v, 1.0, at="terminal")
    i_s = src.y_s @ (src.e_v - v[src.nodes])
    loss = float(np.real(np.vdot(i_s, np.linalg.solve(src.y_s, i_s))))
    assert loss > 0
    assert ideal - terminal == pytest.approx(loss, rel=1e-9)
    for at in ("ideal", "terminal"):
        r = f.problem(source_power_at=at).solve(
            source_v_pu=1.0, **f.loads(), pv_p_avail_w=[30e3] * 2, pv_s_rated_va=[33e3] * 2,
            costs=economic(2),
        )  # fmt: skip
        assert r.status == SOLVED
        p = source_active_power(src, r.v, 1.0, at=at)
        assert r.source_p_w == pytest.approx(p, rel=PARITY_REL)


class _Started(Exception):
    pass


def objective_gradient_at_start(f: Feeder, at: str, u2: float = 0.0) -> tuple[float, float]:
    """``max |∇f(x0)|`` over the free variables at the NLP's flat start (Ipopt scales the
    objective by ``min(1, 100 / max |∇f(x0)|)``), and the largest real or imaginary part of the
    source's ideal voltages ``E`` (pu), with a negative sequence ``u2`` at an angle of 1 rad."""
    problem = f.problem(source_power_at=at)
    solver, seen = problem._solver, {}

    def capture(**kwargs: Any) -> Any:  # the solver's inputs, without solving
        seen.update(kwargs)
        raise _Started

    problem._solver = capture
    with pytest.raises(_Started):
        problem.solve(
            source_v_pu=1.0, source_u2=u2, source_u2_angle_rad=1.0, **f.loads(),
            pv_p_avail_w=[30e3] * 2, pv_s_rated_va=[33e3] * 2, costs=economic(2),
        )  # fmt: skip
    grad = np.asarray(solver.get_function("nlp_grad_f")(seen["x0"], seen["p"])[1]).ravel()
    free = np.asarray(seen["lbx"]).ravel() < np.asarray(seen["ubx"]).ravel()
    e = problem._source_e(np.asarray(seen["p"]).ravel())
    return float(np.abs(grad[free]).max()), float(max(np.abs(e.real).max(), np.abs(e.imag).max()))


STIFF_SOURCE = ("MVAsc3=100 MVAsc1=100", "MVAsc3=100000 MVAsc1=100000")
SHORT_LINE = ("bus2=b1.1.2.3.4 phases=4 linecode=lc4 length=0.2",
              "bus2=b1.1.2.3.4 phases=4 linecode=lc4 length=0.0002")  # fmt: skip


def test_the_objective_gradient_at_the_start_holds_no_admittance(tmp_path: Path) -> None:
    """The source's current ``I_s`` is a variable of the NLP, tied to the voltages by
    ``E - V_s - Z_s I_s = 0``: the objective's gradient at the flat start holds the start's
    voltages and current (``I_s = 0`` there), no admittance. A 1000 times stiffer source, or a
    1000 times shorter line at the source bus, leaves ``max |∇f(x0)|``, and with it Ipopt's
    objective scale, unchanged, also with a negative sequence at the source (the flat start puts
    the source nodes at ``E``); ``I_s`` as ``Y_s (E - V_s)`` or from the network's side of the
    source rows grew it with either."""
    master = OPF_FEEDER["master.dss"]
    weak = feeder(tmp_path / "weak", master)
    stiff = feeder(tmp_path / "stiff", master.replace(*STIFF_SOURCE))
    short = feeder(tmp_path / "short", master.replace(*SHORT_LINE))
    assert np.abs(stiff.source.y_s).max() > 500 * np.abs(weak.source.y_s).max()
    at_source = [np.abs(f.model.ybus()[f.source.nodes]).max() for f in (weak, short)]
    assert at_source[1] > 500 * at_source[0]
    for at in ("terminal", "ideal"):
        for f in (weak, stiff, short):
            for u2 in (0.0, 0.02):
                grad, largest = objective_gradient_at_start(f, at, u2)  # ∂p/∂I_s = V_s or E
                assert grad == pytest.approx(largest, rel=1e-12)


@pytest.mark.parametrize("change", [None, STIFF_SOURCE], ids=["weak", "stiff"])
def test_the_source_current_is_the_networks_at_the_solution(
    tmp_path: Path, change: tuple[str, str] | None
) -> None:
    """At the NLP's solution, with a weak and a 1000 times stiffer source: the source's power is
    ``Re(V_sᴴ I)`` at the terminal, ``I`` the current the network draws at the source nodes
    (their KCL from the network's side, ``(Y_state V)_s``: no load or switch there), and larger by
    exactly the source impedance's loss ``Re(Iᴴ Z_s I)`` ideal; the solve takes under 100
    iterations."""
    master = OPF_FEEDER["master.dss"]
    f = feeder(tmp_path, master if change is None else master.replace(*change))
    src, y_state = f.source, f.model.ybus()
    for at in ("terminal", "ideal"):
        r = f.problem(source_power_at=at).solve(
            source_v_pu=1.0, **f.loads(), pv_p_avail_w=[30e3] * 2, pv_s_rated_va=[33e3] * 2,
            costs=economic(2),
        )  # fmt: skip
        assert r.status == SOLVED
        assert r.iterations < 100
        i_net = (y_state @ r.v)[src.nodes]
        terminal = float(np.real(np.vdot(r.v[src.nodes], i_net)))
        loss = float(np.real(np.vdot(i_net, np.linalg.solve(src.y_s, i_net))))
        assert loss > 0
        expected = terminal if at == "terminal" else terminal + loss
        assert r.source_p_w == pytest.approx(expected, rel=1e-9)


# ------------------------------------------------------- stored labels, spec, factor graph


@dataclass
class Labelled:
    """A generated dataset and, per scenario, its OPF row as the labeller made it (float64)."""

    out: Path
    rows: dict[int, tuple[OPFRow, ScenarioOutcome, Source, ElectricalModel | None]]

    @property
    def reader(self) -> DatasetReader:
        return DatasetReader(self.out)

    def solved(self) -> list[int]:
        return sorted(s for s, (row, *_) in self.rows.items() if row.status == SOLVED)


def labelled(root: Path, catalog: Any, config: dict[str, Any]) -> Labelled:
    """``generate`` in this process, keeping each scenario's in-memory OPF row."""
    rows: dict[int, Any] = {}
    real = OPFLabeller.label

    def label(self: OPFLabeller, o: ScenarioOutcome) -> OPFRow:
        row = real(self, o)
        model = self.runner.state_model(str(o.state_id)) if o.state_id is not None else None
        rows[o.scenario_id] = (row, o, self.source, model)
        return row

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(OPFLabeller, "label", label)
        generate(GenerationConfig.model_validate(config), root / "out", catalog=catalog,
                 root=root)  # fmt: skip
    return Labelled(root / "out", rows)


def config(**sections: Any) -> dict[str, Any]:
    """PV units of one size on every customer (h7 and h10 share a node, no phase moves:
    co-located twins), storage, DG; the source at exactly 1 pu (float32 stores it exactly)."""
    return {
        "dataset_name": "o", "networks": {"include": ["t/dg"]},
        "variants": {"n_variants": 1, "phase_reallocation_fraction": 0.0},
        # a fixed latitude (10° N, near-noon output close to kWp all year): an explicit choice of
        # strong-PV states, which the export fixtures (a scenario importing, one exporting) need
        "pv": {"penetration": 1.0, "kwp": 5.0, "cloudiness": 0.0, "latitude": 10},
        "storage": {"share": 0.5}, "dg": {},
        "scenarios": {"n_scenarios_per_variant": 6, "source_voltage_pu": 1.0},
        "opf": {}, "settings": {"seed": 7, "num_processes": 1}, **sections,
    }  # fmt: skip


def dispatch(r: OPFResult) -> tuple[np.ndarray, np.ndarray]:
    """``p``, ``q`` in the OPF's order: PV, wind, storage, DG."""
    return (np.r_[r.pv_p_w, r.wind_p_w, r.bess_p_w, r.dg_p_w],
            np.r_[r.pv_q_var, r.wind_q_var, r.bess_q_var, r.dg_q_var])  # fmt: skip


def per_unit(g: FactorGraph, v: np.ndarray) -> np.ndarray:
    u = v / g.static.base_v
    return np.stack([u.real, u.imag], axis=-1)


@pytest.fixture(
    scope="module", params=["import_cost", "loss_aware", "export_price", "sampled_export"]
)
def parity(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Labelled:
    mode = request.param
    extra = {"loads": {"zip": {}}} if mode == "loss_aware" else {}
    opf: dict[str, Any] = {"zip_objective": mode}
    if mode == "export_price":  # export at 0.3 of the import price, above the DG's 0.1
        opf = {"costs": {"preset": "economic", "export_price_ratio": 0.3}}
    if mode == "sampled_export":  # a source c2 on import alone, export at half the price
        c2 = {"distribution": "uniform", "low": 1e-6, "high": 1e-5}
        opf = {"costs": {"preset": "sampled", "source_c2": c2, "export_price_ratio": 0.5}}
    root = tmp_path_factory.mktemp(f"parity_{mode}")
    data = labelled(root, dg_catalog(root), config(opf=opf, **extra))
    assert len(data.solved()) >= 4
    # both pieces of the source's cost are met: a content choice of the seed and the latitude
    if mode in ("export_price", "sampled_export"):
        p = [data.rows[s][0].result.source_p_w for s in data.solved()]
        assert min(p) < 0 < max(p), p
    return data


def test_the_objective_is_the_same_in_the_nlp_the_spec_and_the_factor_graph(
    parity: Labelled, request: pytest.FixtureRequest
) -> None:
    """At the label's float64 dispatch and voltages, ``OPFScenarioSpec.objective`` and
    ``opf_objective``, from the stored costs and the manifest's settings (the tie-breaks of the
    stored ``s_rated_va``, the ZIP objective, the source's power at its terminal), give
    ``opf_meta.objective`` to 1e-10; co-located twins of equal costs split equally. With
    ``loss_aware`` the factor graph's own ZIP deviation, of the float32 set-points, differs by
    their rounding."""
    reader = parity.reader
    ids = parity.solved()
    columns = ["scenario_id", "objective"]
    meta = {r["scenario_id"]: r for r in reader.rows("opf/opf_meta", ids, columns).to_pylist()}
    specs = OPFScenarioSpec.from_dataset(reader, ids)
    graphs = FactorGraphDataset(parity.out, task="opf", scenario_ids=ids)
    for g in graphs:
        row, o, source, model = parity.rows[g.scenario_id]
        r, spec, stored = row.result, specs[g.scenario_id], meta[g.scenario_id]["objective"]
        assert r is not None
        assert model is not None
        assert g.opf is not None
        assert stored == r.objective
        assert spec.der_cq is not None
        assert g.opf.cq_pu is not None
        p, q = dispatch(r)
        p_src = source_active_power(source, r.v, o.source_v_pu, o.source_u2,
                                    o.source_u2_angle_rad, at=spec.source_power_at)  # fmt: skip
        dev = 0.0
        if spec.zip_objective == "loss_aware":
            dev = zip_deviation_w(model, r.v, spec.load_names, o.load_p_w)
            assert abs(dev) > 1.0
        assert spec.objective(p_src, p, q, dev) == pytest.approx(stored, rel=PARITY_REL)
        s_base = g.static.s_base_va
        v_pu = per_unit(g, r.v)
        # eps64 in V_s moves Re(V_s^H Y_s (E - V_s)) ~2 eps64 ||Y_s|| ||V_s||^2: floor at p_src ~ 0
        v_s = v_pu[g.static.source_nodes, 0] + 1j * v_pu[g.static.source_nodes, 1]
        y_s = np.linalg.norm(g.static.y_s_pu, 2) * np.linalg.norm(v_s) ** 2
        floor = 64 * np.finfo(np.float64).eps * y_s * s_base
        assert source_power_pu(g, v_pu) * s_base == pytest.approx(p_src, rel=PARITY_REL, abs=floor)
        if spec.zip_objective == "loss_aware":  # the set-points as the NLP had them
            dev_names = list(g.static.devices.names)
            p0 = g.p0_pu.copy()
            p0[[dev_names.index(n) for n in spec.load_names]] = o.load_p_w / s_base
            exact = opf_objective(replace(g, p0_pu=p0), v_pu, p / s_base, q / s_base)
            assert exact == pytest.approx(stored, rel=PARITY_REL)
            rounded = opf_objective(g, v_pu, p / s_base, q / s_base)
            assert rounded == pytest.approx(stored, rel=1e-7)
        else:
            f = opf_objective(g, v_pu, p / s_base, q / s_base)
            assert f == pytest.approx(stored, rel=PARITY_REL)
        a, b = (spec.pv_names.index(f"Generator.pv_h{k}") for k in (7, 10))
        c = row.costs
        assert c is not None
        # equal costs alone imply an equal split: `sampled` draws c1, c2 per unit, and with
        # different costs the twins' optimum is a corner; the other modes give twins equal costs
        equal = (c.c1[1 + a], c.c2[1 + a]) == (c.c1[1 + b], c.c2[1 + b])
        assert equal or request.node.callspec.params["parity"] == "sampled_export"
        if equal:
            np.testing.assert_allclose(r.pv_p_w[a], r.pv_p_w[b], rtol=1e-6, atol=1e-3)
            np.testing.assert_allclose(r.pv_q_var[a], r.pv_q_var[b], rtol=1e-6, atol=1e-3)


def test_a_dataset_before_2_3_0_prices_export_at_the_import_price(
    parity: Labelled, tmp_path: Path
) -> None:
    """Without the export costs and the OPF's state (schema 2.2.0), the spec and the factor
    graph take ``source_c1``, ``source_c2`` and the scenario's state: one quadratic for import
    and export, the stored objective wherever the source imports, and where it exports the
    stored objective plus ``(c1 - c1_export) p + (c2 - c2_export) p²``."""
    copy = tmp_path / "legacy"
    shutil.copytree(parity.out, copy)
    for part in sorted((copy / "opf" / "opf_meta").rglob("*.parquet")):
        pq.write_table(pq.read_table(part).drop_columns(list(schema.OPF_META_COLUMNS_2_3)), part)
    manifest = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = "2.2.0"
    (copy / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    reader = DatasetReader(copy)
    ids = parity.solved()
    specs = OPFScenarioSpec.from_dataset(reader, ids)
    for g in FactorGraphDataset(copy, task="opf", scenario_ids=ids):
        row, o, source, model = parity.rows[g.scenario_id]
        r, spec = row.result, specs[g.scenario_id]
        assert g.opf is not None
        assert g.opf.state_id == o.state_id
        assert spec.source_c1_export is None
        p, q = dispatch(r)
        p_src = source_active_power(source, r.v, o.source_v_pu, o.source_u2,
                                    o.source_u2_angle_rad, at=spec.source_power_at)  # fmt: skip
        dev = 0.0
        if spec.zip_objective == "loss_aware":
            dev = zip_deviation_w(model, r.v, spec.load_names, o.load_p_w)
        f = spec.objective(p_src, p, q, dev)
        c = row.costs
        assert (spec.source_c1, spec.source_c2) == (c.c1[0], c.c2[0])
        expected = r.objective
        if p_src < 0:
            expected += (c.c1[0] - c.c1_export) * p_src + (c.c2[0] - c.source_c2_export) * p_src**2
        assert f == pytest.approx(expected, rel=1e-9, abs=1e-6)
        if spec.zip_objective != "loss_aware":
            s_base = g.static.s_base_va
            graph_f = opf_objective(g, per_unit(g, r.v), p / s_base, q / s_base)
            assert graph_f == pytest.approx(f, rel=PARITY_REL, abs=1e-9)


# ----------------------------------------------------------- generators: circle, symmetric q


@pytest.fixture(scope="module")
def overvoltage(tmp_path_factory: pytest.TempPathFactory) -> Labelled:
    """DG alone, ten times cheaper than the source, under a 1.05 pu upper bound."""
    root = tmp_path_factory.mktemp("dg_q")
    limits = {"include": ["t/dg"], "voltage_limits": {"vmin_pu": 0.9, "vmax_pu": 1.05}}
    data = config(networks=limits, pv={"penetration": 0.0}, storage=None,
                  scenarios={"n_scenarios_per_variant": 8})  # fmt: skip
    return labelled(root, dg_catalog(root), {**data, "settings": {"seed": 4, "num_processes": 1}})


def test_dg_absorb_reactive_power_within_the_circle_under_overvoltage(
    overvoltage: Labelled,
) -> None:
    """At an active upper voltage bound a generator absorbs reactive power (q < 0) rather than
    give up its cheap active power, out to its circle ``p² + q² <= (1.1 p_avail)²`` or its
    ``|q| <= 0.44 S``; OpenDSS reproduces every label and the evaluation finds it feasible, while
    the same dispatch with ``q`` past either limit is not."""
    out = overvoltage.out
    meta = {r["scenario_id"]: r for r in read_table(out / "opf/opf_meta").to_pylist()}
    der = read_table(out / "opf/opf_der").to_pylist()
    pf = [r for r in read_table(out / "scenarios/der").to_pylist() if r["der_type"] == "dg"]
    avail = {(r["scenario_id"], r["element_idx"]): r["p_avail_w"] for r in pf}
    solved = overvoltage.solved()
    assert solved
    assert all(meta[s]["verified"] and meta[s]["verify_max_dv_pu"] <= 1e-6 for s in solved)
    absorbing = 0
    for r in der:
        s = 1.1 * avail[r["scenario_id"], r["element_idx"]]
        assert r["q_max_var"] == pytest.approx(0.44 * s, rel=1e-6)
        assert abs(r["q_var"]) <= r["q_max_var"] * (1 + 1e-6)
        assert np.hypot(r["p_w"], r["q_var"]) <= s * (1 + 1e-6)
        if meta[r["scenario_id"]]["n_vmax_active"] >= 1 and r["q_var"] < -0.5 * r["q_max_var"]:
            absorbing += 1
    assert absorbing >= 3
    reader = overvoltage.reader
    specs = OPFScenarioSpec.from_dataset(reader, solved)
    for sc in reader.scenarios(solved):
        spec, model = specs[sc.scenario_id], reader.state_model(sc)
        label = spec.label_dispatch
        e = evaluate_opf_scenario(sc, spec, label, model_at_state=model)
        assert e.feasible, e
        assert e.inverter_excess_pu <= 1e-6
        assert e.control_bound_excess_pu <= 1e-6
        k = int(np.argmin(label.dg_q_var))
        q = label.dg_q_var.copy()
        q[k] = -1.05 * spec.dg_q_max_var[k]  # past |q| <= q_max, relative to the capacity
        excess = 0.05 * spec.dg_q_max_var[k] / spec.dg_p_max_w[k]
        assert control_bound_excess(spec, replace(label, dg_q_var=q)) == pytest.approx(excess)
        p = label.dg_p_w.copy()
        p[k] = spec.dg_p_max_w[k]
        q[k] = -1.01 * np.sqrt(spec.dg_s_rated_va[k] ** 2 - p[k] ** 2)  # past the circle
        if abs(q[k]) <= spec.dg_q_max_var[k]:
            assert inverter_excess(spec, replace(label, dg_p_w=p, dg_q_var=q)) > 1e-5


# ---------------------------------------------------------------- storage: reactive power


def key(row: dict[str, Any]) -> tuple[int, int]:
    return row["scenario_id"], row["element_idx"]


def storage_config(**storage: Any) -> dict[str, Any]:
    """A 20 kW unit on every customer of the slice feeder, charging and discharging."""
    return {
        "dataset_name": "s", "networks": {"include": ["t/lv"]}, "variants": {"n_variants": 1},
        "pv": {"penetration": 1.0, "kwp": 30.0, "inverter_kva_per_kwp": 1.0},
        "storage": {"share": 1.0, "kw": 20.0, **storage},
        "scenarios": {"n_scenarios_per_variant": 8}, "opf": {},
        "settings": {"seed": 4, "chunk_size": 4, "num_processes": 1},
    }  # fmt: skip


@pytest.fixture(scope="module")
def storage(tmp_path_factory: pytest.TempPathFactory) -> Labelled:
    root = tmp_path_factory.mktemp("bess_q")
    return labelled(root, opf_catalog(root), storage_config())


def test_storage_dispatches_reactive_power_at_its_setpoint(storage: Labelled) -> None:
    """Charging and discharging units keep their power-flow set-point ``p`` and dispatch ``q``
    within ``min(0.44 S, sqrt(S² - p²))``; the labels verify in OpenDSS, read back through the
    factor graph to the spec's label and evaluate feasible from the stored tables; ``p`` off its
    set-point or ``q`` past its limit is a control-bound excess."""
    out = storage.out
    pf = {
        key(r): r for r in read_table(out / "scenarios/der").to_pylist() if r["der_type"] == "bess"
    }
    rows = [r for r in read_table(out / "opf/opf_der").to_pylist() if key(r) in pf]
    assert rows
    assert any(r["p_w"] > 1e3 for r in rows)
    assert any(r["p_w"] < -1e3 for r in rows)
    for r in rows:
        d = pf[key(r)]
        s, p = float(d["s_rated_va"]), float(d["p_w"])
        assert r["p_w"] == d["p_w"]
        assert r["q_max_var"] == pytest.approx(min(0.44 * s, np.sqrt(max(s**2 - p**2, 0.0))),
                                               rel=1e-6)  # fmt: skip
        assert abs(r["q_var"]) <= r["q_max_var"] * (1 + 1e-6)
    assert sum(abs(r["q_var"]) > 100.0 for r in rows) >= 3
    meta = read_table(out / "opf/opf_meta").to_pylist()
    labels = [m["scenario_id"] for m in meta if m["opf_status"] in LABEL_STATUSES]
    assert all(m["verified"] and m["verify_max_dv_pu"] <= 1e-6 for m in meta
               if m["opf_status"] in LABEL_STATUSES)  # fmt: skip
    reader = storage.reader
    specs = OPFScenarioSpec.from_dataset(reader, labels)
    graphs = FactorGraphDataset(out, task="opf", scenario_ids=labels)
    bess_kind = DEVICE_KINDS.index("bess")
    for g, sc in zip(graphs, reader.scenarios(labels), strict=True):
        assert g.scenario_id == sc.scenario_id
        spec, o = specs[sc.scenario_id], g.opf
        assert o is not None
        assert spec.bess_names
        assert (g.static.devices.kind[o.unit_device] == bess_kind).sum() == len(spec.bess_names)
        d = denormalize_opf_dispatch(g, o.p_pu, o.q_pu)
        np.testing.assert_allclose(d.bess_p_w, spec.label_dispatch.bess_p_w, rtol=1e-15)
        np.testing.assert_allclose(d.bess_q_var, spec.label_dispatch.bess_q_var, rtol=1e-15)
        assert evaluate_opf(graphs, g, o.p_pu, o.q_pu).feasible
        model = reader.state_model(sc)
        label = spec.label_dispatch
        assert evaluate_opf_scenario(sc, spec, label, model_at_state=model).feasible
        moved = replace(label, bess_p_w=label.bess_p_w + 0.01 * spec.bess_s_rated_va)
        assert control_bound_excess(spec, moved) == pytest.approx(0.01, rel=1e-3)
        beyond = replace(label, bess_q_var=spec.bess_q_max_var + 0.02 * spec.bess_s_rated_va)
        assert control_bound_excess(spec, beyond) >= 0.02 * (1 - 1e-3)


def test_storage_without_reactive_control_has_no_reactive_power(tmp_path: Path) -> None:
    """``storage.reactive_control: false``: its rows in ``opf/opf_der`` have ``q = 0`` and a
    limit of 0, as in the power flow; it is no control a violation can move."""
    out = tmp_path / "out"
    generate(GenerationConfig.model_validate(storage_config(reactive_control=False)), out,
             catalog=opf_catalog(tmp_path), root=tmp_path)  # fmt: skip
    pf = {key(r) for r in read_table(out / "scenarios/der").to_pylist() if r["der_type"] == "bess"}
    rows = [r for r in read_table(out / "opf/opf_der").to_pylist() if key(r) in pf]
    assert rows
    assert all(r["q_var"] == r["q_max_var"] == 0.0 for r in rows)
    meta = read_table(out / "opf/opf_meta").to_pylist()
    assert NO_FREE_VARIABLE in {m["opf_status"] for m in meta}  # at night: nothing to move


# The device feeder with a generator for its house PV unit and a storage unit for its delta one.
DEVICES = OPF_DEVICES["master.dss"].replace("Generator.pv_house", "Generator.dg_house").replace(
    "Generator.pv_delta3", "Generator.bess_delta3")  # fmt: skip


def test_verify_bounds_storage_and_generators_by_their_reactive_limit(tmp_path: Path) -> None:
    """OpenDSS's check of a label sets the storage unit's and the generator's ``p`` and ``q``
    and fails a ``|q|`` past its limit that the capability circle alone would pass."""
    f = feeder(tmp_path, DEVICES)
    problem = f.problem()
    assert (problem.bess_names, problem.dg_names) == (("Generator.bess_delta3",),
                                                      ("Generator.dg_house",))  # fmt: skip
    bess_q = float(np.sqrt(11e3**2 - 10e3**2))  # 10 kW discharging, rated 11 kVA
    api = f.prepared.ctx.api
    api.Vsources.First()
    r = problem.solve(
        source_v_pu=float(api.Vsources.PU()), **f.loads(), pv_p_avail_w=[10e3],
        pv_s_rated_va=[11e3], pv_q_max_var=[0.44 * 11e3], costs=economic(1, 1, 1),
        bess_p_w=[10e3], bess_q_max_var=[bess_q], dg_p_max_w=[3e3], dg_s_rated_va=[3.3e3],
        dg_q_max_var=[0.3 * 3.3e3],
    )  # fmt: skip
    assert r.status == SOLVED
    np.testing.assert_array_equal(r.bess_p_w, [10e3])
    assert abs(r.bess_q_var[0]) <= bess_q * (1 + 1e-7)
    check = verify(f.prepared.ctx, f.model, problem.bounds, r)
    assert check.verified, check.reason
    assert check.max_dv_pu <= 1e-6
    bess = replace(r, bess_q_var=np.array([-1.05 * bess_q]))
    assert bess.bess_q_var[0] ** 2 + 10e3**2 > 11e3**2  # its limit is the circle's at 10 kW
    over = verify(f.prepared.ctx, f.model, problem.bounds, bess)
    assert over.reason is not None
    assert "storage box bound exceeded: Generator.bess_delta3" in over.reason
    dg = replace(r, dg_p_w=np.array([1e3]), dg_q_var=np.array([-1.1 * 0.3 * 3.3e3]))
    assert np.hypot(1e3, 1.1 * 0.3 * 3.3e3) < 3.3e3  # inside its circle
    over = verify(f.prepared.ctx, f.model, problem.bounds, dg)
    assert over.reason is not None
    assert "DG box bound exceeded: Generator.dg_house" in over.reason
