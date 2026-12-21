"""OPF evaluation metrics: a predicted dispatch after an OpenDSS power flow.

The metric functions need neither CasADi nor the engine; the OpenDSS checks need the engine; the
tests against an OPF label need CasADi to solve it (skipped without the ``opf`` extra).
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.evaluation import (
    DispatchError,
    OPFDispatch,
    OPFScenarioEvaluation,
    OPFScenarioSpec,
    ValueSummary,
    aggregate_opf,
    dispatch_error,
    evaluate_opf_dispatch,
)
from gridfm_datakit_distr.evaluation.opf import control_bound_excess, inverter_excess
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.pairs import pair_nominal_v
from gridfm_datakit_distr.model.source import Source, source_active_power
from gridfm_datakit_distr.model.units import DER_ORDER
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import PreparedNetwork, customers_of, prepare_network
from gridfm_datakit_distr.opf.support import line_loading, transformer_loading, vpn_bounds
from tests.circuits import OPF_DEVICES, OPF_FEEDER, write_circuit

VMIN_PU, VMAX_PU = 0.94, 1.10
PV_KW = 30.0
"""Per PV unit of the feeder: the far end rises above its upper bound uncontrolled."""
ZERO = np.zeros(0)


def arr(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float64)


def make_spec(**overrides: Any) -> OPFScenarioSpec:
    """Two PV units (the second rated 0 VA) and two generators (the second out of service), each
    rated 1.1 kVA per kW with ``|q| <= 0.44 S``."""
    fields: dict[str, Any] = {
        "pv_names": ("Generator.pv_a", "Generator.pv_b"),
        "dg_names": ("Generator.dg_a", "Generator.dg_b"),
        "pv_p_avail_w": arr(4e3, 0.0),
        "pv_s_rated_va": arr(5e3, 0.0),
        "pv_q_max_var": arr(2e3, 0.0),
        "dg_p_max_w": arr(10e3, 0.0),
        "dg_s_rated_va": arr(11e3, 0.0),
        "dg_q_max_var": arr(4.84e3, 0.0),
        "source_c1": 1.0,
        "source_c2": 0.0,
        "der_c1": arr(0.0, 0.0, 0.1, 0.1),
        "der_c2": np.zeros(4),
        "source_v_pu": 1.0,
        "vmin_pu": VMIN_PU,
        "vmax_pu": VMAX_PU,
        "label_objective": 0.0,
        "label_dispatch": OPFDispatch(
            pv_p_w=arr(3e3, 0.0),
            pv_q_var=arr(1e3, 0.0),
            dg_p_w=arr(5e3, 0.0),
            dg_q_var=arr(2e3, 0.0),
        ),
    }
    fields.update(overrides)
    return OPFScenarioSpec(**fields)


# ----------------------------------------------------------------- canonical DER order


def test_opf_dispatch_is_keyword_only_and_in_der_order() -> None:
    """``OPFDispatch`` refuses positional construction — the old field order ``(pv, dg, wind,
    bess)`` could silently swap two kinds' arrays — and stores its fields in ``DER_ORDER``."""
    with pytest.raises(TypeError):
        OPFDispatch(arr(1.0), arr(0.0))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        OPFDispatch(arr(1.0), arr(0.0), arr(2.0), arr(0.0))  # type: ignore[call-arg]
    names = [f.name for f in dataclasses.fields(OPFDispatch)]
    assert names == [
        "pv_p_w", "pv_q_var", "wind_p_w", "wind_q_var",
        "bess_p_w", "bess_q_var", "dg_p_w", "dg_q_var",
    ]  # fmt: skip
    d = OPFDispatch(
        pv_p_w=arr(1.0), pv_q_var=arr(10.0), wind_p_w=arr(2.0), wind_q_var=arr(20.0),
        bess_p_w=arr(3.0), bess_q_var=arr(30.0), dg_p_w=arr(4.0), dg_q_var=arr(40.0),
    )  # fmt: skip
    assert list(d.p_w) == [1.0, 2.0, 3.0, 4.0]  # PV, wind, storage, generators: DER_ORDER
    assert list(d.q_var) == [10.0, 20.0, 30.0, 40.0]
    assert [kind for kind, _ in d.der.items()] == list(DER_ORDER)
    assert list(d.der.of("dg").p_w) == [4.0]


def test_scenario_spec_groups_and_flat_compat() -> None:
    """``OPFScenarioSpec`` groups its fields into ``controls``/``costs``/``source``/``limits``/
    ``label``/``settings``; the old flat names still read, construct and ``replace``."""
    spec = make_spec()
    # the groups hold the same values the flat properties read
    assert spec.controls.pv_names == spec.pv_names
    assert spec.controls.pv.p_avail_w is spec.pv_p_avail_w
    assert spec.controls.dg.p_avail_w is spec.dg_p_max_w
    assert spec.controls.bess.p_avail_w is spec.bess_p_w
    assert spec.costs.source_c1 == spec.source_c1
    assert spec.costs.der_c1 is spec.der_c1
    assert spec.source.source_v_pu == spec.source_v_pu
    assert spec.limits.vmin_pu == spec.vmin_pu
    assert spec.label.label_dispatch is spec.label_dispatch
    assert spec.settings.s_base_va == spec.s_base_va
    assert spec.names == spec.controls.names
    # new-style construction from the groups gives the same spec
    nested = OPFScenarioSpec(
        controls=spec.controls, costs=spec.costs, source=spec.source,
        limits=spec.limits, label=spec.label, settings=spec.settings,
    )  # fmt: skip
    assert nested.controls is spec.controls
    assert nested.label_dispatch is spec.label_dispatch
    assert nested.names == spec.names
    # the legacy flat construction and replace keep working
    moved = replace(spec, pv_q_max_var=arr(30e3, 0.0), s_base_va=None)
    assert moved.controls.pv.q_max_var is moved.pv_q_max_var
    assert list(moved.pv_q_max_var) == [30e3, 0.0]
    assert moved.s_base_va is None
    assert moved.settings.s_base_va is None
    assert moved.pv_names == spec.pv_names
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        OPFScenarioSpec(bogus=1)  # type: ignore[call-arg]


# ----------------------------------------------------------------- without engine or CasADi


def test_dispatch_error_against_the_label() -> None:
    label = OPFDispatch(
        pv_p_w=arr(1e3, 2e3), pv_q_var=arr(0.0, 0.0), dg_p_w=arr(4e3), dg_q_var=arr(1e3)
    )
    predicted = OPFDispatch(
        pv_p_w=arr(1.5e3, 2e3), pv_q_var=arr(300.0, -400.0), dg_p_w=arr(3e3), dg_q_var=arr(1e3)
    )
    e = dispatch_error(predicted, label)
    assert e.p_mae_w == pytest.approx(500.0)  # |dp| = 500, 0, 1000
    assert e.p_rmse_w == pytest.approx(math.sqrt((500.0**2 + 1000.0**2) / 3))
    assert e.p_max_w == 1000.0
    assert e.q_mae_var == pytest.approx(700.0 / 3)
    assert e.q_rmse_var == pytest.approx(math.sqrt((300.0**2 + 400.0**2) / 3))
    assert e.q_max_var == 400.0
    assert e.p_rel_l1 == pytest.approx(1500.0 / 7000.0)
    assert dispatch_error(label, label) == DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_dispatch_error_edge_cases() -> None:
    none = OPFDispatch(pv_p_w=ZERO, pv_q_var=ZERO)
    assert dispatch_error(none, none) == DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    night = OPFDispatch(pv_p_w=arr(0.0, 0.0), pv_q_var=arr(0.0, 0.0))
    assert dispatch_error(night, night).p_rel_l1 == 0.0
    assert math.isnan(
        dispatch_error(OPFDispatch(pv_p_w=arr(1.0, 0.0), pv_q_var=arr(0.0, 0.0)), night).p_rel_l1
    )
    with pytest.raises(ValueError, match="different sizes"):
        dispatch_error(OPFDispatch(pv_p_w=arr(1.0), pv_q_var=arr(0.0)), night)


def test_inverter_and_control_bounds() -> None:
    spec = make_spec()
    inside = OPFDispatch(
        pv_p_w=arr(4e3, 0.0), pv_q_var=arr(-2e3, 0.0), dg_p_w=arr(10e3, 0.0), dg_q_var=arr(0.0, 0.0)
    )
    assert inverter_excess(spec, inside) == 0.0  # |S| = 4.47 kVA of 5
    assert control_bound_excess(spec, inside) == 0.0
    beyond_circle = replace(inside, pv_q_var=arr(3e3, 0.0))  # |S| = 5 kVA, |q| 1 kvar too much
    assert inverter_excess(spec, beyond_circle) == pytest.approx(0.0, abs=1e-15)
    assert control_bound_excess(spec, beyond_circle) == pytest.approx(1e3 / 5e3)
    over = replace(inside, pv_p_w=arr(6e3, 0.0), pv_q_var=arr(0.0, 0.0))
    assert inverter_excess(spec, over) == pytest.approx(6e3 / 5e3 - 1)
    assert control_bound_excess(spec, over) == pytest.approx(2e3 / 5e3)  # p_avail 4 kW
    negative = replace(inside, pv_p_w=arr(-500.0, 0.0))
    assert control_bound_excess(spec, negative) == pytest.approx(500.0 / 5e3)
    dg = replace(inside, dg_p_w=arr(12e3, 0.0), dg_q_var=arr(-1e3, 0.0))
    assert control_bound_excess(spec, dg) == pytest.approx(2e3 / 10e3)
    absorbing = replace(inside, dg_q_var=arr(-4.84e3, 0.0))  # |q| at its bound, either sign
    assert control_bound_excess(spec, absorbing) == 0.0
    assert inverter_excess(spec, absorbing) == pytest.approx(np.hypot(10e3, 4.84e3) / 11e3 - 1)
    dg_q = replace(inside, dg_p_w=arr(5e3, 0.0), dg_q_var=arr(-5.84e3, 0.0))  # inside the circle
    assert inverter_excess(spec, dg_q) == 0.0
    assert control_bound_excess(spec, dg_q) == pytest.approx(1e3 / 10e3)
    # a unit of scale 0 (rated 0 VA, out of service): infinite at any output, no 0/0 warning
    zero_rated = replace(inside, pv_q_var=arr(-2e3, 1e-3))
    assert inverter_excess(spec, zero_rated) == math.inf
    assert control_bound_excess(spec, zero_rated) == math.inf
    out_of_service = replace(inside, dg_q_var=arr(0.0, 1.0))
    assert inverter_excess(spec, out_of_service) == math.inf  # its circle has radius 0
    assert control_bound_excess(spec, out_of_service) == math.inf
    # within zero_tol_va (the NLP's round-off) such a unit is at zero output, above it not
    round_off = replace(inside, pv_p_w=arr(4e3, -1e-9), pv_q_var=arr(-2e3, 1e-9),
                        dg_q_var=arr(0.0, 1e-9))  # fmt: skip
    assert inverter_excess(spec, round_off) == math.inf
    assert control_bound_excess(spec, round_off) == math.inf
    assert inverter_excess(spec, round_off, zero_tol_va=1e-6) == 0.0
    assert control_bound_excess(spec, round_off, zero_tol_va=1e-6) == 0.0
    assert inverter_excess(spec, zero_rated, zero_tol_va=1e-6) == math.inf  # 1 mvar
    assert control_bound_excess(spec, out_of_service, zero_tol_va=1e-6) == math.inf  # 1 var
    # a non-finite control is within no bound: infinite, as the bounds are always defined
    not_finite = replace(inside, pv_p_w=arr(math.nan, 0.0))
    assert inverter_excess(spec, not_finite) == math.inf
    assert control_bound_excess(spec, not_finite) == math.inf


def test_storage_bounds() -> None:
    """A storage unit's active power is its set-point, its ``|q|`` within its limit; both
    excesses relative to its rating; it has no circle of its own (its limit is inside one)."""
    bess = {"bess_names": ("Generator.bess_a",), "bess_p_w": arr(-3e3),
            "bess_s_rated_va": arr(5.5e3), "bess_q_max_var": arr(2e3),
            "der_c1": arr(0.0, 0.0, 0.0, 0.1, 0.1), "der_c2": np.zeros(5)}  # fmt: skip
    spec = make_spec(**bess)
    inside = OPFDispatch(
        pv_p_w=arr(4e3, 0.0),
        pv_q_var=arr(-2e3, 0.0),
        dg_p_w=arr(10e3, 0.0),
        dg_q_var=arr(0.0, 0.0),
        bess_p_w=arr(-3e3),
        bess_q_var=arr(-2e3),
    )
    assert control_bound_excess(spec, inside) == 0.0
    assert inverter_excess(spec, inside) == 0.0
    moved = replace(inside, bess_p_w=arr(-2.9e3))
    assert control_bound_excess(spec, moved) == pytest.approx(100.0 / 5.5e3)
    beyond = replace(inside, bess_q_var=arr(2.5e3))
    assert control_bound_excess(spec, beyond) == pytest.approx(500.0 / 5.5e3)
    assert inverter_excess(spec, beyond) == 0.0
    with pytest.raises(ValueError, match=r"dispatch.bess_q_var: expected 1 values"):
        control_bound_excess(spec, replace(inside, bess_q_var=ZERO))


def evaluation(**overrides: Any) -> OPFScenarioEvaluation:
    fields: dict[str, Any] = {
        "converged": True,
        "setpoints_ok": True,
        "feasible": True,
        "voltage_excess_pu": 0.0,
        "transformer_excess_pu": 0.0,
        "line_excess_pu": 0.0,
        "inverter_excess_pu": 0.0,
        "control_bound_excess_pu": 0.0,
        "objective_pred": 100.0,
        "objective_gap_abs": 0.0,
        "objective_gap_rel": 0.0,
        "dispatch": DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }
    fields.update(overrides)
    return OPFScenarioEvaluation(**fields)


def test_aggregate_opf() -> None:
    nan = math.nan
    evaluations = [
        evaluation(objective_gap_abs=1.0, objective_gap_rel=0.01),
        evaluation(feasible=False, voltage_excess_pu=0.02, objective_gap_abs=-3.0,
                   objective_gap_rel=-0.03, dispatch=DispatchError(10, 10, 10, 2, 2, 2, 0.1)),
        evaluation(converged=False, setpoints_ok=False, feasible=False, voltage_excess_pu=nan,
                   transformer_excess_pu=nan, line_excess_pu=nan, inverter_excess_pu=0.5,
                   objective_pred=nan, objective_gap_abs=nan, objective_gap_rel=nan),
        evaluation(feasible=False, control_bound_excess_pu=math.inf),
    ]  # fmt: skip
    m = aggregate_opf(evaluations)
    assert m.n_scenarios == 4
    assert m.convergence_rate == 0.75
    assert m.feasibility_rate == 0.25
    assert m.voltage_excess_pu.count == 3  # converged only
    assert m.voltage_excess_pu.max == 0.02
    assert m.voltage_excess_pu.mae == pytest.approx(0.02 / 3)
    assert m.inverter_excess_pu.count == 4  # defined without a power flow
    assert m.inverter_excess_pu.max == 0.5
    assert m.control_bound_excess_pu.max == math.inf
    assert m.objective_gap_abs.count == 3
    assert (m.objective_gap_abs.min, m.objective_gap_abs.max) == (-3.0, 1.0)  # signed
    assert m.objective_gap_abs.mean == pytest.approx(-2.0 / 3)
    assert m.objective_gap_rel.min == -0.03  # an infeasible dispatch undercutting the label
    assert m.feasible_objective_gap_rel.count == 1
    assert m.feasible_objective_gap_rel.max == 0.01
    assert m.p_mae_w.count == 4
    assert m.p_mae_w.max == 10.0
    assert (m.p_rmse_w.min, m.p_rmse_w.p50, m.p_rmse_w.mean) == (0.0, 0.0, 2.5)
    data = json.loads(json.dumps(m.to_dict()))
    assert data["feasibility_rate"] == 0.25
    assert data["voltage_excess_pu"]["count"] == 3
    assert m.p_rel_l1.count == 4
    assert m.p_rel_l1.max == 0.1
    # a non-finite prediction: dispatch errors NaN, not dropped; p_rel_l1 over the defined ones
    nan_dispatch = DispatchError(nan, nan, nan, nan, nan, nan, nan)
    m = aggregate_opf([*evaluations, evaluation(feasible=False, dispatch=nan_dispatch)])
    assert m.p_mae_w.count == 5
    assert math.isnan(m.p_mae_w.mean)
    assert math.isnan(m.p_mae_w.max)
    assert m.p_rel_l1.count == 4
    empty = aggregate_opf([])
    assert empty.n_scenarios == 0
    assert math.isnan(empty.convergence_rate)
    assert empty.p_max_w.count == 0


def test_value_summary_keeps_the_sign() -> None:
    s = ValueSummary.of(np.array([-3.0, 1.0, 0.0, 2.0]))
    assert s.count == 4
    assert (s.mean, s.min, s.max) == (0.0, -3.0, 2.0)
    assert (s.p05, s.p50, s.p95, s.p99) == (-3.0, 0.0, 2.0, 2.0)  # values of the sample
    assert ValueSummary.of(np.arange(1, 101)).p05 == 5.0
    empty = ValueSummary.of(np.zeros(0))
    assert empty.count == 0
    assert all(math.isnan(getattr(empty, k)) for k in ("mean", "min", "p05", "p50", "max"))
    with_nan = ValueSummary.of(np.array([1.0, math.nan]))
    assert with_nan.count == 2
    assert all(math.isnan(getattr(with_nan, k)) for k in ("mean", "min", "p50", "p99", "max"))
    unbounded = ValueSummary.of(np.array([-np.inf, np.inf]))  # no warning
    assert (unbounded.min, unbounded.max) == (-np.inf, np.inf)
    assert math.isnan(unbounded.mean)


def test_the_verification_imports_no_casadi() -> None:
    code = (
        "import sys, gridfm_datakit_distr.opf.verify, gridfm_datakit_distr.evaluation.opf\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('casadi', 'juliacall')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------------------ OpenDSS, no CasADi


@dataclass
class Feeder:
    prepared: PreparedNetwork
    source: Source

    @property
    def model(self) -> ElectricalModel:
        return self.prepared.model

    def voltages(self) -> np.ndarray:
        ctx = self.prepared.ctx
        return ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in self.model.nodes)]

    def outputs(self, names: tuple[str, ...]) -> list[tuple[float, float]]:
        api = self.prepared.ctx.api
        out = []
        for name in names:
            api.Generators.Name(name.split(".", 1)[1])
            out.append((float(api.Generators.kW()), float(api.Generators.kvar())))
        return out

    def solve_with(self, names: tuple[str, ...], d: OPFDispatch) -> np.ndarray:
        """The voltages (V) at dispatch ``d``, then the outputs before back."""
        ctx = self.prepared.ctx
        before = self.outputs(names)
        try:
            for name, p, q in zip(names, d.p_w.tolist(), d.q_var.tolist(), strict=True):
                ctx.command(f"Edit {name} kW={p / 1e3!r} kvar={q / 1e3!r}")
            ctx.command("Set ControlMode=OFF")
            ctx.command("Set Mode=Snap")
            assert ctx.solve().converged
            return self.voltages()
        finally:
            for name, (kw, kvar) in zip(names, before, strict=True):
                ctx.command(f"Edit {name} kW={kw!r} kvar={kvar!r}")


def feeder(root: Path, circuit: dict[str, str]) -> Feeder:
    write_circuit(root / "src", circuit)
    prepared = prepare_network(Network(id="t/x", source="src", master="master.dss"), root=root)
    return Feeder(prepared, read_source(prepared.ctx, prepared.model))


@pytest.fixture(scope="module")
def lv(tmp_path_factory: pytest.TempPathFactory) -> Feeder:
    """Four-wire feeder, two PV units at its far end (``Generator.pv_h2``, ``pv_h3``)."""
    return feeder(tmp_path_factory.mktemp("opf_eval_lv"), OPF_FEEDER)


@pytest.fixture(scope="module")
def devices(tmp_path_factory: pytest.TempPathFactory) -> Feeder:
    """MV feeder, a 250 kVA transformer, a four-wire LV feeder with three PV units."""
    return feeder(tmp_path_factory.mktemp("opf_eval_devices"), OPF_DEVICES)


PV = ("Generator.pv_h2", "Generator.pv_h3")


def lv_spec(**overrides: Any) -> OPFScenarioSpec:
    """The feeder's spec with a placeholder label (zero dispatch, objective 0)."""
    n = len(PV)
    fields: dict[str, Any] = {
        "pv_names": PV,
        "dg_names": (),
        "pv_p_avail_w": np.full(n, PV_KW * 1e3),
        "pv_s_rated_va": np.full(n, PV_KW * 1e3),
        "pv_q_max_var": np.full(n, PV_KW * 1e3),
        "dg_p_max_w": ZERO,
        "source_c1": 1.0,
        "source_c2": 0.0,
        "der_c1": np.zeros(n),
        "der_c2": np.zeros(n),
        "source_v_pu": 1.0,
        "vmin_pu": VMIN_PU,
        "vmax_pu": VMAX_PU,
        "label_objective": 0.0,
        "label_dispatch": OPFDispatch(pv_p_w=np.zeros(n), pv_q_var=np.zeros(n)),
    }
    fields.update(overrides)
    return OPFScenarioSpec(**fields)


def rated(model: ElectricalModel, name: str, **rating: float) -> ElectricalModel:
    """``model`` with these ratings of element ``name``; a transformer's ``rating_va`` scales
    its windings' ratings with it."""

    def scaled(e: Element, x: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if x is None or "rating_va" not in rating or not e.rating_va:
            return x
        return tuple(r * rating["rating_va"] / e.rating_va for r in x)

    elements = [
        replace(e, **rating, winding_rating_va=scaled(e, e.winding_rating_va),
                winding_rating_a=scaled(e, e.winding_rating_a)) if e.name == name else e
        for e in model.elements
    ]  # fmt: skip
    return ElectricalModel(model.network_id, model.variant_id, model.nodes, elements)


def voltage_excess(model: ElectricalModel, v: np.ndarray) -> float:
    pairs, lo, hi = vpn_bounds(model, VMIN_PU, VMAX_PU)
    to = np.where(pairs[:, 1] == GROUND, 0.0, v[np.maximum(pairs[:, 1], 0)])
    vpn = np.abs(v[pairs[:, 0]] - to)
    return max(float(np.max(np.maximum(vpn - hi, lo - vpn) / pair_nominal_v(model, pairs))), 0.0)


def test_a_line_above_its_ampacity(lv: Feeder) -> None:
    low = OPFDispatch(pv_p_w=np.full(2, 2e3), pv_q_var=np.zeros(2))
    v = lv.solve_with(PV, low)
    line = next(e for e in lv.model.elements if e.name == "Line.l2")
    amps = line_loading(replace(line, rating_a=1.0), v)  # the largest conductor current (A)
    model = rated(lv.model, "Line.l2", rating_a=amps / 1.25)
    e = evaluate_opf_dispatch(lv.prepared.ctx, model, lv.source, lv_spec(), low)
    assert e.converged
    assert e.setpoints_ok
    assert not e.feasible
    assert e.line_excess_pu == pytest.approx(0.25, rel=1e-9)
    assert e.transformer_excess_pu == 0.0
    assert e.voltage_excess_pu == 0.0
    fine = evaluate_opf_dispatch(lv.prepared.ctx, lv.model, lv.source, lv_spec(), low)
    assert fine.feasible
    assert fine.line_excess_pu == 0.0


def test_a_transformer_above_its_rating(devices: Feeder) -> None:
    names = ("Generator.pv_delta3", "Generator.pv_house", "Generator.pv_wye3")
    model = devices.model
    pv = [e.name for e in model.elements if e.name.lower().startswith("generator.pv_")]
    assert sorted(pv) == list(names)
    outputs = devices.outputs(names)
    d = OPFDispatch(
        pv_p_w=arr(*(1e3 * kw for kw, _ in outputs)), pv_q_var=arr(*(1e3 * kv for _, kv in outputs))
    )
    v = devices.solve_with(names, d)
    t = next(e for e in model.elements if e.name == "Transformer.t")
    assert t.rating_va == 250e3
    loading = transformer_loading(t, v)
    small = rated(model, "Transformer.t", rating_va=250e3 * loading / 1.5)  # 1.5 of it
    n = len(names)
    spec = replace(
        lv_spec(), pv_names=names, pv_p_avail_w=np.full(n, 20e3), pv_s_rated_va=np.full(n, 20e3),
        pv_q_max_var=np.full(n, 20e3), der_c1=np.zeros(n), der_c2=np.zeros(n),
        label_dispatch=OPFDispatch(pv_p_w=np.zeros(n), pv_q_var=np.zeros(n)),
    )  # fmt: skip
    e = evaluate_opf_dispatch(devices.prepared.ctx, small, devices.source, spec, d)
    assert e.converged
    assert not e.feasible
    assert e.transformer_excess_pu == pytest.approx(0.5, rel=1e-9)
    assert e.voltage_excess_pu == pytest.approx(voltage_excess(model, v), abs=1e-12)
    ok = evaluate_opf_dispatch(devices.prepared.ctx, model, devices.source, spec, d)
    assert ok.transformer_excess_pu == 0.0
    assert ok.objective_pred == pytest.approx(source_active_power(devices.source, v, 1.0))


def test_inverter_and_control_bounds_after_the_power_flow(lv: Feeder) -> None:
    spec = lv_spec(pv_p_avail_w=arr(2e3, 2e3), pv_s_rated_va=arr(2.5e3, 0.0))
    d = OPFDispatch(
        pv_p_w=arr(3e3, 0.0), pv_q_var=arr(0.0, 0.0)
    )  # 3 kW on a 2.5 kVA unit, 2 kW available
    e = evaluate_opf_dispatch(lv.prepared.ctx, lv.model, lv.source, spec, d)
    assert e.converged
    assert not e.feasible
    assert e.inverter_excess_pu == pytest.approx(0.2)
    assert e.control_bound_excess_pu == pytest.approx(1e3 / 2.5e3)
    zero_rated = OPFDispatch(
        pv_p_w=arr(1e3, 0.0), pv_q_var=arr(0.0, 1.0)
    )  # 1 var on the unit rated 0 VA
    e = evaluate_opf_dispatch(lv.prepared.ctx, lv.model, lv.source, spec, zero_rated)
    assert e.inverter_excess_pu == math.inf
    assert e.control_bound_excess_pu == 0.0  # |q| within its 30 kvar limit: the circle fails
    assert not e.feasible
    no_q = replace(spec, pv_q_max_var=arr(30e3, 0.0))
    e = evaluate_opf_dispatch(lv.prepared.ctx, lv.model, lv.source, no_q, zero_rated)
    assert e.control_bound_excess_pu == math.inf  # and now the box (scale: the 0 VA rating)


def test_the_outputs_come_back_also_without_convergence(lv: Feeder) -> None:
    ctx = lv.prepared.ctx
    before = lv.outputs(PV)
    ctx.command("Set Mode=Snap")
    assert ctx.solve().converged
    v_before = lv.voltages()
    d = OPFDispatch(pv_p_w=arr(25e3, 25e3), pv_q_var=arr(1e3, -1e3))
    e = evaluate_opf_dispatch(ctx, lv.model, lv.source, lv_spec(), d)
    assert e.converged
    assert lv.outputs(PV) == before
    iterations = int(ctx.api.Solution.MaxIterations())
    ctx.command("Set MaxIterations=1")
    try:
        failed = evaluate_opf_dispatch(ctx, lv.model, lv.source, lv_spec(), d)
    finally:
        ctx.command(f"Set MaxIterations={iterations}")
    assert not failed.converged
    assert not failed.setpoints_ok
    assert not failed.feasible
    undefined = ("voltage_excess_pu", "transformer_excess_pu", "line_excess_pu",
                 "objective_pred", "objective_gap_abs", "objective_gap_rel")  # fmt: skip
    assert all(math.isnan(getattr(failed, name)) for name in undefined)
    assert failed.inverter_excess_pu == 0.0
    assert failed.dispatch.p_max_w == 25e3
    assert lv.outputs(PV) == before
    ctx.command("Set Mode=Snap")
    assert ctx.solve().converged
    np.testing.assert_allclose(lv.voltages(), v_before, rtol=0, atol=1e-9)


def test_the_outputs_come_back_also_on_an_error(
    lv: Feeder, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = lv.prepared.ctx
    before = lv.outputs(PV)

    def broken() -> None:
        raise RuntimeError("engine failure")

    monkeypatch.setattr(ctx, "solve", broken)
    d = OPFDispatch(pv_p_w=arr(25e3, 25e3), pv_q_var=arr(1e3, -1e3))
    with pytest.raises(RuntimeError, match="engine failure"):
        evaluate_opf_dispatch(ctx, lv.model, lv.source, lv_spec(), d)
    assert lv.outputs(PV) == before


def test_dispatches_of_the_wrong_size_are_refused(lv: Feeder) -> None:
    ctx = lv.prepared.ctx
    with pytest.raises(ValueError, match=r"predicted\.pv_p_w"):
        evaluate_opf_dispatch(
            ctx, lv.model, lv.source, lv_spec(), OPFDispatch(pv_p_w=arr(1.0), pv_q_var=arr(0.0))
        )
    extra_dg = OPFDispatch(
        pv_p_w=arr(1.0, 1.0), pv_q_var=arr(0.0, 0.0), dg_p_w=arr(1.0), dg_q_var=arr(0.0)
    )
    with pytest.raises(ValueError, match=r"predicted\.dg_p_w"):
        evaluate_opf_dispatch(ctx, lv.model, lv.source, lv_spec(), extra_dg)
    fine = OPFDispatch(pv_p_w=arr(1.0, 1.0), pv_q_var=arr(0.0, 0.0))
    with pytest.raises(ValueError, match=r"spec\.der_c1"):
        evaluate_opf_dispatch(ctx, lv.model, lv.source, lv_spec(der_c1=np.zeros(3)), fine)


# ----------------------------------------------------------------- against an OPF label (CasADi)


@dataclass
class Labelled:
    spec: OPFScenarioSpec
    uncontrolled: OPFDispatch


@pytest.fixture(scope="module")
def labelled(lv: Feeder) -> Labelled:
    """The OPF label of the feeder with 30 kW available on each PV unit."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.opf.problem import OPFProblem, economic

    problem = OPFProblem(lv.model, lv.source, VMIN_PU, VMAX_PU)
    assert problem.pv_names == PV
    customers = customers_of(lv.prepared)
    available = np.full(2, PV_KW * 1e3)
    result = problem.solve(
        source_v_pu=1.0,
        load_p_w=[c.p_w for c in customers],
        load_q_var=[c.q_var for c in customers],
        pv_p_avail_w=available,
        pv_s_rated_va=available,
        costs=economic(2),
    )
    assert result.solved
    spec = lv_spec(
        label_objective=result.objective,
        label_dispatch=OPFDispatch(pv_p_w=result.pv_p_w, pv_q_var=result.pv_q_var),
    )
    return Labelled(spec, OPFDispatch(pv_p_w=available, pv_q_var=np.zeros(2)))


def test_the_label_is_feasible_at_its_objective(lv: Feeder, labelled: Labelled) -> None:
    spec = labelled.spec
    e = evaluate_opf_dispatch(lv.prepared.ctx, lv.model, lv.source, spec, spec.label_dispatch)
    assert e.converged
    assert e.setpoints_ok
    assert e.feasible
    for x in (e.voltage_excess_pu, e.transformer_excess_pu, e.line_excess_pu,
              e.inverter_excess_pu, e.control_bound_excess_pu):  # fmt: skip
        assert x <= 1e-6
    assert abs(e.objective_gap_rel) <= 1e-6
    assert e.dispatch == DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert np.sum(spec.label_dispatch.pv_p_w) < 2 * PV_KW * 1e3 - 1.0  # curtailed: a real test


def test_the_uncontrolled_dispatch_is_infeasible(lv: Feeder, labelled: Labelled) -> None:
    spec, d = labelled.spec, labelled.uncontrolled
    v = lv.solve_with(PV, d)
    e = evaluate_opf_dispatch(lv.prepared.ctx, lv.model, lv.source, spec, d)
    assert e.converged
    assert not e.feasible
    expected = voltage_excess(lv.model, v)
    assert expected > 1e-3
    assert e.voltage_excess_pu == pytest.approx(expected, rel=1e-9)
    assert e.objective_pred == pytest.approx(source_active_power(lv.source, v, 1.0), rel=1e-12)
    assert e.objective_gap_abs == pytest.approx(e.objective_pred - spec.label_objective)
    assert e.objective_gap_abs < 0  # more PV, less import: cheaper than the label, infeasible
    assert e.objective_gap_rel == pytest.approx(e.objective_gap_abs / abs(spec.label_objective))
    assert e.dispatch.p_max_w > 0
    metrics = aggregate_opf(
        [e, evaluate_opf_dispatch(lv.prepared.ctx, lv.model, lv.source, spec, spec.label_dispatch)]
    )
    assert metrics.feasibility_rate == 0.5
    assert metrics.feasible_objective_gap_rel.count == 1


def test_the_specs_of_a_dataset_evaluate_its_labels(tmp_path: Path) -> None:
    """``OPFScenarioSpec.from_dataset`` reads each scenario's OPF from the stored tables: replayed
    in the scenario's context, its label is feasible at its objective, with no dispatch error."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.io.reader import DatasetReader
    from gridfm_datakit_distr.model.ids import split_scenario_id
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES, SOLVED
    from gridfm_datakit_distr.solve import executor
    from tests.circuits import opf_catalog
    from tests.test_opf_labels import config

    catalog, out = opf_catalog(tmp_path), tmp_path / "out"
    cfg = config(**{"networks.include": ["t/lv"]})
    executor.generate(cfg, out, catalog=catalog, root=tmp_path)
    reader = DatasetReader(out)
    ids = reader.meta.column("scenario_id").to_pylist()
    rows = reader.rows("opf/opf_meta", ids, ["scenario_id", "opf_status"]).to_pylist()
    assert SOLVED in {r["opf_status"] for r in rows}  # solved labels, not only fixed ones
    labelled = sorted(r["scenario_id"] for r in rows if r["opf_status"] in LABEL_STATUSES)
    specs = OPFScenarioSpec.from_dataset(reader, labelled)
    with pytest.raises(ValueError, match="no OPF label"):
        OPFScenarioSpec.from_dataset(reader, [max(ids) + 1])
    (job,) = executor.jobs_of(cfg, catalog)
    try:
        runner = executor._slot(job, 0, cfg, tmp_path, "").runner
        assert runner is not None
        source = read_source(runner.ctx, runner.model)
        for sc in reader.scenarios(labelled):
            o = runner.run(split_scenario_id(sc.scenario_id)[2])  # its context holds the scenario
            assert o.state_id == sc.state_id
            spec = specs[sc.scenario_id]
            # the stored source voltage (float32), as in a replay from the dataset: with the drawn
            # one the source's power differs by ~1 W (a stiff source amplifies the rounding)
            runner.ctx.api.Vsources.First()
            runner.ctx.api.Vsources.PU(spec.source_v_pu)
            assert spec.source_v_pu == pytest.approx(o.source_v_pu, rel=1e-7)
            assert spec.pv_names == runner.der_generators  # PV only on this feeder
            assert spec.s_base_va is None
            label = spec.label_dispatch
            e = evaluate_opf_dispatch(runner.ctx, reader.state_model(sc), source, spec, label)
            assert e.feasible
            assert e.dispatch == DispatchError(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            assert abs(e.objective_gap_rel) <= 1e-6, e.objective_gap_abs
    finally:
        executor._init_worker(None)


# ------------------------------------------- from the stored tables, against OpenDSS (CasADi)


@dataclass
class Stored:
    name: str
    root: Path
    out: Path
    config: Any
    catalog: Any
    labelled: list[int]
    """The scenarios with an OPF label."""


STORED: dict[str, dict[str, Any]] = {
    # PV with a drawn reactive power, storage, DG with a drawn availability, unbalanced source
    "dg": {
        "networks": {"include": ["t/dg"]},
        "variants": {"n_variants": 1},
        "pv": {"penetration": 0.8, "reactive": {"mode": "uniform"}},
        "storage": {"share": 0.5},
        "dg": {"availability": {"distribution": "choice", "values": [0.0, 0.5, 1.0],
                                "weights": [0.3, 0.3, 0.4]}},
        "scenarios": {
            "n_scenarios_per_variant": 6,
            "source_unbalance": {"distribution": "uniform", "low": 0.0, "high": 0.02},
        },
        "opf": {"costs": {"preset": "sampled"}},
        "settings": {"seed": 5, "num_processes": 1},
    },
    # regulators: the model at each scenario's network state
    "reg": {
        "networks": {"include": ["t/reg"]},
        "variants": {"n_variants": 2},
        "pv": {"penetration": 0.5},
        "scenarios": {"n_scenarios_per_variant": 5, "controls": {"tap_jitter_steps": 1}},
        "opf": {},
        "settings": {"seed": 11, "chunk_size": 2, "num_processes": 1},
    },
}  # fmt: skip


@pytest.fixture(scope="module", params=sorted(STORED))
def stored(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Stored:
    """A generated dataset with OPF labels."""
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.config.schema import GenerationConfig
    from gridfm_datakit_distr.io.reader import DatasetReader
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES
    from gridfm_datakit_distr.solve.executor import generate
    from tests.circuits import dg_catalog
    from tests.test_executor import catalog as executor_catalog

    name = request.param
    root = tmp_path_factory.mktemp(f"opf_eval_{name}")
    cfg = GenerationConfig.model_validate({"dataset_name": "d", **STORED[name]})
    catalog = dg_catalog(root) if name == "dg" else executor_catalog(root)
    out = root / "out"
    generate(cfg, out, catalog=catalog, root=root)
    reader = DatasetReader(out)
    ids = reader.meta.column("scenario_id").to_pylist()
    rows = reader.rows("opf/opf_meta", ids, ["scenario_id", "opf_status"]).to_pylist()
    labelled = sorted(r["scenario_id"] for r in rows if r["opf_status"] in LABEL_STATUSES)
    assert labelled
    return Stored(name, root, out, cfg, catalog, labelled)


def beyond(spec: OPFScenarioSpec, scale: float) -> OPFDispatch:
    """PV units at ``scale`` times their rating and generators at ``scale`` times their capacity
    (1 kW if out of service), storage at its set-point, no reactive power."""
    n_pv, n_dg = len(spec.pv_names), len(spec.dg_names)
    dg = np.where(spec.dg_p_max_w > 0, spec.dg_p_max_w, 1e3)
    return OPFDispatch(
        pv_p_w=scale * spec.pv_s_rated_va,
        pv_q_var=np.zeros(n_pv),
        dg_p_w=scale * dg,
        dg_q_var=np.zeros(n_dg),
        bess_p_w=spec.bess_p_w,
        bess_q_var=np.zeros(len(spec.bess_names)),
    )


UNDEFINED = ("voltage_excess_pu", "transformer_excess_pu", "line_excess_pu", "objective_pred",
             "objective_gap_abs", "objective_gap_rel")  # fmt: skip
"""NaN without a power flow."""


def test_the_stored_tables_evaluate_as_opendss_does(stored: Stored) -> None:
    """``evaluate_opf_scenario`` on the stored tables gives what ``evaluate_opf_dispatch`` gives
    in OpenDSS, the scenario replayed in its context at the stored source voltage: on the label
    (feasible), on a dispatch beyond every rating (violations) and on one drawing 1e4 times the
    ratings (no power flow)."""
    from gridfm_datakit_distr.evaluation import evaluate_opf_scenario
    from gridfm_datakit_distr.io.reader import DatasetReader
    from gridfm_datakit_distr.model.ids import split_scenario_id
    from gridfm_datakit_distr.solve import executor

    reader = DatasetReader(stored.out)
    specs = OPFScenarioSpec.from_dataset(reader, stored.labelled)
    (job,) = executor.jobs_of(stored.config, stored.catalog)
    dg = reader.manifest.networks[0].get("dg") or {}  # P^max, from the generation's preflight
    job = replace(job, dg_kw=dg["p_max_w"] / 1e3 if dg.get("p_max_w") else None)
    pairs: list[tuple[str, OPFScenarioEvaluation, OPFScenarioEvaluation, bool]] = []
    try:
        for sc in reader.scenarios(stored.labelled):
            _, k, s = split_scenario_id(sc.scenario_id)
            runner = executor._slot(job, k, stored.config, stored.root, "").runner
            assert runner is not None
            assert runner.run(s).state_id == sc.state_id  # its context holds the scenario
            spec = specs[sc.scenario_id]
            runner.ctx.api.Vsources.First()  # the stored (float32) source voltage
            runner.ctx.api.Vsources.PU(spec.source_v_pu)
            source = read_source(runner.ctx, runner.model)
            model = reader.state_model(sc)
            if stored.name == "reg":  # the variant's model lacks the regulators' Yprims
                with pytest.raises(ValueError, match="no Yprim"):
                    evaluate_opf_scenario(sc, spec, spec.label_dispatch)
            cases = {"label": spec.label_dispatch, "beyond": beyond(spec, 1.5),
                     "diverging": beyond(spec, -1e4)}  # fmt: skip
            for case, d in cases.items():
                free = evaluate_opf_scenario(sc, spec, d, model_at_state=model)
                ref = evaluate_opf_dispatch(runner.ctx, model, source, spec, d)
                pairs.append((case, free, ref, bool(np.any(spec.dg_s_rated_va == 0))))
    finally:
        executor._init_worker(None)
    assert len(pairs) == 3 * len(stored.labelled)
    for case, free, ref, off in pairs:
        assert (free.converged, free.feasible) == (ref.converged, ref.feasible), case
        assert free.setpoints_ok == free.converged  # constant power: at its set-points
        assert free.inverter_excess_pu == ref.inverter_excess_pu
        assert free.control_bound_excess_pu == ref.control_bound_excess_pu
        # p_rel_l1 may be NaN: from Python 3.13 a dataclass's == compares field by field,
        # without the identity check of a tuple comparison, so NaN != NaN
        assert asdict(free.dispatch) == pytest.approx(
            asdict(ref.dispatch), rel=0, abs=0, nan_ok=True
        )
        if case == "diverging":
            assert not free.converged
            assert all(math.isnan(getattr(free, name)) for name in UNDEFINED)
            # a generator out of service has a circle of radius 0: 1 kW is infinitely beyond it
            expected = math.inf if off else pytest.approx(1e4 - 1)
            assert free.inverter_excess_pu == expected
            continue
        assert free.converged
        assert free.feasible == (case == "label")
        for name in ("voltage_excess_pu", "transformer_excess_pu", "line_excess_pu"):
            assert abs(getattr(free, name) - getattr(ref, name)) < 1e-6, (case, name)
        assert free.objective_pred == pytest.approx(ref.objective_pred, rel=1e-5)
        assert abs(free.objective_gap_rel - ref.objective_gap_rel) < 1e-5
    if stored.name == "dg":  # PV and DG beyond their ratings raise the voltages there
        assert all(f.voltage_excess_pu > 1e-2 for case, f, _, _ in pairs if case == "beyond")


def test_a_stored_scenario_refuses_what_it_cannot_evaluate(stored: Stored) -> None:
    from gridfm_datakit_distr.evaluation import evaluate_opf_scenario
    from gridfm_datakit_distr.io.reader import DatasetReader

    reader = DatasetReader(stored.out)
    sid = stored.labelled[0]
    spec = OPFScenarioSpec.from_dataset(reader, [sid])[sid]
    (sc,) = reader.scenarios([sid])
    model, label = reader.state_model(sc), spec.label_dispatch
    assert evaluate_opf_scenario(sc, spec, label, model_at_state=model).feasible
    unknown = replace(spec, pv_names=("Generator.nowhere", *spec.pv_names[1:]))
    with pytest.raises(ValueError, match="not a load or generator"):
        evaluate_opf_scenario(sc, unknown, label, model_at_state=model)
    with pytest.raises(ValueError, match="source differs"):
        evaluate_opf_scenario(sc, replace(spec, source_v_pu=spec.source_v_pu + 1e-3), label,
                              model_at_state=model)  # fmt: skip
    with pytest.raises(ValueError, match="no state"):
        evaluate_opf_scenario(replace(sc, y_state=None), spec, label, model_at_state=model)
    short = replace(label, pv_p_w=label.pv_p_w[1:])
    with pytest.raises(ValueError, match=r"predicted\.pv_p_w"):
        evaluate_opf_scenario(sc, spec, short, model_at_state=model)


def test_a_stored_scenario_evaluates_without_engine_or_casadi(stored: Stored) -> None:
    """The labels evaluate from the tables alone: importing OpenDSS or CasADi would fail."""
    code = (
        "import sys\n"
        "for name in ('casadi', 'opendssdirect', 'dss'):\n"
        "    sys.modules[name] = None  # an import of it raises\n"
        "from pathlib import Path\n"
        "from gridfm_datakit_distr.evaluation import OPFScenarioSpec, evaluate_opf_scenario\n"
        "from gridfm_datakit_distr.io.reader import DatasetReader\n"
        "reader = DatasetReader(Path(sys.argv[1]))\n"
        "ids = [int(x) for x in sys.argv[2:]]\n"
        "specs = OPFScenarioSpec.from_dataset(reader, ids)\n"
        "for sc in reader.scenarios(ids):\n"
        "    spec, model = specs[sc.scenario_id], reader.state_model(sc)\n"
        "    e = evaluate_opf_scenario(sc, spec, spec.label_dispatch, model_at_state=model)\n"
        "    assert e.feasible, e\n"
        "bad = [m for m in sys.modules if m.startswith('gridfm_datakit_distr.engine')]\n"
        "assert not bad, bad\n"
    )
    args = [str(stored.out), *map(str, stored.labelled)]
    done = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                          check=False)  # fmt: skip
    assert done.returncode == 0, done.stderr


def test_a_unit_of_scale_zero_is_labelled_exactly_zero(stored: Stored) -> None:
    """Why a dataset's labels evaluate without the NLP's power base (``s_base_va`` None, which the
    dataset does not store): a generator out of service is fixed with equal bounds, which Ipopt
    takes out of the problem, so its label is exactly 0, not the round-off of a free variable."""
    from gridfm_datakit_distr.io.reader import DatasetReader

    reader = DatasetReader(stored.out)
    specs = OPFScenarioSpec.from_dataset(reader, stored.labelled)
    off = [
        (s.label_dispatch.p_w[k], s.label_dispatch.q_var[k])
        for s in specs.values()
        # the order of p_w: PV, wind, storage (never of scale 0), generators
        for k in np.flatnonzero(
            np.r_[s.inverter_s_rated_va, np.ones(len(s.bess_names)), s.dg_p_max_w] == 0
        )
    ]
    assert all(p == 0.0 and q == 0.0 for p, q in off)
    if stored.name == "dg":  # availability 0 drawn for some
        assert off


# -------------------------------------------- the shared constraint core and its caches (4.3)


def test_the_coil_model_arrays_are_read_only(devices: Feeder) -> None:
    """The arrays :func:`_coil_model` caches, and the :class:`ThermalRows` fitted on them, are
    read-only: no caller can mutate what the bounded caches hand out, and the rows are fitted
    once per element object."""
    from gridfm_datakit_distr.opf import support

    xf = next(e for e in devices.model.elements if e.name == "Transformer.t")
    assert xf.yprim is not None
    assert xf.rating_va
    currents, coil_v, delta = support._coil_model(
        xf.yprim.tobytes(), xf.yprim.shape[0], xf.n_conductors
    )
    for arr in (currents, coil_v, delta):
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[0] = 0
    rows = support.thermal_rows(xf)
    assert support.thermal_rows(xf) is rows  # fitted once per element object, then cached
    for arr in (rows.current, rows.voltage, rows.rating_a, rows.share_va, rows.is_coil):
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[0] = 0


def test_the_bounds_prebuild_the_thermal_rows_of_their_state(devices: Feeder) -> None:
    """``build_bounds`` pre-builds the rated transformers' and lines' thermal data from
    :func:`model_constraints`, cached per model object and limits: the records align with the
    names, share the cached :class:`ThermalRows`, and score exactly what
    :func:`transformer_loading` and :func:`line_loading` score."""
    from gridfm_datakit_distr.opf.support import (
        build_bounds,
        model_constraints,
        rated_lines,
        rated_transformers,
        thermal_rows,
        transformer_thermal,
    )

    model = rated(devices.model, "Line.mv", rating_a=100.0)  # a rated line, too
    bounds = build_bounds(model, VMIN_PU, VMAX_PU, 1e6)
    assert bounds.built_from is model
    transformers, lines = rated_transformers(model), rated_lines(model)
    assert transformers
    assert lines
    assert bounds.transformer_names == tuple(e.name for e in transformers)
    assert bounds.line_names == tuple(e.name for e in lines)
    for record, e in zip(bounds.transformers, transformers, strict=True):
        assert record.name == e.name
        assert record.rows is thermal_rows(e)  # the cached rows, not a refit
        assert record is transformer_thermal(e)
    for record, e in zip(bounds.lines, lines, strict=True):
        assert record.name == e.name
        assert record.rating_a == e.rating_a
    # the same pre-built data serves every bounds of the same model object and limits
    mc = model_constraints(model, VMIN_PU, VMAX_PU)
    assert model_constraints(model, VMIN_PU, VMAX_PU) is mc
    again = build_bounds(model, VMIN_PU, VMAX_PU, 1e6)
    assert again.pairs is bounds.pairs is mc.pairs
    assert all(a is b for a, b in zip(again.transformers, bounds.transformers, strict=True))
    assert all(a is b for a, b in zip(again.lines, bounds.lines, strict=True))
    for arr in (bounds.pairs, bounds.vpn_lo_v, bounds.vpn_hi_v, bounds.vpn_nominal_v):
        assert not arr.flags.writeable
    # and the records score what the element functions score
    v = devices.voltages()
    for record, e in zip(bounds.transformers, transformers, strict=True):
        assert record.loading(v, "current") == pytest.approx(transformer_loading(e, v, "current"))
        assert record.loading(v, "power") == pytest.approx(transformer_loading(e, v, "power"))
    for record, e in zip(bounds.lines, lines, strict=True):
        assert record.loading(v) == pytest.approx(line_loading(e, v))
