"""Official evaluation of multi-period AC-OPF plan predictions (``evaluation/plans.py``).

On the planned QSTS dataset of ``test_window_graph`` (two verified four-period windows of one
storage unit, charging then discharging, cyclic, at 20, 20, 120 and 120 EUR/MWh): the plan
scores itself without error and at its own money, the engine-free joint checks catch each broken
inter-temporal rule, the zero-action baseline is feasible and dearer, the split hygiene holds,
and in OpenDSS the plan's periods verify while a dispatch beyond the PV availability does not.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import (
    PlanPrediction,
    compare_plan_reports,
    evaluate_plan_opendss,
    evaluate_plan_predictions,
    evaluate_plans_zero_action_baseline,
    make_temporal_splits,
    zero_action_predictions,
)
from gridfm_datakit_distr.scenarios.storage import J_PER_KWH
from gridfm_datakit_distr.views.window_graph import PlannedWindowGraph, WindowGraphDataset
from tests.test_qsts_plans_generate import DEFAULT_PLANS, plan_config
from tests.test_qsts_storage_dataset import catalog

CUTOFFS = (47 * 900, 49 * 900)
"""Trajectory 0 (its window) trains, trajectory 1 tests."""


@dataclass(frozen=True)
class Planned:
    root: Path
    """Where the catalog's networks are."""
    out: Path
    config: GenerationConfig
    catalog: Any


@pytest.fixture(scope="module")
def planned(tmp_path_factory: pytest.TempPathFactory) -> Planned:
    pytest.importorskip("casadi")
    from gridfm_datakit_distr.solve.executor import generate

    root = tmp_path_factory.mktemp("eval_plans")
    cfg = GenerationConfig.model_validate(
        plan_config(start_indices=[40, 50], steps=4, plans=DEFAULT_PLANS)
    )
    cat = catalog(root)
    generate(cfg, root / "out", catalog=cat, root=root)
    return Planned(root, root / "out", cfg, cat)


def labels(out: Path, **kw: Any) -> list[PlanPrediction]:
    """Each window's plan as its prediction, source power and energy included."""
    return [
        PlanPrediction.from_window_graph(
            w, w.p_pu, w.q_pu, source_p_pu=w.source_p_pu, e_j=w.e_planned_j, **kw
        )
        for w in WindowGraphDataset(out)
    ]


def first_window(out: Path) -> PlannedWindowGraph:
    return WindowGraphDataset(out)[0]


def bess_col(w: PlannedWindowGraph) -> int:
    return w.unit_device.tolist().index(int(w.storage_device[0]))


def test_the_plan_scores_itself_without_error_and_at_its_money(planned: Planned) -> None:
    report = evaluate_plan_predictions(planned.out, labels(planned.out))
    assert report.n_windows == 2
    assert report.joint_feasibility_rate == 1.0
    assert np.isnan(report.stage_feasibility_rate)  # no OpenDSS here
    assert np.isnan(report.full_feasibility_rate)
    assert report.dispatch.p_w.max == report.dispatch.q_var.max == 0.0
    assert set(report.by_kind) == {"pv", "bess"}
    assert all(x <= 1e-9 for x in report.check_excesses.values())
    assert report.energy is not None
    assert report.energy.max_j == 0.0
    for s in report.by_window.values():
        assert s.first_failure is None
        assert s.stages is None
        assert s.source_p_mae_w == 0.0
        assert s.predicted_cost_eur == pytest.approx(s.label_cost_eur, rel=1e-12)
        assert s.label_replay_status == "ok"
    assert report.cost_gap_rel.count == 2
    assert abs(report.cost_gap_rel.max) <= 1e-12
    assert report.label_replay_status == {"ok": 2}
    json.dumps(report.to_dict())


def test_the_per_unit_helper_and_the_default_energy(planned: Planned) -> None:
    """Without predicted energy, charge and discharge, the checks rebuild them from the net
    powers: the plan's own energy within round-off; without a source power, no money."""
    w = first_window(planned.out)
    p = PlanPrediction.from_window_graph(w, w.p_pu, w.q_pu)
    s = w.graphs[0].static.s_base_va
    np.testing.assert_array_equal(p.p_w, w.p_pu * s)
    assert p.key == (w.run_id, w.network_id, w.variant_id, w.trajectory_id, w.window_id)
    score = evaluate_plan_predictions(planned.out, [p]).by_window[p.key]
    assert score.joint_feasible
    assert score.energy is not None
    assert score.energy.max_frac <= 1e-9
    assert np.isnan(score.predicted_cost_eur)
    assert np.isnan(score.source_p_mae_w)


def perturbed(w: PlannedWindowGraph, what: str) -> PlanPrediction:
    """The plan of ``w`` with one inter-temporal rule broken."""
    s, b = w.graphs[0].static.s_base_va, bess_col(w)
    p, q = w.p_pu * s, w.q_pu * s
    kw: dict[str, Any] = {}
    match what:
        case "rating":  # discharge at twice the inverter rating in the last period
            p[3, b] = 2 * w.s_rated_pu[3, b] * s
        case "direction":  # discharge in a charging period (prescribed modes)
            p[1, b] = 500.0
        case "terminal":  # idle in the discharging periods: the cyclic rule fails
            p[2:, b] = 0.0
        case "energy_bounds":  # discharge at ten times the rating: the store runs empty
            p[:, b] = 10 * w.p_max_pu[:, b] * s
        case "exclusive":  # charge and discharge at once, the net power unchanged
            kw = {"p_ch_w": np.maximum(-p[:, [b]], 0.0) + 100.0,
                  "p_dis_w": np.maximum(p[:, [b]], 0.0) + 100.0}  # fmt: skip
        case "energy":  # a stated energy that does not follow from the powers
            e = w.e_planned_j.copy()
            e[2, 0] += 0.5 * J_PER_KWH
            kw = {"e_j": e}
    return PlanPrediction(run_id=w.run_id, network_id=w.network_id, variant_id=w.variant_id,
                          trajectory_id=w.trajectory_id, window_id=w.window_id, p_w=p, q_var=q,
                          **kw)  # fmt: skip


@pytest.mark.parametrize(
    "what", ["rating", "direction", "terminal", "energy_bounds", "exclusive", "energy"]
)
def test_each_broken_rule_fails_its_joint_check(planned: Planned, what: str) -> None:
    w = first_window(planned.out)
    report = evaluate_plan_predictions(planned.out, [perturbed(w, what)])
    (score,) = report.by_window.values()
    assert not score.joint_feasible
    assert score.check_excesses[what] > 1e-6, score.check_excesses
    assert score.first_failure is not None
    assert report.joint_feasibility_rate == 0.0
    assert report.by_kind["bess"].p_w.max > 0.0 or what in ("exclusive", "energy")


def test_the_zero_action_baseline_is_feasible_and_a_comparison_pairs_windows(
    planned: Planned,
) -> None:
    floor = evaluate_plans_zero_action_baseline(planned.out)
    assert floor.joint_feasibility_rate == 1.0  # storage idle: the cyclic rule holds
    assert floor.by_kind["bess"].p_w.mae > 0.0  # the plan does move the storage
    assert np.isnan(floor.cost_gap_rel.mean)  # no source power predicted, no money
    exact = evaluate_plan_predictions(planned.out, labels(planned.out))
    c = compare_plan_reports(exact, floor)
    assert (c.n_windows, c.wins, c.ties, c.losses) == (2, 2, 0, 0)
    assert (c.both_feasible, c.candidate_only_feasible, c.baseline_only_feasible) == (2, 0, 0)
    json.dumps(c.to_dict())
    w = first_window(planned.out)
    broken = evaluate_plan_predictions(planned.out, [perturbed(w, "terminal")])
    with pytest.raises(ValueError, match="different windows"):
        compare_plan_reports(broken, floor)


def test_splits_select_windows_and_a_table_of_several_needs_a_name(planned: Planned) -> None:
    splits, _ = make_temporal_splits(planned.out, cutoffs_s=CUTOFFS)
    preds = labels(planned.out)
    test = evaluate_plan_predictions(planned.out, preds, splits=splits, split="test")
    assert [k[3] for k in test.by_window] == [1]  # trajectory 0's window ignored
    assert test.split == "test"
    with pytest.raises(ValueError, match=r"pass split="):
        evaluate_plan_predictions(planned.out, preds, splits=splits)
    with pytest.raises(ValueError, match="QSTS dataset"):
        evaluate_plan_predictions(planned.out, preds, split="test")
    with pytest.raises(ValueError, match="split must be one of"):
        evaluate_plan_predictions(planned.out, preds, splits=splits, split="holdout")
    with pytest.raises(ValueError, match="no prediction for windows"):
        evaluate_plan_predictions(planned.out, preds[:1], splits=splits, split="test")
    baseline = evaluate_plans_zero_action_baseline(planned.out, splits=splits, split="test")
    assert baseline.by_window.keys() == test.by_window.keys()


def test_bad_predictions_are_refused(planned: Planned, tmp_path: Path) -> None:
    preds = labels(planned.out)
    with pytest.raises(ValueError, match="repeated window"):
        evaluate_plan_predictions(planned.out, [*preds, preds[0]])
    with pytest.raises(ValueError, match="p_w has shape"):
        evaluate_plan_predictions(planned.out, [replace(preds[0], p_w=preds[0].p_w[:2])])
    with pytest.raises(ValueError, match="e_j has shape"):
        evaluate_plan_predictions(planned.out, [replace(preds[0], e_j=np.zeros((4, 1)))])
    other = replace(preds[0], run_id="nope")
    with pytest.raises(ValueError, match="no planned window"):
        evaluate_plan_predictions(planned.out, [other])
    # a run the manifest does not declare: its efficiencies are unknown, its rules unbuildable
    root = tmp_path / "copy"
    shutil.copytree(planned.out, root)
    for part in (root / "plans").glob("*/*.parquet"):
        t = pq.read_table(part)
        i = t.schema.get_field_index("run_id")
        pq.write_table(t.set_column(i, t.schema.field(i), [["ext"] * t.num_rows]), part)
    ext = [replace(p, run_id="ext") for p in preds]
    with pytest.raises(ValueError, match="storage efficiencies"):
        evaluate_plan_predictions(root, ext)


# ------------------------------------------------------------ in OpenDSS (engine, CasADi)


@pytest.fixture
def hold_of(planned: Planned) -> Iterator[Any]:
    """Each window's periods held in the generation runner's label context, replayed from the
    same configuration (the path, its states and frames are deterministic)."""
    from gridfm_datakit_distr.solve import executor
    from gridfm_datakit_distr.solve.qsts_plan import window_periods

    (job,) = executor.jobs_of(planned.config, planned.catalog)
    slot = executor._slot(job, 0, planned.config, planned.root, "")
    runner, opf, planner = slot.qsts, slot.qsts_opf, slot.qsts_planner
    assert runner is not None
    assert opf is not None

    def hold(key: tuple[str, str, str, int, int]) -> Any:
        periods = window_periods(runner, opf, runner.run_path(key[3]), 0, 4)
        assert not isinstance(periods, str), periods
        return planner._hold(periods)

    try:
        yield hold
    finally:
        executor._init_worker(None)


def test_in_opendss_the_plan_verifies_at_its_money(planned: Planned, hold_of: Any) -> None:
    preds = [PlanPrediction.from_window_graph(w, w.p_pu, w.q_pu) for w in WindowGraphDataset(
        planned.out)]  # fmt: skip
    report = evaluate_plan_opendss(planned.out, preds, hold_of)
    assert report.full_feasibility_rate == report.stage_feasibility_rate == 1.0
    assert report.ac_excesses["voltage_excess_pu"] == 0.0
    assert report.ac_excesses["inverter_excess_pu"] <= 1e-6
    for s in report.by_window.values():
        assert s.stages is not None
        assert len(s.stages) == 4
        assert all(st.converged and st.setpoints_ok for st in s.stages)
        assert s.full_feasible is True
        # the AC source power of OpenDSS prices the plan at its stored money
        assert s.predicted_cost_eur == pytest.approx(s.label_cost_eur, rel=1e-6)
    json.dumps(report.to_dict())
    floor = evaluate_plan_opendss(planned.out, zero_action_predictions(WindowGraphDataset(
        planned.out)), hold_of)  # fmt: skip
    assert floor.full_feasibility_rate == 1.0
    assert floor.cost_gap_rel.min > 0.0  # idle storage forgoes the arbitrage: dearer


def test_in_opendss_a_dispatch_beyond_the_pv_availability_fails_its_stages(
    planned: Planned, hold_of: Any
) -> None:
    """Three times the planned PV output: beyond the PV unit's availability and rating in every
    period (an AC stage failure) while the storage schedule, and so every joint check, holds."""
    bad = []
    for w in WindowGraphDataset(planned.out):
        p = w.p_pu.copy()
        pv = [i for i in range(p.shape[1]) if i != bess_col(w)]
        p[:, pv] *= 3.0
        bad.append(PlanPrediction.from_window_graph(w, p, w.q_pu))
    report = evaluate_plan_opendss(planned.out, bad, hold_of)
    assert report.joint_feasibility_rate == 1.0
    assert report.stage_feasibility_rate == report.full_feasibility_rate == 0.0
    assert report.ac_excesses["inverter_excess_pu"] > 0.5
    assert report.ac_excesses["control_bound_excess_pu"] > 0.5
    for s in report.by_window.values():
        assert s.full_feasible is False
        assert s.stages is not None
        assert not any(st.feasible for st in s.stages)
