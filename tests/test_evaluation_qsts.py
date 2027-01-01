"""Official evaluation of QSTS trajectory rollouts (``evaluation/qsts.py``).

On the planned QSTS dataset of ``test_window_graph`` (two trajectories of four 900 s outputs, a
storage unit): the truth scores itself without error, the persistence baselines drift with the
horizon, a comparison pairs trajectories, events match within their tolerance, and the split and
key hygiene refuses what would leak or silently drop steps.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from gridfm_datakit_distr.evaluation import (
    QstsStepPrediction,
    QstsTrajectoryPrediction,
    compare_qsts_reports,
    evaluate_qsts,
    evaluate_qsts_persistence,
    make_temporal_splits,
    match_events,
)
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset
from tests.test_qsts_plans_generate import DEFAULT_PLANS
from tests.test_window_graph import generated

CUTOFFS = (47 * 900, 49 * 900)
"""Trajectory 0 trains, trajectory 1 tests."""


@pytest.fixture(scope="module")
def qsts_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generated(tmp_path_factory.mktemp("eval_qsts"), DEFAULT_PLANS)


def truth(root: Path, *, events: bool = True) -> list[QstsTrajectoryPrediction]:
    """Every trajectory's labelled steps predicted by their own labels."""
    reader = DatasetReader(root)
    meta = read_table(root / "scenarios" / "scenario_meta")
    meta = meta.filter(pc.is_valid(meta["trajectory_id"])).to_pylist()
    storage = read_table(root / "trajectories" / "storage").to_pylist()
    all_events = read_table(root / "trajectories" / "events").to_pylist()
    labelled = set(reader.labelled_ids("pf").tolist())
    v = {sc.scenario_id: sc.v for sc in reader.scenarios(sorted(labelled))}
    out = []
    for key in sorted({(r["network_id"], r["variant_id"], r["trajectory_id"]) for r in meta}):
        rows = [r for r in meta if (r["network_id"], r["variant_id"], r["trajectory_id"]) == key]
        steps = []
        for r in rows:
            if r["scenario_id"] not in labelled:
                continue
            e = {s["element_idx"]: s["e_after_j"] for s in storage
                 if (s["variant_id"], s["trajectory_id"], s["step_idx"])
                 == (key[1], key[2], r["step_idx"])}  # fmt: skip
            steps.append(QstsStepPrediction(
                step_idx=r["step_idx"], v_complex=v[r["scenario_id"]],
                energy_source_j=r["energy_source_j"], energy_losses_j=r["energy_losses_j"],
                storage_e_after_j=e,
            ))  # fmt: skip
        ev = [(float(x["engine_time_s"]), x["device"], x["reason"]) for x in all_events
              if (x["variant_id"], x["trajectory_id"]) == key[1:]]  # fmt: skip
        out.append(QstsTrajectoryPrediction(network_id=key[0], variant_id=key[1],
                                            trajectory_id=key[2], steps=steps,
                                            events=ev if events else None))  # fmt: skip
    return out


def test_the_truth_scores_itself_without_error(qsts_dataset: Path) -> None:
    report = evaluate_qsts(qsts_dataset, truth(qsts_dataset))
    assert report.n_trajectories == 2
    assert report.n_steps == 8
    assert report.overall.customer_vm_pu.mae == 0.0
    assert report.overall.all_v_complex_pu.max == 0.0
    assert report.macro_customer_vm_mae_pu == 0.0
    assert set(report.by_network) == {"t/q"}
    assert report.peak_v_excess_mae_pu == 0.0
    assert report.peak_loading_mae == 0.0
    for d in report.violation_duration.values():
        assert d.error_s == 0.0
        assert d.counts.fp == d.counts.fn == 0
    assert report.energy is not None
    assert report.energy.n == 8
    assert report.energy.source_mae_j == report.energy.losses_mae_j == 0.0
    assert report.storage is not None
    assert report.storage.n == 8  # one unit, eight steps
    assert report.storage.e_max_j == report.storage.soc_max == 0.0
    assert report.events is not None
    assert report.events.counts.fp == report.events.counts.fn == 0
    if report.events.counts.tp:
        assert report.events.timing_mae_s == 0.0
    assert [b.n_steps for b in report.by_horizon] == [2, 6, 0, 0, 0, 0]
    assert [b.label for b in report.by_horizon][:2] == ["h_0_1", "h_1_4"]
    assert math.isnan(report.by_horizon[-1].customer_v_mae_pu)
    json.dumps(report.to_dict())  # JSON-ready (NaN written as NaN)


def test_the_factor_graph_helper_denormalizes_per_unit_voltages(qsts_dataset: Path) -> None:
    ds = FactorGraphDataset(qsts_dataset)
    g = next(iter(ds))
    assert g.v_pf_pu is not None
    step = QstsStepPrediction.from_factor_graph(g, g.v_pf_pu, energy_source_j=1.0)
    sc = next(iter(DatasetReader(qsts_dataset).scenarios([g.scenario_id])))
    assert sc.v is not None
    np.testing.assert_allclose(step.v_complex, sc.v, rtol=1e-12, atol=1e-9)
    assert (step.step_idx, step.energy_source_j) == (g.step_idx, 1.0)


@pytest.mark.parametrize("mode", ["previous_step", "initial_step"])
def test_persistence_is_exact_at_the_initial_condition_and_drifts_after(
    qsts_dataset: Path, mode: str
) -> None:
    report = evaluate_qsts_persistence(qsts_dataset, mode=mode)  # type: ignore[arg-type]
    first, later = report.by_horizon[0], report.by_horizon[1]
    assert first.n_steps == 2
    assert first.customer_v_mae_pu == 0.0
    assert later.customer_v_mae_pu > 0.0  # the load moves between outputs
    assert later.customer_v_p95_pu >= later.customer_v_mae_pu
    assert report.events is None  # persistence predicts no events
    assert report.energy is not None
    assert report.energy.source_mae_j > 0.0


def test_a_comparison_pairs_trajectories(qsts_dataset: Path) -> None:
    exact = evaluate_qsts(qsts_dataset, truth(qsts_dataset, events=False))
    floor = evaluate_qsts_persistence(qsts_dataset)
    c = compare_qsts_reports(exact, floor)
    assert (c.n_trajectories, c.wins, c.ties, c.losses) == (2, 2, 0, 0)
    assert c.delta_customer_vm_mae_pu.max < 0.0
    assert compare_qsts_reports(floor, floor).ties == 2
    json.dumps(c.to_dict())
    splits, _ = make_temporal_splits(qsts_dataset, cutoffs_s=CUTOFFS)
    test_only = evaluate_qsts_persistence(qsts_dataset, splits=splits, split="test")
    with pytest.raises(ValueError, match="different trajectories"):
        compare_qsts_reports(exact, test_only)


def test_a_temporal_split_selects_its_trajectories_and_needs_a_named_split(
    qsts_dataset: Path,
) -> None:
    splits, _ = make_temporal_splits(qsts_dataset, cutoffs_s=CUTOFFS)
    preds = truth(qsts_dataset)
    test = evaluate_qsts(qsts_dataset, preds, splits=splits, split="test")
    assert [k[2] for k in test.by_trajectory] == [1]  # trajectory 0 (train) ignored
    assert test.split == "test"
    with pytest.raises(ValueError, match=r"pass split="):
        evaluate_qsts(qsts_dataset, preds, splits=splits)
    with pytest.raises(ValueError, match="QSTS dataset"):
        evaluate_qsts(qsts_dataset, preds, split="test")  # a hash split of correlated steps
    with pytest.raises(ValueError, match="split must be one of"):
        evaluate_qsts(qsts_dataset, preds, splits=splits, split="holdout")
    with pytest.raises(ValueError, match="no prediction for trajectories"):
        evaluate_qsts(qsts_dataset, preds[:1], splits=splits, split="test")


def test_missing_and_repeated_predictions_are_refused(qsts_dataset: Path) -> None:
    preds = truth(qsts_dataset, events=False)
    with pytest.raises(ValueError, match="repeated trajectory"):
        evaluate_qsts(qsts_dataset, [*preds, preds[0]])
    p = preds[0]
    short = QstsTrajectoryPrediction(network_id=p.network_id, variant_id=p.variant_id,
                                     trajectory_id=p.trajectory_id, steps=p.steps[1:])  # fmt: skip
    with pytest.raises(ValueError, match="no prediction for step 0"):
        evaluate_qsts(qsts_dataset, [short])
    twice = QstsTrajectoryPrediction(network_id=p.network_id, variant_id=p.variant_id,
                                     trajectory_id=p.trajectory_id,
                                     steps=[*p.steps, p.steps[0]])  # fmt: skip
    with pytest.raises(ValueError, match="repeated step"):
        evaluate_qsts(qsts_dataset, [twice])
    s = p.steps[0]
    alien = QstsStepPrediction(step_idx=s.step_idx, v_complex=s.v_complex,
                               storage_e_after_j={10**6: 0.0})  # fmt: skip
    bad = QstsTrajectoryPrediction(network_id=p.network_id, variant_id=p.variant_id,
                                   trajectory_id=p.trajectory_id,
                                   steps=[alien, *p.steps[1:]])  # fmt: skip
    with pytest.raises(ValueError, match="no storage unit"):
        evaluate_qsts(qsts_dataset, [bad])
    with pytest.raises(ValueError, match="horizon edges"):
        evaluate_qsts(qsts_dataset, preds, horizon_edges=(4, 2))


def test_a_snapshot_dataset_is_refused(qsts_dataset: Path, tmp_path: Path) -> None:
    root = tmp_path / "copy"
    shutil.copytree(qsts_dataset, root)
    shutil.rmtree(root / "trajectories" / "paths")
    with pytest.raises(ValueError, match="snapshot dataset"):
        evaluate_qsts(root, truth(qsts_dataset, events=False))
    with pytest.raises(ValueError, match="snapshot dataset"):
        evaluate_qsts_persistence(root)


def test_a_wrong_voltage_is_scored_with_its_violations(qsts_dataset: Path) -> None:
    """Voltages 20 % high on every step of trajectory 1 (none of whose true voltages leaves the
    bounds): a customer magnitude error near 0.2 pu, a voltage violation predicted at each of its
    four 900 s steps (3600 s of false violation) and a positive peak excess."""
    preds = truth(qsts_dataset, events=False)
    p = preds[1]
    high = [QstsStepPrediction(step_idx=s.step_idx, v_complex=1.2 * s.v_complex)
            for s in p.steps]  # fmt: skip
    preds[1] = QstsTrajectoryPrediction(network_id=p.network_id, variant_id=p.variant_id,
                                        trajectory_id=p.trajectory_id, steps=high)  # fmt: skip
    report = evaluate_qsts(qsts_dataset, preds)
    score = report.by_trajectory[p.key]
    assert score.pf.customer_vm_pu.mae == pytest.approx(0.2, rel=0.1)
    voltage = score.violation_duration["voltage"]
    assert (voltage.true_steps, voltage.pred_steps) == (0, 4)
    assert voltage.error_s == 4 * 900.0
    assert (voltage.counts.fp, voltage.counts.tn) == (4, 0)
    assert report.violation_duration["voltage"].counts.tn == 4  # trajectory 0's steps
    assert score.pf.voltage_violations.precision == 0.0
    assert score.peak.true_v_excess_pu == 0.0
    assert score.peak.pred_v_excess_pu > 0.05
    assert report.peak_v_excess_mae_pu == pytest.approx(score.peak.pred_v_excess_pu / 2)
    assert score.energy is None  # not predicted on that trajectory
    assert report.energy is not None
    assert report.energy.n == 4  # trajectory 0's steps alone
    assert report.by_trajectory[preds[0].key].pf.customer_vm_pu.mae == 0.0
    assert report.macro_customer_vm_mae_pu == pytest.approx(score.pf.customer_vm_pu.mae / 2)
    assert report.by_horizon[0].customer_v_mae_pu > 0.0  # step 0 of trajectory 1 is wrong


def test_events_match_nearest_first_within_the_tolerance() -> None:
    true = [(100.0, "reg1", "tap"), (200.0, "reg1", "tap"), (300.0, "pv1", "trip")]
    pred = [(110.0, "reg1", "tap"), (190.0, "reg1", "tap"), (150.0, "reg1", "tap"),
            (300.0, "pv2", "trip")]  # fmt: skip
    s = match_events(true, pred, 15.0)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (2, 2, 1)
    assert s.timing_mae_s == pytest.approx(10.0)
    assert s.counts.f1 == pytest.approx(4 / 7)
    assert (s.by_reason["tap"].counts.tp, s.by_reason["tap"].counts.fp) == (2, 1)
    assert (s.by_reason["trip"].counts.fp, s.by_reason["trip"].counts.fn) == (1, 1)
    # one to one: a single prediction between two truths matches the nearer one only
    one = match_events([(0.0, "d", "r"), (10.0, "d", "r")], [(6.0, "d", "r")], 10.0)
    assert (one.counts.tp, one.counts.fn, one.timing_mae_s) == (1, 1, 4.0)
    none = match_events([], [], 1.0)
    assert math.isnan(none.timing_mae_s)
    assert math.isnan(none.counts.f1)
    with pytest.raises(ValueError, match="tolerance"):
        match_events(true, pred, -1.0)


def test_events_outside_the_scored_steps_are_not_scored(qsts_dataset: Path) -> None:
    """A spurious event predicted at the engine time 0 (inside the warm-up) is outside every
    scored step's interval; one inside the first step counts as a false positive."""
    preds = truth(qsts_dataset)
    p = preds[0]
    paths = read_table(qsts_dataset / "trajectories" / "paths").to_pylist()[0]
    t0 = paths["warmup_steps"] * paths["input_step_s"]
    assert p.events is not None
    extra = [*p.events, (0.0, "ghost", "tap"), (float(t0 + 1), "ghost", "tap")]
    preds[0] = QstsTrajectoryPrediction(network_id=p.network_id, variant_id=p.variant_id,
                                        trajectory_id=p.trajectory_id, steps=p.steps,
                                        events=extra)  # fmt: skip
    report = evaluate_qsts(qsts_dataset, preds, event_tol_s=1.0)
    assert report.events is not None
    assert report.events.counts.fp == 1
    assert report.events.by_reason["tap"].counts.fp == 1


def test_a_splits_table_of_one_split_needs_no_name(qsts_dataset: Path) -> None:
    splits, _ = make_temporal_splits(qsts_dataset, cutoffs_s=CUTOFFS)
    test = splits.filter(pc.equal(splits["split"], pa.scalar("test")))
    a = evaluate_qsts_persistence(qsts_dataset, splits=test)
    b = evaluate_qsts_persistence(qsts_dataset, splits=splits, split="test")
    assert a.by_trajectory.keys() == b.by_trajectory.keys()
    assert a.overall.customer_vm_pu == b.overall.customer_vm_pu
