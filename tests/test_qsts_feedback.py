"""Storage feedback on the QSTS runner: self-replay, single commit, fallbacks and paired records
(B13 F04-F06, R09).

The storage lateral of ``test_qsts_storage`` (one customer, 5 kWp PV, a 2 kW, 2.2 kVA, 10 kWh
unit with efficiencies 0.9 at 5 kWh) on 900 s rows and 300 s ticks: one warm-up row, then four
900 s outputs (ticks ending 1200 ... 4500 s). The regulated lateral raises its tap at 600 and
900 s in the warm-up and, with the customer at 900 kW from 1800 s, again at 2400 s.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.engine.context import DssError, SolveStatus
from gridfm_datakit_distr.scenarios.storage import (
    J_PER_KWH,
    float64_tolerance_j,
    terminal_energies,
    verify_energy_ledger,
)
from gridfm_datakit_distr.solve import qsts_storage
from gridfm_datakit_distr.solve.feedback import (
    IDLE,
    NO_COMMAND,
    Command,
    DecisionContext,
    FeedbackLoop,
)
from gridfm_datakit_distr.solve.feedback_policies import PeakShaving, ReplayController
from gridfm_datakit_distr.solve.feedback_records import (
    ExecutionRecord,
    RunRecord,
    paired_summary,
    run_record,
)
from gridfm_datakit_distr.solve.qsts import QstsPath, QstsRunner
from gridfm_datakit_distr.solve.qsts_storage import DELIVERY_REL_TOL
from tests.test_qsts_inverter import NOON, PLAIN, REGULATED
from tests.test_qsts_runner import build
from tests.test_qsts_storage import ENERGY, config

UNIT = "Generator.bess_ld"
ROWS = [100.0, 100.0, 101.0, 99.0, 100.0, 100.0]  # kW; the first is the warm-up row
HEAVY = [100.0, 100.0, 900.0, 900.0, 900.0, 900.0]  # the regulator moves at 2400 s
SATURATING = {**ENERGY, "initial_soc": 0.98, "policy": "scripted",
              "schedule": [-1.0, -1.0, 1.0, 0.5, -1.0]}  # fmt: skip
PHYSICAL = ("interval", "segment", "unit", "start_s", "end_s", "p_feasible_w", "q_feasible_var",
            "p_delivered_w", "q_delivered_var", "e_before_j", "e_after_j", "soc_after")  # fmt: skip
STATUSES = {"executed", "superseded", "not_reached", "refused"}
REQUESTED = ("p_req_w", "n_limited_ticks", "limit_reason")
"""``trajectories/storage`` fields of the request: a replay requests what the baseline delivered."""


def runner(tmp: Path, *, circuit: str = PLAIN, energy: dict[str, Any] = ENERGY,
           rows: list[float] = ROWS, warmup: int = 1) -> QstsRunner:  # fmt: skip
    cfg = config(300, energy=energy, steps=4, warmup=warmup)
    built, _, _ = build(tmp, circuit, cfg, rows, start_time_s=NOON)
    return built


def run(built: QstsRunner, controller: Any = None, run_id: str = "baseline",
        **kw: Any) -> RunRecord:  # fmt: skip
    FeedbackLoop(built, controller, **kw)
    return run_record(built, built.run_path(0), run_id)


def physical(executions: Sequence[ExecutionRecord]) -> list[tuple[Any, ...]]:
    return [tuple(getattr(e, f) for f in PHYSICAL) for e in executions]


def delivered(path: QstsPath) -> list[dict[str, Any]]:
    """The path's storage interval records without their request."""
    return [{k: v for k, v in row.items() if k not in REQUESTED} for row in path.storage]


def assert_same_path(a: QstsPath, b: QstsPath) -> None:
    """Every reached state, live voltage, clock, energy and control action, bitwise."""
    assert a.failure == b.failure
    assert a.events == b.events
    assert delivered(a) == delivered(b)
    for x, y in zip(a.outputs, b.outputs, strict=True):
        assert x.transition == y.transition
        assert (x.state is None) == (y.state is None)
        if x.state is not None and y.state is not None:
            assert x.state.state_id == y.state.state_id
        assert x.clock == y.clock
        assert x.energy_j == y.energy_j
        if x.live_v is not None or y.live_v is not None:
            assert np.array_equal(x.live_v, y.live_v)


def assert_ledger(record: RunRecord) -> None:
    """The independent ledger rebuilds every recorded energy from the integrated powers, and
    every unit delivered what was integrated."""
    ex = record.executions
    p = np.array([e.p_feasible_w for e in ex])
    dt = np.array([e.end_s - e.start_s for e in ex], dtype=float)
    ch, dis = terminal_energies(p, dt)
    tol = float64_tolerance_j(len(ex), 10 * J_PER_KWH, 0.9, 0.9)
    after = [e.e_after_j for e in ex]
    check = verify_energy_ledger(ex[0].e_before_j, ch, dis, after, eta_c=0.9, eta_d=0.9, tol_j=tol)
    assert check.ok, check
    for a, b in itertools.pairwise(ex):
        assert a.e_after_j == b.e_before_j  # each tick continues the previous one exactly
    for e in ex:
        command = complex(e.p_feasible_w, e.q_feasible_var)
        delivered = complex(e.p_delivered_w, e.q_delivered_var)
        assert abs(delivered - command) <= DELIVERY_REL_TOL * max(abs(command), 1.0)


def assert_outcomes(record: RunRecord) -> None:
    """Every requested command has an outcome consistent with the executions."""
    governed = Counter((e.decision, e.unit) for e in record.executions if e.decision is not None)
    for c in record.commands:
        assert c.status in STATUSES
        assert c.observation_time_s <= c.issue_time_s <= c.effective_time_s < c.expiry_time_s
        if c.status != "refused":
            assert governed[(c.decision, c.unit)] >= c.n_segments
        assert (c.status == "executed") == (c.n_segments > 0)
    assert sum(c.n_segments for c in record.commands) == sum(governed.values())


def fail_at(monkeypatch: pytest.MonkeyPatch, built: QstsRunner, engine_s: int) -> None:
    """The live solve of the tick ending at ``engine_s`` fails (after its retry)."""
    real = built._solve_tick

    def solve() -> SolveStatus:
        if built.live.ctx.clock() == (engine_s // 3600, engine_s % 3600):
            raise DssError("Solve", "forced")
        return real()

    monkeypatch.setattr(built, "_solve_tick", solve)


# ------------------------------------------------------------------ R09: replay


def test_a_record_only_loop_leaves_the_baseline_unchanged(tmp_path: Path) -> None:
    plain = runner(tmp_path / "a", circuit=REGULATED).run_path(0)
    recorded = run(runner(tmp_path / "b", circuit=REGULATED))
    assert_same_path(plain, recorded.path)
    assert recorded.commands == ()
    assert {e.controller for e in recorded.executions} == {"baseline:idle"}
    assert len(recorded.executions) == len(recorded.segments) == 15  # 5 rows of 3 ticks
    assert_ledger(recorded)


@pytest.mark.parametrize(
    ("circuit", "energy", "rows"),
    [(REGULATED, SATURATING, HEAVY), (PLAIN, {**ENERGY, "policy": "load_following"}, ROWS)],
    ids=["regulated-saturating", "plain-load-following"],
)
def test_replaying_the_delivered_commands_reproduces_the_baseline(
    tmp_path: Path, circuit: str, energy: dict[str, Any], rows: list[float]
) -> None:
    """A separate runner (its own live and label contexts) fed, tick by tick, the commands the
    baseline delivered reaches the same energies, states, voltages and control actions."""
    base = run(runner(tmp_path / "base", circuit=circuit, energy=energy, rows=rows))
    replay = run(runner(tmp_path / "replay", circuit=circuit, energy=energy, rows=rows),
                 ReplayController(base.executions), "replay", decision_step_s=300)  # fmt: skip
    assert_same_path(base.path, replay.path)
    assert physical(replay.executions) == physical(base.executions)
    assert replay.segments == base.segments
    initial = (9.8 if energy is SATURATING else 5.0) * J_PER_KWH
    assert replay.executions[0].e_before_j == base.executions[0].e_before_j
    assert base.executions[0].e_before_j == pytest.approx(initial, rel=1e-15)
    assert replay.executions[-1].e_after_j == base.executions[-1].e_after_j  # terminal
    if energy is SATURATING:  # the baseline was clipped at its energy bound; the replay is not
        assert any(e.override == "energy_max" for e in base.executions)
    assert {e.override for e in replay.executions if e.interval is not None} == {None}
    assert {(c.status, c.n_segments) for c in replay.commands} == {("executed", 1)}
    assert len(replay.commands) == 12  # one per tick after the warm-up
    assert replay.exogenous_id == base.exogenous_id
    assert_ledger(replay)
    assert_outcomes(replay)


def test_a_changed_command_alters_only_its_interval_and_later(tmp_path: Path) -> None:
    """Changing the replayed command of the tick (2100, 2400] leaves every earlier tick,
    observation and control action bitwise unchanged; that tick differs."""
    base = run(runner(tmp_path / "base", circuit=REGULATED, energy=SATURATING, rows=HEAVY))
    changed = [dataclasses.replace(e, p_feasible_w=e.p_feasible_w - 500.0)
               if e.start_s == 2100 else e for e in base.executions]  # fmt: skip
    other = run(runner(tmp_path / "changed", circuit=REGULATED, energy=SATURATING, rows=HEAVY),
                ReplayController(changed), "changed", decision_step_s=300)  # fmt: skip
    first = next(i for i, e in enumerate(base.executions) if e.start_s == 2100)
    assert physical(other.executions)[:first] == physical(base.executions)[:first]
    assert physical(other.executions)[first] != physical(base.executions)[first]
    assert other.segments[:first] == base.segments[:first]
    assert other.segments[first] != base.segments[first]
    assert [e for e in other.path.events if e.engine_time_s <= 2100] == [
        e for e in base.path.events if e.engine_time_s <= 2100
    ]
    a, b = base.path.outputs, other.path.outputs  # output 0 ends at 1800 s, output 1 at 2700 s
    assert np.array_equal(a[0].live_v, b[0].live_v)
    assert a[0].energy_j == b[0].energy_j
    assert not np.array_equal(a[1].live_v, b[1].live_v)
    assert delivered(other.path)[:2] == delivered(base.path)[:2]  # warm-up and output 0
    assert delivered(other.path)[2] != delivered(base.path)[2]


# ------------------------------------------------------------------ F04-F05 on the live path


def test_peak_shaving_closes_the_loop_through_the_local_limits(tmp_path: Path) -> None:
    """Each decision reads the measured source power and the unit's delivered power at its
    instant and commands their correction; what exceeds the 2 kW rating is clipped and recorded
    as an override of the command."""
    target = 94.5e3
    rec = run(runner(tmp_path), PeakShaving(target), "peak")
    assert rec.path.failure is None
    commands = rec.commands
    assert [c.issue_time_s for c in commands] == [900, 1800, 2700, 3600, 4500]
    segment = {s.end_s: s for s in rec.segments}
    delivered = {e.end_s: e.p_feasible_w for e in rec.executions}
    for c in commands:
        t = int(c.issue_time_s)
        assert c.measured
        assert c.observed_state_id == segment[t].state_id
        assert c.observation_time_s == c.effective_time_s == t
        assert c.p_w == delivered[t] + segment[t].source_w - target
    assert commands[-1].status == "not_reached"  # issued at the last tick
    clipped = [e for e in rec.executions if e.override is not None]
    assert clipped
    assert {e.override for e in clipped} <= {"discharge_rating", "charge_rating"}
    for e in clipped:
        assert abs(e.p_feasible_w) == 2e3
        assert abs(e.p_req_w) > 2e3
    assert sum(c.n_overridden for c in commands) == len(clipped)
    assert_ledger(rec)
    assert_outcomes(rec)


def test_the_first_decision_reads_a_declared_estimate(tmp_path: Path) -> None:
    """With an initial estimate the first decision uses it (no measurement: the peak shaver
    idles); later ones are measured. Without a warm-up the estimate is required and the first
    decision is at 0 s."""
    estimate = [4.0 * J_PER_KWH]
    rec = run(runner(tmp_path / "w1"), PeakShaving(94.5e3), "peak", initial_estimate_j=estimate)
    first, second = rec.commands[:2]
    assert (first.measured, first.observed_state_id, first.p_w) == (False, None, 0.0)
    assert first.issue_time_s == 900
    assert second.measured
    assert second.observed_state_id is not None
    zero = runner(tmp_path / "w0", warmup=0)
    with pytest.raises(ValueError, match="initial_estimate_j"):
        FeedbackLoop(zero, PeakShaving(94.5e3))
    rec0 = run(zero, PeakShaving(94.5e3), "peak", initial_estimate_j=estimate)
    assert rec0.commands[0].issue_time_s == 0
    assert not rec0.commands[0].measured
    assert rec0.executions[0].decision == 0
    with pytest.raises(ValueError, match="usable range"):
        FeedbackLoop(zero, PeakShaving(94.5e3), initial_estimate_j=[11.0 * J_PER_KWH])


def test_delayed_and_expired_commands_on_the_live_path(tmp_path: Path) -> None:
    """Decided at 900 s, effective 300 s later and held 300 s: the tick starting at 900 s and the
    one starting at 1500 s hold the idle fallback (no command in force), only the one starting at
    1200 s the command; the fallback moves no energy."""
    rec = run(runner(tmp_path), PeakShaving(94.5e3, delay_s=300, hold_s=300), "peak")
    pattern = [(e.start_s, e.decision, e.fallback_reason) for e in rec.executions[3:9]]
    idle = (None, NO_COMMAND)
    assert pattern == [(900, *idle), (1200, 0, None), (1500, *idle), (1800, *idle),
                       (2100, 1, None), (2400, *idle)]  # fmt: skip
    for e in rec.executions[3:]:
        if e.fallback:
            assert (e.p_feasible_w, e.controller) == (0.0, IDLE)
            assert e.e_after_j == e.e_before_j
    assert_ledger(rec)
    assert_outcomes(rec)


class Faulty:
    """Peak shaving that fails at decision 1, commands a PV unit at 2 and misdates 3."""

    name = "faulty"

    def decide(self, context: DecisionContext) -> list[Command]:
        good = PeakShaving(94.5e3, name=self.name).decide(context)
        t, seen = context.issue_time_s, context.observation.time_s
        if context.decision == 1:
            raise RuntimeError("planner down")
        if context.decision == 2:
            return [*good, Command("Generator.pv_ld", 1e3, 0.0, seen, t, t, t + 900, self.name)]
        if context.decision == 3:
            return [Command(UNIT, 1e3, 0.0, seen, t + 1, t + 1, t + 900, self.name)]
        return good


def test_every_requested_action_has_an_outcome(tmp_path: Path) -> None:
    """A failed planner and refused commands are replaced by the idle fallback of their decision,
    with the reason; the energy holds while it is in force; every command is recorded."""
    rec = run(runner(tmp_path), Faulty(), "faulty")
    assert rec.path.failure is None
    by_decision: dict[int, list[Any]] = {}
    for c in rec.commands:
        by_decision.setdefault(c.decision, []).append(c)
    [ok] = by_decision[0]
    assert (ok.controller, ok.fallback, ok.status) == ("faulty", False, "executed")
    [failed] = by_decision[1]
    assert (failed.controller, failed.fallback, failed.p_w) == (IDLE, True, 0.0)
    assert failed.fallback_reason == "controller failed: RuntimeError: planner down"
    assert (failed.status, failed.n_segments) == ("executed", 3)
    pv, bess_refused, fallback = _split(by_decision[2])
    assert pv.status == bess_refused.status == "refused"
    assert pv.element_idx == -1
    assert "Generator.pv_ld is not a storage unit of this path (owner: input)" in str(
        fallback.fallback_reason
    )
    assert fallback.status == "executed"
    [misdated_refused, misdated_fallback] = sorted(by_decision[3], key=lambda c: c.fallback)
    assert misdated_refused.status == "refused"
    assert "issued at 3601" in str(misdated_fallback.fallback_reason)
    for e in rec.executions:
        if e.decision in (1, 2, 3):
            assert e.fallback
            assert e.p_feasible_w == 0.0
            assert e.e_after_j == e.e_before_j
    assert_ledger(rec)
    assert_outcomes(rec)


def _split(commands: list[Any]) -> tuple[Any, Any, Any]:
    """Decision 2's refused PV command, refused storage command and fallback."""
    pv = next(c for c in commands if c.unit == "Generator.pv_ld")
    refused = next(c for c in commands if c.unit == UNIT and c.status == "refused")
    fallback = next(c for c in commands if c.fallback)
    return pv, refused, fallback


# ------------------------------------------------------------------ single commit


def test_a_failed_trial_and_its_retry_commit_the_energy_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first solve of the tick ending at 2100 s does not converge; its retry does. The energy
    is committed once per accepted tick and the energy trace equals an undisturbed run's."""
    clean = run(runner(tmp_path / "clean"), PeakShaving(90e3), "peak")  # always at 2 kW
    built = runner(tmp_path / "retry")
    ctx, real = built.live.ctx, built.live.ctx.solve
    failed: list[int] = []

    def solve() -> SolveStatus:
        status = real()
        if ctx.clock() == (0, 2100) and not failed:
            failed.append(1)
            return SolveStatus(False, status.iterations)
        return status

    commits: list[float] = []
    commit = qsts_storage.StorageLoop.commit

    def counted(self: qsts_storage.StorageLoop) -> None:
        commits.append(float(self.e[0]))
        commit(self)

    monkeypatch.setattr(ctx, "solve", solve)
    monkeypatch.setattr(qsts_storage.StorageLoop, "commit", counted)
    rec = run(built, PeakShaving(90e3), "peak")
    assert failed == [1]
    assert rec.path.failure is None
    assert len(commits) == 15 == len(rec.executions)
    assert [e.e_after_j for e in rec.executions] == [e.e_after_j for e in clean.executions]
    assert [e.p_feasible_w for e in rec.executions] == pytest.approx(
        [e.p_feasible_w for e in clean.executions], rel=1e-9
    )
    assert_ledger(rec)


def test_an_undelivered_command_is_rejected_without_advancing_the_energy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = runner(tmp_path)
    real = qsts_storage.StorageLoop.check_delivery

    def check(self: qsts_storage.StorageLoop) -> str | None:
        if built.live.ctx.clock() == (0, 2100):
            return "storage unit Generator.bess_ld delivered nothing"
        return real(self)

    monkeypatch.setattr(qsts_storage.StorageLoop, "check_delivery", check)
    rec = run(built, PeakShaving(96e3), "peak")
    assert rec.path.failure is not None
    assert "delivered nothing at output j=1, engine time 2100 s" in rec.path.failure
    assert rec.executions[-1].end_s == 1800
    assert built.storage is not None
    assert float(built.storage.e[0]) == rec.executions[-1].e_after_j
    assert [o.transition for o in rec.path.outputs] == ["ok", "diverged", "unreachable",
                                                         "unreachable"]  # fmt: skip
    assert_outcomes(rec)


@pytest.mark.parametrize("fail_s", [2100, 2700], ids=["before-tap", "after-tap"])
def test_failures_around_a_tap_move_end_the_path_and_restart_from_the_warm_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_s: int
) -> None:
    """A live failure before or after the regulator's 2400 s move ends the path at the last
    accepted tick (energy, executions and control actions are the undisturbed run's prefix);
    rerunning the path replays it from the warm-up to the undisturbed result."""
    clean = run(runner(tmp_path / "clean", circuit=REGULATED, rows=HEAVY), PeakShaving(96e3), "p")
    assert [e.engine_time_s for e in clean.path.events] == [600, 900, 2400]
    built = runner(tmp_path / "failing", circuit=REGULATED, rows=HEAVY)
    with monkeypatch.context() as patch:
        fail_at(patch, built, fail_s)
        failed = run(built, PeakShaving(96e3), "p")
    assert failed.path.failure is not None
    assert f"engine time {fail_s} s" in failed.path.failure
    assert list(failed.path.events) == [e for e in clean.path.events if e.engine_time_s < fail_s]
    n = len(failed.executions)
    assert failed.executions[-1].end_s == fail_s - 300
    assert physical(failed.executions) == physical(clean.executions)[:n]
    assert built.storage is not None
    assert float(built.storage.e[0]) == failed.executions[-1].e_after_j
    assert_outcomes(failed)
    again = run(built, PeakShaving(96e3), "p")  # the restart, on the same contexts
    assert_same_path(again.path, clean.path)
    assert physical(again.executions) == physical(clean.executions)
    assert again.commands == clean.commands


def test_a_crash_is_replayed_from_the_warm_up(tmp_path: Path) -> None:
    """An interrupt escaping the loop (not a planner failure) ends the run; the rerun of the
    path on the same runner equals an uninterrupted run."""

    class Interrupted:
        name = "peak_shaving"
        armed = True

        def decide(self, context: DecisionContext) -> list[Command]:
            if self.armed and context.decision == 2:
                raise KeyboardInterrupt
            return PeakShaving(96e3).decide(context)

    clean = run(runner(tmp_path / "clean", circuit=REGULATED, rows=HEAVY), PeakShaving(96e3), "p")
    built = runner(tmp_path / "crash", circuit=REGULATED, rows=HEAVY)
    controller = Interrupted()
    FeedbackLoop(built, controller)
    with pytest.raises(KeyboardInterrupt):
        built.run_path(0)
    controller.armed = False
    again = run_record(built, built.run_path(0), "p")
    assert_same_path(again.path, clean.path)
    assert again.segments == clean.segments
    assert again.commands == clean.commands


# ------------------------------------------------------------------ F06: paired records


def test_paired_summary_on_matched_spans_and_missing_exposure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scripted baseline and the feedback run share their exogenous inputs; compared on the
    intervals both reached. A controlled run that diverges at 2100 s reports the three intervals
    it missed and their 2700 s of exposure."""
    base = run(runner(tmp_path / "base", circuit=REGULATED, rows=HEAVY), None, "baseline")
    controlled = run(runner(tmp_path / "ctl", circuit=REGULATED, rows=HEAVY), PeakShaving(96e3),
                     "peak")  # fmt: skip
    summary = paired_summary(base, controlled)
    assert summary.run_ids == ("baseline", "peak")
    assert summary.matched_steps == (0, 1, 2, 3)
    assert summary.missing_steps == ((), ())
    assert summary.missing_exposure_s == 0.0
    m = summary.metrics
    assert m["storage_discharge_j"][0] == m["storage_charge_j"][0] == 0.0
    discharged = sum(300 * max(e.p_feasible_w, 0.0) for e in controlled.executions
                     if e.interval is not None)  # fmt: skip
    assert m["storage_discharge_j"][1] == pytest.approx(discharged, rel=1e-12)
    assert m["storage_discharge_j"][2] == m["storage_discharge_j"][1]
    assert m["source_import_j"][2] < 0  # the battery shaved the import
    assert m["tap_moves"][0] == 1.0  # 2400 s; the warm-up's are outside the matched span
    assert m["fallback_segments"] == (0.0, 0.0, 0.0)
    for name, (a, b, d) in m.items():
        assert d == b - a, name
    built = runner(tmp_path / "fail", circuit=REGULATED, rows=HEAVY)
    fail_at(monkeypatch, built, 2100)
    failing = run(built, PeakShaving(96e3), "peak-failing")
    partial = paired_summary(base, failing)
    assert partial.matched_steps == (0,)
    assert partial.missing_steps == ((), (1, 2, 3))
    assert partial.missing_exposure_s == 2700.0
    assert partial.metrics["storage_discharge_j"][1] == pytest.approx(
        sum(300 * max(e.p_feasible_w, 0.0) for e in failing.executions if e.interval == 0),
        rel=1e-12,
    )


def test_pairs_need_shared_inputs_and_distinct_runs(tmp_path: Path) -> None:
    base = run(runner(tmp_path / "a"))
    with pytest.raises(ValueError, match="two run identities"):
        paired_summary(base, base)
    other = run(runner(tmp_path / "b", energy={**ENERGY, "initial_soc": 0.4}), None, "other")
    with pytest.raises(ValueError, match="different exogenous inputs"):
        paired_summary(base, other)
