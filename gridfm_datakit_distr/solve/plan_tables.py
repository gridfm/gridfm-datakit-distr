"""The ``plans/`` rows of planned windows and of their live replays (docs/manual/outputs.md
§6.2): one ``windows`` row per window, planned or not, with its solver status, its stage and joint
checks and its replay apart; ``window_steps``, ``window_actions`` and ``window_energy`` for a
planned window; ``executions`` for a replayed one. The planned actions never enter the snapshot
OPF labels (``opf/``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from gridfm_datakit_distr.io import window_schema as schema
from gridfm_datakit_distr.opf.horizon import devices
from gridfm_datakit_distr.opf.temporal import Coupling

if TYPE_CHECKING:
    from gridfm_datakit_distr.opf.problem import OPFResult
    from gridfm_datakit_distr.solve.qsts import QstsRunner
    from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
    from gridfm_datakit_distr.solve.qsts_plan import PlannedWindow, ReplayOutcome

INFORMATION = "perfect_foresight"
"""The information set of an offline window: the realised inputs of every period."""


def _float(x: float) -> float | None:
    return None if not np.isfinite(x) else float(x)


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def incomplete_window(
    runner: QstsRunner, *, run_id: str, window_id: int, r: int, j0: int, h: int, reason: str,
    coupling: Coupling,
) -> dict[str, pa.Table]:  # fmt: skip
    """The ``windows`` row of a window without a plan (:func:`~gridfm_datakit_distr.solve.
    qsts_plan.window_periods`'s reason): never verified."""
    plan = runner.plan
    start = plan.warmup_steps * plan.input_step_s + j0 * plan.output_step_s
    row = {
        "run_id": run_id, "network_id": runner.network_id, "variant_id": runner.variant_id,
        "trajectory_id": r, "window_id": window_id, "issue_time_s": start, "start_s": start,
        "start_step": j0, "horizon": h, "information": INFORMATION, "model_digest": "",
        "initial_digest": "", "storage_mode": coupling.storage, "terminal_rule": coupling.terminal,
        "complete": False, "stage_verified": False, "joint_verified": False,
        "plan_verified": False, "failure_reason": reason,
    }  # fmt: skip
    return {"plans/windows": pa.Table.from_pylist([row], schema=schema.PLAN_WINDOWS)}


def window_tables(
    runner: QstsRunner, opf: QstsOPF, w: PlannedWindow, *, run_id: str, window_id: int,
    replay: ReplayOutcome | None = None, issue_time_s: int | None = None,
) -> dict[str, pa.Table]:  # fmt: skip
    """The ``plans/`` tables of the planned window ``w`` (and of its ``replay``)."""
    key = {"run_id": run_id, "network_id": runner.network_id, "variant_id": runner.variant_id,
           "trajectory_id": w.periods.r, "window_id": window_id}  # fmt: skip
    out = {
        "plans/windows": pa.Table.from_pylist(
            [_window_row(w, key, replay, issue_time_s)], schema=schema.PLAN_WINDOWS
        ),
        "plans/window_steps": pa.Table.from_pylist(_steps(w, key), schema=schema.PLAN_WINDOW_STEPS),
        "plans/window_actions": pa.Table.from_pylist(
            _actions(runner, opf, w, key), schema=schema.PLAN_WINDOW_ACTIONS
        ),
        "plans/window_energy": pa.Table.from_pylist(
            _energy(runner, w, key), schema=schema.PLAN_WINDOW_ENERGY
        ),
    }
    if replay is not None:
        out["plans/executions"] = pa.Table.from_pylist(
            _executions(w, key, replay), schema=schema.PLAN_EXECUTIONS
        )
    return out


def _window_row(
    w: PlannedWindow, key: dict[str, Any], replay: ReplayOutcome | None, issue: int | None
) -> dict[str, Any]:
    v, t, coupling = w.verdict, w.result.temporal, w.horizon.coupling
    costs = None if t is None else t.costs
    reason = None
    if not v.plan_verified:
        reason = (
            f"solver: {v.solver_status}" if not v.solved
            else v.stage_reason or (v.joint.reason if v.joint is not None else "not checked")
        )  # fmt: skip
    model = _digest(w.plan.state_ids, devices(w.horizon.problems[0]), w.horizon.weights,
                    asdict(coupling), w.horizon.problems[0].export_split)  # fmt: skip
    initial = _digest(w.periods.start_s, w.periods.e0_j.tolist(), w.plan.state_ids[0])
    row = key | {
        "issue_time_s": w.periods.start_s if issue is None else issue,
        "start_s": w.periods.start_s, "start_step": w.periods.j0, "horizon": w.periods.horizon,
        "information": INFORMATION, "model_digest": model, "initial_digest": initial,
        "storage_mode": coupling.storage, "terminal_rule": coupling.terminal,
        "complete": v.complete, "solver_status": v.solver_status, "iterations": w.result.iterations,
        "objective_eur": None if costs is None else _float(costs.objective_eur),
        "cost_eur": None if costs is None else _float(costs.cost_eur),
        "stage_verified": v.stage_verified, "joint_verified": v.joint_verified,
        "plan_verified": v.plan_verified, "failure_reason": reason,
        "t_build_s": w.t_build_s, "t_solve_s": w.result.t_solve_s, "t_verify_s": w.t_verify_s,
    }  # fmt: skip
    if replay is not None:
        row |= {
            "replay_status": replay.status, "replay_reason": replay.reason,
            "n_changed_states": len(replay.changed_periods), "n_overridden": replay.n_overridden,
            "n_violations": replay.n_violations,
            "max_dispatch_gap_va": replay.max_dispatch_gap_va, "unserved_j": replay.unserved_j,
            "max_energy_gap_j": replay.max_energy_gap_j,
            "max_v_excess_pu": replay.max_v_excess_pu, "max_loading": replay.max_loading,
            "t_replay_s": replay.t_replay_s,
        }  # fmt: skip
    return row


def _steps(w: PlannedWindow, key: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for k in range(w.periods.horizon):
        s = w.verdict.stages[k] if k < len(w.verdict.stages) else None
        rows.append(key | {
            "k": k, "target_time_s": int(w.periods.target_s[k]), "step_idx": w.periods.j0 + k,
            "dt_s": float(w.plan.dt_s[k]), "state_id": w.plan.state_ids[k],
            "source_p_w": float(w.plan.source_p_w[k]),
            "cost_eur": _float(float(w.plan.period_eur[k])),
            "stage_verified": s is not None and s.verified,
            "stage_reason": None if s is None else s.reason,
            "max_dv_pu": None if s is None else _float(s.max_dv_pu),
            "max_bound_excess_pu": None if s is None else _float(s.max_bound_excess_pu),
            "controls_hold": None if s is None else s.controls_hold,
        })  # fmt: skip
    return rows


def _actions(
    runner: QstsRunner, opf: QstsOPF, w: PlannedWindow, key: dict[str, Any]
) -> list[dict[str, Any]]:
    """Every control of every period: PV, wind, storage, then DG (``opf/opf_der``'s order)."""
    lab, lim, plan = opf.labeller, w.temporal.storage, w.plan
    charging = None if w.temporal.charging is None else np.asarray(w.temporal.charging, bool)
    rows = []
    for k, res in enumerate(w.result.periods):
        for kind, idx, block in _blocks(lab, res):
            p, q, avail, p_min, p_max, q_max, s = block
            for u, e in enumerate(idx):
                name = _name(runner, kind, u)
                row = key | {
                    "k": k, "element_idx": int(e), "der_type": kind,
                    "owner": runner.owners.owner(name) or "none", "mode": None,
                    "p_w": float(p[u]), "q_var": float(q[u]), "p_charge_w": None,
                    "p_discharge_w": None, "p_avail_w": None if avail is None else float(avail[u]),
                    "p_min_w": float(p_min[u]), "p_max_w": float(p_max[u]),
                    "q_max_var": float(q_max[u]), "s_rated_va": float(s[u]),
                }  # fmt: skip
                if kind == "bess" and lim is not None:
                    mode = (
                        "free" if charging is None else "charge" if charging[k, u] else "discharge"
                    )
                    row |= {"mode": mode, "p_charge_w": float(plan.p_ch_w[k, u]),
                            "p_discharge_w": float(plan.p_dis_w[k, u]),
                            "p_min_w": -float(min(lim.p_ch_max_w[u], lim.s_rated_va[u])),
                            "p_max_w": float(min(lim.p_dis_max_w[u], lim.s_rated_va[u])),
                            "q_max_var": float(min(lim.q_max_var[u], lim.s_rated_va[u])),
                            "s_rated_va": float(lim.s_rated_va[u])}  # fmt: skip
                rows.append(row)
    return rows


def _blocks(lab: Any, res: OPFResult) -> list[tuple[str, Any, tuple[Any, ...]]]:
    """Each kind of control with its element indices and ``(p, q, availability, p_min, p_max,
    q_max, s_rated)`` in a period's result."""

    def inverter(p: Any, q: Any, avail: Any, q_max: Any, s: Any) -> tuple[Any, ...]:
        return p, q, avail, np.zeros(p.size), np.minimum(avail, s), q_max, s

    return [
        ("pv", lab.pv_idx, inverter(res.pv_p_w, res.pv_q_var, res.pv_p_avail_w,
                                    res.pv_q_max_var, res.pv_s_rated_va)),
        ("wind", lab.wind_idx, inverter(res.wind_p_w, res.wind_q_var, res.wind_p_avail_w,
                                        res.wind_q_max_var, res.wind_s_rated_va)),
        ("bess", lab.bess_idx, (res.bess_p_w, res.bess_q_var, None, res.bess_p_w, res.bess_p_w,
                                res.bess_q_max_var, res.bess_s_rated_va)),
        ("dg", lab.dg_idx, (res.dg_p_w, res.dg_q_var, res.dg_p_max_w, np.zeros(res.dg_p_w.size),
                            res.dg_p_max_w, res.dg_q_max_var, res.dg_s_rated_va)),
    ]  # fmt: skip


def _name(runner: QstsRunner, kind: str, u: int) -> str:
    units = {"pv": runner.pv, "wind": runner.wind}.get(kind)
    if kind == "bess" and runner.storage is not None:
        return runner.storage.generators[u]
    if units is not None:
        return str(units.units[u].generator)
    return ""


def _energy(runner: QstsRunner, w: PlannedWindow, key: dict[str, Any]) -> list[dict[str, Any]]:
    """Each storage unit at each boundary: planned, rebuilt (the joint checks') and bounds."""
    storage, plan, joint = runner.storage, w.plan, w.verdict.joint
    if storage is None or joint is None or not plan.e_j.size or plan.rules.limits is None:
        return []
    lim, (lo_h, hi_h) = plan.rules.limits, plan.rules.terminal_j
    times = np.r_[w.periods.start_s, w.periods.target_s]
    rows = []
    h = plan.horizon
    for b in range(h + 1):
        for u, e in enumerate(storage.element_idx):
            planned, rebuilt = float(plan.e_j[b, u]), float(joint.e_rebuilt_j[b, u])
            lo, hi = (lo_h[u], hi_h[u]) if b == h else (lim.e_min_j[u], lim.e_max_j[u])
            rows.append(key | {
                "boundary": b, "element_idx": int(e), "time_s": int(times[b]),
                "e_planned_j": planned, "e_rebuilt_j": rebuilt, "error_j": planned - rebuilt,
                "e_lo_j": float(lo), "e_hi_j": float(hi),
            })  # fmt: skip
    return rows


def _executions(
    w: PlannedWindow, key: dict[str, Any], replay: ReplayOutcome
) -> list[dict[str, Any]]:
    """The replay's ticks inside the window, each linked to its window and period."""
    base = {c: key[c] for c in ("run_id", "network_id", "variant_id", "trajectory_id")}
    period = np.searchsorted(w.periods.target_s, [e.start_s for e in replay.executions], "right")
    rows = []
    for e, k in zip(replay.executions, period, strict=True):
        assert e.decision is not None  # inside the window every tick has its plan's command
        outcome = "fallback" if e.fallback else "overridden" if e.override else "executed"
        rows.append(base | {
            "decision_id": e.decision, "segment": e.segment, "element_idx": e.element_idx,
            "window_id": key["window_id"], "k": int(k), "start_s": e.start_s, "end_s": e.end_s,
            "p_cmd_w": e.p_req_w, "q_cmd_var": e.q_req_var,
            "p_applied_w": e.p_feasible_w, "q_applied_var": e.q_feasible_var,
            "p_delivered_w": e.p_delivered_w, "q_delivered_var": e.q_delivered_var,
            "e_before_j": e.e_before_j, "e_after_j": e.e_after_j, "outcome": outcome,
            "override": e.override, "fallback_reason": e.fallback_reason,
        })  # fmt: skip
    return rows
