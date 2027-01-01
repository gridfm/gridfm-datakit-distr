"""Multi-period AC-OPF plan evaluation: predicted window dispatches scored against ``plans/*``.

A prediction (:class:`PlanPrediction`) names a planned window ``(run_id, network_id, variant_id,
trajectory_id, window_id)`` and holds the active and reactive injections ``(H, U)`` (W, var) of
its ``H`` periods and ``U`` controllable units, in the order of
:attr:`~gridfm_datakit_distr.views.window_graph.PlannedWindowGraph.unit_device` (ascending
``element_idx``); optionally the storage units' charge and discharge powers ``(H, B)`` (W; by
default ``max(-P, 0)`` and ``max(P, 0)``, so ``P = P_dis - P_ch``), their energy ``(H + 1, B)``
(J; by default rebuilt from the initial energy and the net powers) and the source's active power
``(H,)`` (W, import positive); ``B`` the coupled storage units, in the order of
:attr:`~gridfm_datakit_distr.views.window_graph.PlannedWindowGraph.storage_device`.

The labels are the windows of :class:`~gridfm_datakit_distr.views.window_graph.WindowGraphDataset`
(complete, verified ones by default; of ``split`` in ``splits``, a table of several splits needing
``split``, ``split`` alone refused on a QSTS dataset), the rules those the manifest declares for
the run ``generate`` wrote. With neither ``splits`` nor ``split``, every predicted window is
scored; otherwise a selected window without a prediction is an error. A prediction of a window
outside the selection is ignored.

Per window (:class:`PlanWindowScore`), without the engine (:func:`evaluate_plan_predictions`):

- ``dispatch``, ``by_kind``: errors of ``p`` and ``q`` against the plan (W, var and pu of the
  window's ``s_base_va``), over every unit and per kind of :data:`DER_ORDER`;
- ``joint_feasible``, ``first_failure``, ``check_excesses``: the joint checks of
  :func:`~gridfm_datakit_distr.opf.plan.check_plan` (:data:`~gridfm_datakit_distr.opf.plan.
  PLAN_CHECKS`, each its largest excess per unit) on the prediction set at the window's
  prescribed states and durations, under the storage units' stored bounds (charge and discharge
  ratings ``-p_min_w`` and ``p_max_w``, inverter rating, reactive limit, usable range
  ``[e_lo_j, e_hi_j]`` of boundary 0, terminal requirement of boundary ``H``), the manifest's
  efficiencies, the capacity ``e_hi_j / scenarios.storage.soc_max``, the declared tariff and
  terminal rule; ``state``, ``duration`` and ``price`` hold by construction (the money is
  computed here) and no DG ramp is declared by a generated run;
- ``energy``: the predicted (or rebuilt) energy against ``plans/window_energy.e_planned_j`` (J and
  fraction of the usable range ``e_hi_j - e_lo_j`` of boundary 0);
- ``source_p_mae_w`` against ``plans/window_steps.source_p_w`` and the money
  (:func:`~gridfm_datakit_distr.opf.temporal.monetary_costs` at the declared tariff, the terminal
  value included) against ``plans/windows.cost_eur``: ``cost_gap_eur`` signed, negative when the
  prediction is cheaper, ``cost_gap_rel = cost_gap_eur / max(|label|, 1 EUR)`` as
  :mod:`~gridfm_datakit_distr.evaluation.opf` does. Without a predicted source power the money is
  NaN.

:func:`evaluate_plan_opendss` adds, per period ``k``, the AC power flow of the predicted dispatch
in the engine context ``hold(k)`` gives (the period's scenario at its prescribed state, controls
off: :data:`~gridfm_datakit_distr.opf.plan_verify.Hold`), measured by
:mod:`~gridfm_datakit_distr.evaluation.opf` against the period output's
:meth:`OPFScenarioSpec.from_dataset <gridfm_datakit_distr.evaluation.opf.OPFScenarioSpec.
from_dataset>` (its bounds, limits and source; a storage unit's set-point the predicted power,
its reactive limit the window's), the money at the solved source power: ``stage_feasible`` when
every period is feasible, ``full_feasible`` when also ``joint_feasible``.

:func:`evaluate_plans_zero_action_baseline` is the reference floor: PV and wind at their available
power within their rating (``p_max_w``), DG at ``p_min_w``, storage idle, every ``q`` 0.
:func:`compare_plan_reports` pairs two reports window by window.

Importing this module imports neither the engine nor CasADi.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.evaluation.metrics import ErrorSummary, ValueSummary, to_plain
from gridfm_datakit_distr.evaluation.opf import (
    OPFDispatch,
    OPFScenarioEvaluation,
    OPFScenarioSpec,
    _score,
)
from gridfm_datakit_distr.evaluation.splits import SPLITS
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.model.source import Source, source_active_power
from gridfm_datakit_distr.model.units import DER_ORDER, UnitBounds
from gridfm_datakit_distr.opf.plan import PLAN_CHECKS, JointChecks, WindowPlan, WindowRules
from gridfm_datakit_distr.opf.plan import check_plan as _check_plan
from gridfm_datakit_distr.opf.support import TOLERANCE_PU, live_source
from gridfm_datakit_distr.opf.temporal import Prices, monetary_costs
from gridfm_datakit_distr.scenarios.storage import StorageLimits
from gridfm_datakit_distr.views.factor_graph import DEVICE_KINDS
from gridfm_datakit_distr.views.window_graph import PlannedWindowGraph, WindowGraphDataset

if TYPE_CHECKING:
    from gridfm_datakit_distr.opf.plan_verify import Hold

FloatArray = NDArray[np.float64]
WindowKey = tuple[str, str, str, int, int]
"""``(run_id, network_id, variant_id, trajectory_id, window_id)``."""
HoldOf = Callable[[WindowKey], "Hold"]
"""The engine contexts of a window's periods (:func:`evaluate_plan_opendss`)."""


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class PlanPrediction:
    """A predicted dispatch of one planned window (module docstring; SI)."""

    run_id: str
    network_id: str
    variant_id: str
    trajectory_id: int
    window_id: int
    p_w: FloatArray
    q_var: FloatArray
    p_ch_w: FloatArray | None = None
    p_dis_w: FloatArray | None = None
    e_j: FloatArray | None = None
    source_p_w: FloatArray | None = None

    @property
    def key(self) -> WindowKey:
        return self.run_id, self.network_id, self.variant_id, self.trajectory_id, self.window_id

    @classmethod
    def from_window_graph(
        cls, window: PlannedWindowGraph, p_pu: FloatArray, q_pu: FloatArray, *,
        p_ch_pu: FloatArray | None = None, p_dis_pu: FloatArray | None = None,
        e_j: FloatArray | None = None, source_p_pu: FloatArray | None = None,
    ) -> PlanPrediction:  # fmt: skip
        """A per-unit prediction of ``window`` (per unit of its graphs' ``s_base_va``)."""
        s = window.graphs[0].static.s_base_va

        def si(x: FloatArray | None) -> FloatArray | None:
            return None if x is None else np.asarray(x, dtype=np.float64) * s

        p, q = si(p_pu), si(q_pu)
        assert p is not None
        assert q is not None
        return cls(run_id=window.run_id, network_id=window.network_id,
                   variant_id=window.variant_id, trajectory_id=window.trajectory_id,
                   window_id=window.window_id, p_w=p, q_var=q, p_ch_w=si(p_ch_pu),
                   p_dis_w=si(p_dis_pu), e_j=e_j, source_p_w=si(source_p_pu))  # fmt: skip


@dataclass(frozen=True, slots=True)
class DispatchErrors:
    """Absolute errors of ``p`` (W, pu) and ``q`` (var, pu), pooled over periods and units."""

    p_w: ErrorSummary
    q_var: ErrorSummary
    p_pu: ErrorSummary
    q_pu: ErrorSummary


@dataclass(frozen=True, slots=True)
class PlanEnergyErrors:
    """Energy trajectory errors over the boundaries and storage units: MAE and largest (J), and
    as a fraction of the usable range."""

    mae_j: float
    max_j: float
    mae_frac: float
    max_frac: float


@dataclass(frozen=True, slots=True)
class PlanWindowScore:
    """One window's scores (module docstring); the AC fields None (or NaN) without OpenDSS."""

    run_id: str
    network_id: str
    variant_id: str
    trajectory_id: int
    window_id: int
    horizon: int
    dispatch: DispatchErrors
    by_kind: dict[str, DispatchErrors]
    joint_feasible: bool
    first_failure: str | None
    check_excesses: dict[str, float]
    energy: PlanEnergyErrors | None
    source_p_mae_w: float
    predicted_cost_eur: float
    label_cost_eur: float
    cost_gap_eur: float
    cost_gap_rel: float
    label_replay_status: str | None
    stages: tuple[OPFScenarioEvaluation, ...] | None = None
    """Each period's AC evaluation (:func:`evaluate_plan_opendss`)."""
    stage_feasible: bool | None = None
    full_feasible: bool | None = None

    @property
    def key(self) -> WindowKey:
        return self.run_id, self.network_id, self.variant_id, self.trajectory_id, self.window_id


@dataclass(frozen=True, slots=True)
class PlanEvaluationReport:
    """Plan predictions over windows: feasibility rates (NaN without a window or, for the AC
    ones, without OpenDSS), the largest excess of each joint check and, with OpenDSS, of each AC
    limit over every period, dispatch and energy errors pooled over windows, the distribution of
    the relative cost gaps (windows with a money), the label windows' replay statuses and each
    window's scores."""

    split: str | None
    n_windows: int
    joint_feasibility_rate: float
    stage_feasibility_rate: float
    full_feasibility_rate: float
    check_excesses: dict[str, float]
    ac_excesses: dict[str, float]
    dispatch: DispatchErrors
    by_kind: dict[str, DispatchErrors]
    energy: PlanEnergyErrors | None
    cost_gap_rel: ValueSummary
    label_replay_status: dict[str, int]
    by_window: dict[WindowKey, PlanWindowScore]

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values (NaN where undefined); ``by_window`` a list."""
        out = _plain(self)
        assert isinstance(out, dict)
        out["by_window"] = list(out["by_window"].values())
        return out


@dataclass(frozen=True, slots=True)
class PlanComparison:
    """Two reports of the same windows: per window the candidate's ``p`` MAE (pu) minus the
    baseline's, their distribution, the candidate's wins, ties (``|delta| <= tie_tol_pu``) and
    losses, and the windows joint-feasible in both, the candidate alone or the baseline alone."""

    n_windows: int
    wins: int
    ties: int
    losses: int
    delta_p_mae_pu: ValueSummary
    both_feasible: int
    candidate_only_feasible: int
    baseline_only_feasible: int
    deltas: dict[WindowKey, float]

    def to_dict(self) -> dict[str, Any]:
        out = _plain(self)
        assert isinstance(out, dict)
        out["deltas"] = [[*k, d] for k, d in self.deltas.items()]
        return out


def _plain(x: Any) -> Any:
    """:func:`~gridfm_datakit_distr.evaluation.metrics.to_plain` into tuples, tuple keys joined
    by ``/``."""
    if is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, dict):
        return {"/".join(map(str, k)) if isinstance(k, tuple) else k: _plain(v)
                for k, v in x.items()}  # fmt: skip
    if isinstance(x, tuple | list):
        return [_plain(v) for v in x]
    return to_plain(x)


@dataclass(frozen=True, slots=True, eq=False)
class _Units:
    """A window's units: kind, ``element_idx`` and name of each; the columns of the coupled
    storage units and of the DG; the power base (VA)."""

    kinds: NDArray[np.str_]
    element_idx: NDArray[np.int64]
    names: tuple[str, ...]
    bess: NDArray[np.intp]
    dg: NDArray[np.intp]
    s_base_va: float


def _units(w: PlannedWindowGraph) -> _Units:
    dev = w.graphs[0].static.devices
    kinds = np.array([DEVICE_KINDS[k] for k in dev.kind[w.unit_device]], dtype=np.str_)
    col = {int(d): i for i, d in enumerate(w.unit_device)}
    return _Units(kinds, np.asarray(dev.element_idx[w.unit_device], dtype=np.int64),
                  tuple(dev.names[d] for d in w.unit_device),
                  np.array([col[int(d)] for d in w.storage_device], dtype=np.intp),
                  np.flatnonzero(kinds == "dg"), float(w.graphs[0].static.s_base_va))  # fmt: skip


def _check_shapes(p: PlanPrediction, h: int, u: int, b: int) -> None:
    shapes = {"p_w": (p.p_w, (h, u)), "q_var": (p.q_var, (h, u)), "p_ch_w": (p.p_ch_w, (h, b)),
              "p_dis_w": (p.p_dis_w, (h, b)), "e_j": (p.e_j, (h + 1, b)),
              "source_p_w": (p.source_p_w, (h,))}  # fmt: skip
    for name, (x, shape) in shapes.items():
        if x is not None and np.shape(x) != shape:
            raise ValueError(f"window {p.key}: {name} has shape {np.shape(x)}, expected {shape}")


def _rules(w: PlannedWindowGraph, u: _Units, soc_max: float) -> WindowRules:
    """The window's rules from its stored bounds and the manifest (module docstring)."""
    h, s = w.horizon, u.s_base_va
    limits = None
    if u.bess.size:
        if w.eta_ch is None or w.eta_dis is None:
            raise ValueError(f"window {w.run_id}/{w.window_id}: the manifest declares no storage "
                             "efficiencies for its run")  # fmt: skip
        col = u.bess
        limits = StorageLimits(
            e_capacity_j=w.e_hi_j[0] / soc_max, e_min_j=w.e_lo_j[0], e_max_j=w.e_hi_j[0],
            p_ch_max_w=-w.p_min_pu[0, col] * s, p_dis_max_w=w.p_max_pu[0, col] * s,
            eta_c=w.eta_ch, eta_d=w.eta_dis, s_rated_va=w.s_rated_pu[0, col] * s,
            q_max_var=w.q_max_pu[0, col] * s,
        )  # fmt: skip
    prices = None
    if w.buy_eur_per_mwh is not None:
        assert w.sell_eur_per_mwh is not None
        assert w.use_eur_per_mwh is not None
        prices = Prices(w.buy_eur_per_mwh, w.sell_eur_per_mwh, w.use_eur_per_mwh,
                        np.zeros((h, u.dg.size)))  # fmt: skip
    value = np.full(u.bess.size, w.terminal_value_eur_per_mwh or 0.0)
    return WindowRules(
        start_s=0.0, target_s=np.cumsum(w.dt_s), states=tuple(g.static.state_id for g in w.graphs),
        s_base_va=s, limits=limits, e0_j=w.e_planned_j[0], charging=w.charging,
        terminal=w.terminal_rule,  # type: ignore[arg-type]  # a stored TerminalRule
        terminal_j=(w.e_lo_j[h], w.e_hi_j[h]), prices=prices, value_eur_per_mwh=value,
    )  # fmt: skip


def _plan(
    rules: WindowRules, w: PlannedWindowGraph, u: _Units, p: PlanPrediction,
    source_p_w: FloatArray | None,
) -> WindowPlan:  # fmt: skip
    """The prediction as a :class:`WindowPlan` under ``rules``, its money at ``source_p_w`` (the
    label's without). Its charge and discharge default to the net power's parts; its energy,
    when not predicted, is the one :func:`check_plan` rebuilds."""
    bess_p = p.p_w[:, u.bess]
    p_ch, p_dis = _split(p, u)
    e = np.zeros((w.horizon + 1, 0)) if p.e_j is None else np.asarray(p.e_j, np.float64)
    source = w.source_p_pu * u.s_base_va if source_p_w is None else source_p_w
    period = np.zeros(w.horizon)
    if rules.prices is not None:  # the period money alone: no terminal term
        period = monetary_costs(rules.prices, w.dt_s, source, np.sum(p_ch + p_dis, axis=1),
                                p.p_w[:, u.dg], rules.value_eur_per_mwh,
                                np.zeros(u.bess.size)).period_eur  # fmt: skip
    return WindowPlan(
        rules=rules, state_ids=rules.states, dt_s=w.dt_s, source_p_w=source, bess_p_w=bess_p,
        bess_q_var=p.q_var[:, u.bess], p_ch_w=p_ch, p_dis_w=p_dis, dg_p_w=p.p_w[:, u.dg], e_j=e,
        period_eur=period, bess_names=tuple(u.names[i] for i in u.bess),
        dg_names=tuple(u.names[i] for i in u.dg),
    )  # fmt: skip


def _split(p: PlanPrediction, u: _Units) -> tuple[FloatArray, FloatArray]:
    """The storage units' charge and discharge powers (W), predicted or the net power's parts."""
    bess = p.p_w[:, u.bess]
    p_ch = np.maximum(-bess, 0.0) if p.p_ch_w is None else np.asarray(p.p_ch_w, np.float64)
    p_dis = np.maximum(bess, 0.0) if p.p_dis_w is None else np.asarray(p.p_dis_w, np.float64)
    return p_ch, p_dis


def _dispatch(dp: FloatArray, dq: FloatArray, s: float) -> DispatchErrors:
    return DispatchErrors(ErrorSummary.of(dp), ErrorSummary.of(dq), ErrorSummary.of(dp / s),
                          ErrorSummary.of(dq / s))  # fmt: skip


def _money(rules: WindowRules, w: PlannedWindowGraph, u: _Units, p: PlanPrediction,
           source: FloatArray, e: FloatArray) -> float:  # fmt: skip
    """The prediction's money (EUR) at the source power ``source`` and energy ``e``."""
    if rules.prices is None:
        return math.nan
    p_ch, p_dis = _split(p, u)
    gained = e[-1] - e[0]
    return monetary_costs(rules.prices, w.dt_s, source, np.sum(p_ch + p_dis, axis=1),
                          p.p_w[:, u.dg], rules.value_eur_per_mwh, gained).cost_eur  # fmt: skip


def _score_window(w: PlannedWindowGraph, p: PlanPrediction, soc_max: float) -> PlanWindowScore:
    u = _units(w)
    h, s = w.horizon, u.s_base_va
    _check_shapes(p, h, u.kinds.size, u.bess.size)
    rules = _rules(w, u, soc_max)
    joint = _check_plan(_plan(rules, w, u, p, p.source_p_w))
    e = joint.e_rebuilt_j if p.e_j is None else np.asarray(p.e_j, np.float64)
    dp, dq = np.abs(p.p_w - w.p_pu * s), np.abs(p.q_var - w.q_pu * s)
    label = math.nan if w.cost_eur is None else w.cost_eur
    cost = math.nan if p.source_p_w is None else _money(rules, w, u, p, p.source_p_w, e)
    return PlanWindowScore(
        run_id=w.run_id, network_id=w.network_id, variant_id=w.variant_id,
        trajectory_id=w.trajectory_id, window_id=w.window_id, horizon=h,
        dispatch=_dispatch(dp, dq, s),
        by_kind={k: _dispatch(dp[:, u.kinds == k], dq[:, u.kinds == k], s) for k in DER_ORDER
                 if np.any(u.kinds == k)},
        joint_feasible=joint.ok, first_failure=_failure(joint),
        check_excesses={c: float(np.max(joint.excess[c], initial=0.0)) for c in PLAN_CHECKS},
        energy=_energy(e, w) if u.bess.size else None,
        source_p_mae_w=math.nan if p.source_p_w is None
        else float(np.mean(np.abs(p.source_p_w - w.source_p_pu * s))),
        predicted_cost_eur=cost, label_cost_eur=label, cost_gap_eur=cost - label,
        cost_gap_rel=(cost - label) / max(abs(label), 1.0),
        label_replay_status=w.replay_status,
    )  # fmt: skip


def _failure(joint: JointChecks) -> str | None:
    first = joint.first_failure
    return None if first is None else str(first)


def _energy(e: FloatArray, w: PlannedWindowGraph) -> PlanEnergyErrors:
    err = np.abs(e - w.e_planned_j)
    frac = err / np.maximum(w.e_hi_j[0] - w.e_lo_j[0], np.finfo(float).tiny)
    return PlanEnergyErrors(float(err.mean()), float(err.max()), float(frac.mean()),
                            float(frac.max()))  # fmt: skip


def _windows(
    root: Path, predictions: Iterable[PlanPrediction], run_id: str | None, only_verified: bool,
    splits: pa.Table | Path | None, split: str | None,
) -> tuple[WindowGraphDataset, list[tuple[PlanPrediction, PlannedWindowGraph]], float]:  # fmt: skip
    """The selected windows with their predictions (module docstring) and the manifest's
    ``scenarios.storage.soc_max``."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    ds = WindowGraphDataset(root, run_id=run_id, only_verified=only_verified, splits=splits,
                            split=split)  # fmt: skip
    given: dict[WindowKey, PlanPrediction] = {}
    for p in predictions:
        if p.key in given:
            raise ValueError(f"repeated window prediction {p.key}")
        given[p.key] = p
    pairs, missing = [], []
    for w in ds:
        key = (w.run_id, w.network_id, w.variant_id, w.trajectory_id, w.window_id)
        if key in given:
            pairs.append((given[key], w))
        elif splits is not None or split is not None:
            missing.append(key)
    if missing:
        raise ValueError(f"no prediction for windows {missing[:5]} ({len(missing)})")
    if not pairs:
        raise ValueError(f"{root}: no planned window to evaluate")
    storage = (ds.graphs.reader.manifest.config.get("scenarios") or {}).get("storage") or {}
    soc_max = float(storage.get("soc_max", 1.0))
    if not soc_max > 0:
        raise ValueError(f"{root}: scenarios.storage.soc_max must be positive, got {soc_max}")
    return ds, pairs, soc_max


def evaluate_plan_predictions(
    root: Path,
    predictions: Iterable[PlanPrediction],
    *,
    run_id: str | None = None,
    only_verified: bool = True,
    splits: pa.Table | Path | None = None,
    split: str | None = None,
) -> PlanEvaluationReport:
    """Score ``predictions`` against the planned windows of ``root`` without the engine (module
    docstring). ``ValueError`` on an unknown ``split``, a table of several splits without
    ``split``, a repeated prediction, a selected window without one, arrays of the wrong shape
    or a run whose storage efficiencies the manifest does not declare."""
    _, pairs, soc_max = _windows(root, predictions, run_id, only_verified, splits, split)
    return _report(split, [_score_window(w, p, soc_max) for p, w in pairs], pairs)


def evaluate_plan_opendss(
    root: Path,
    predictions: Iterable[PlanPrediction],
    hold_of: HoldOf,
    *,
    run_id: str | None = None,
    only_verified: bool = True,
    splits: pa.Table | Path | None = None,
    split: str | None = None,
    tol_pu: float = TOLERANCE_PU,
) -> PlanEvaluationReport:
    """:func:`evaluate_plan_predictions` with every period's AC power flow in OpenDSS (module
    docstring): ``hold_of(key)`` gives the window's :data:`~gridfm_datakit_distr.opf.
    plan_verify.Hold`, each period's engine context. ``ValueError`` also when a period's output
    has no verified OPF label or a unit of the window is not one of its controls."""
    ds, pairs, soc_max = _windows(root, predictions, run_id, only_verified, splits, split)
    reader = ds.graphs.reader
    scores = []
    for p, w in pairs:
        base = _score_window(w, p, soc_max)
        stages, source_p = _stages(reader, w, p, hold_of(p.key), tol_pu)
        u = _units(w)
        rules = _rules(w, u, soc_max)
        joint = _check_plan(_plan(rules, w, u, p, source_p))
        e = joint.e_rebuilt_j if p.e_j is None else np.asarray(p.e_j, np.float64)
        cost = _money(rules, w, u, p, source_p, e) if np.all(np.isfinite(source_p)) else math.nan
        staged = all(s.feasible for s in stages)
        scores.append(replace(
            base, stages=stages, stage_feasible=staged,
            full_feasible=staged and base.joint_feasible,
            predicted_cost_eur=cost, cost_gap_eur=cost - base.label_cost_eur,
            cost_gap_rel=(cost - base.label_cost_eur) / max(abs(base.label_cost_eur), 1.0),
        ))  # fmt: skip
    return _report(split, scores, pairs)


def _stages(
    reader: DatasetReader, w: PlannedWindowGraph, p: PlanPrediction, hold: Hold, tol_pu: float
) -> tuple[tuple[OPFScenarioEvaluation, ...], FloatArray]:
    """Each period's AC evaluation and solved source power (W; NaN without a power flow)."""
    from gridfm_datakit_distr.opf.verify import solved_dispatch  # needs the engine

    sids = [g.scenario_id for g in w.graphs]
    specs = OPFScenarioSpec.from_dataset(reader, sids)
    u = _units(w)
    variant = reader.variant(w.variant_id)
    names = {
        name: i for i, name in enumerate(variant.model.elements[e].name for e in u.element_idx)
    }
    out, source_p = [], np.full(w.horizon, np.nan)
    for k, sc in enumerate(reader.scenarios(sids)):
        spec, model = specs[sc.scenario_id], reader.state_model(sc)
        unknown = set(spec.names) ^ set(names)
        if unknown:
            raise ValueError(f"window {p.key} period {k}: units {sorted(unknown)[:3]} are not "
                             "both the window's and the OPF's")  # fmt: skip
        cols = {kind: [names[n] for n in spec.controls.names_of(kind)] for kind in DER_ORDER}
        bess = replace(spec.controls.bess, p_avail_w=p.p_w[k, cols["bess"]],
                       q_max_var=w.q_max_pu[k, cols["bess"]] * u.s_base_va)  # fmt: skip
        spec = replace(
            spec,
            controls=replace(
                spec.controls,
                bess=UnitBounds(
                    p_avail_w=bess.p_avail_w, s_rated_va=bess.s_rated_va, q_max_var=bess.q_max_var
                ),
            ),
        )
        d = OPFDispatch(**{f"{kind}_{x}": a[k, cols[kind]] for kind in DER_ORDER
                           for x, a in (("p_w", p.p_w), ("q_var", p.q_var))})  # fmt: skip
        source = live_source(model, Source(nodes=variant.source_nodes, y_s=variant.y_s,
                                           e_v=variant.e_v))  # fmt: skip
        with hold(k) as ctx, solved_dispatch(ctx, model, spec.names, d.p_w, d.q_var) as solved:
            pass
        if solved is None:
            out.append(_score(model, source, spec, d, None, False, tol_pu))
            continue
        v, report = solved
        out.append(_score(model, source, spec, d, v, report.passes(), tol_pu))
        source_p[k] = source_active_power(
            source,
            v,
            spec.source_v_pu,
            spec.source_u2,
            spec.source_u2_angle_rad,
            at=spec.source_power_at,
        )
    return tuple(out), source_p


def _report(
    split: str | None, scores: Sequence[PlanWindowScore],
    pairs: Sequence[tuple[PlanPrediction, PlannedWindowGraph]],
) -> PlanEvaluationReport:  # fmt: skip
    def rate(flags: Sequence[bool | None]) -> float:
        known = [f for f in flags if f is not None]
        return float(np.mean(known)) if known else math.nan

    errors: dict[str, list[tuple[FloatArray, FloatArray, float]]] = {"all": []}
    for p, w in pairs:
        u = _units(w)
        dp, dq = np.abs(p.p_w - w.p_pu * u.s_base_va), np.abs(p.q_var - w.q_pu * u.s_base_va)
        errors["all"].append((dp, dq, u.s_base_va))
        for k in DER_ORDER:
            if np.any(u.kinds == k):
                errors.setdefault(k, []).append((dp[:, u.kinds == k], dq[:, u.kinds == k],
                                                 u.s_base_va))  # fmt: skip
    pooled = {k: _pool(v) for k, v in errors.items()}
    stages = [s for w in scores for s in (w.stages or ())]
    ac = {name: max((getattr(s, name) for s in stages), default=math.nan)
          for name in ("voltage_excess_pu", "transformer_excess_pu", "line_excess_pu",
                       "inverter_excess_pu", "control_bound_excess_pu")}  # fmt: skip
    gaps = [s.cost_gap_rel for s in scores if not math.isnan(s.cost_gap_rel)]
    return PlanEvaluationReport(
        split=split, n_windows=len(scores),
        joint_feasibility_rate=rate([s.joint_feasible for s in scores]),
        stage_feasibility_rate=rate([s.stage_feasible for s in scores]),
        full_feasibility_rate=rate([s.full_feasible for s in scores]),
        check_excesses={c: max(s.check_excesses[c] for s in scores) for c in PLAN_CHECKS},
        ac_excesses=ac, dispatch=pooled.pop("all"), by_kind=pooled,
        energy=_pool_energy([s.energy for s in scores if s.energy is not None]),
        cost_gap_rel=ValueSummary.of(gaps),
        label_replay_status=dict(Counter(str(s.label_replay_status) for s in scores)),
        by_window={s.key: s for s in scores},
    )  # fmt: skip


def _pool(parts: Sequence[tuple[FloatArray, FloatArray, float]]) -> DispatchErrors:
    def cat(i: int, per_unit: bool) -> FloatArray:
        return np.concatenate([np.ravel(x[i]) / (x[2] if per_unit else 1.0) for x in parts])

    return DispatchErrors(ErrorSummary.of(cat(0, False)), ErrorSummary.of(cat(1, False)),
                          ErrorSummary.of(cat(0, True)), ErrorSummary.of(cat(1, True)))  # fmt: skip


def _pool_energy(parts: Sequence[PlanEnergyErrors]) -> PlanEnergyErrors | None:
    """The windows' energy errors: means of their MAEs, largest of their maxima."""
    if not parts:
        return None
    return PlanEnergyErrors(float(np.mean([e.mae_j for e in parts])),
                            max(e.max_j for e in parts),
                            float(np.mean([e.mae_frac for e in parts])),
                            max(e.max_frac for e in parts))  # fmt: skip


def zero_action_predictions(windows: Iterable[PlannedWindowGraph]) -> list[PlanPrediction]:
    """The reference dispatch of each window (module docstring)."""
    out = []
    for w in windows:
        u = _units(w)
        s = u.s_base_va
        renewable = np.isin(u.kinds, ["pv", "wind"])
        p = np.where(renewable, w.p_max_pu * s, np.where(u.kinds == "dg", w.p_min_pu * s, 0.0))
        out.append(PlanPrediction(run_id=w.run_id, network_id=w.network_id,
                                  variant_id=w.variant_id, trajectory_id=w.trajectory_id,
                                  window_id=w.window_id, p_w=p,
                                  q_var=np.zeros_like(p)))  # fmt: skip
    return out


def evaluate_plans_zero_action_baseline(
    root: Path,
    *,
    run_id: str | None = None,
    only_verified: bool = True,
    splits: pa.Table | Path | None = None,
    split: str | None = None,
) -> PlanEvaluationReport:
    """:func:`evaluate_plan_predictions` of :func:`zero_action_predictions` on the selected
    windows (every one with neither ``splits`` nor ``split``)."""
    ds = WindowGraphDataset(root, run_id=run_id, only_verified=only_verified, splits=splits,
                            split=split)  # fmt: skip
    return evaluate_plan_predictions(root, zero_action_predictions(ds), run_id=run_id,
                                     only_verified=only_verified, splits=splits,
                                     split=split)  # fmt: skip


def compare_plan_reports(
    candidate: PlanEvaluationReport, baseline: PlanEvaluationReport, *, tie_tol_pu: float = 0.0
) -> PlanComparison:
    """Pair ``candidate`` with ``baseline`` window by window (:class:`PlanComparison`).
    ``ValueError`` unless both scored the same windows."""
    a, b = candidate.by_window, baseline.by_window
    if a.keys() != b.keys():
        raise ValueError("the reports scored different windows")
    deltas = {k: a[k].dispatch.p_pu.mae - b[k].dispatch.p_pu.mae for k in sorted(a)}
    d = np.asarray(list(deltas.values()), dtype=np.float64)
    fa = {k for k in a if a[k].joint_feasible}
    fb = {k for k in b if b[k].joint_feasible}
    return PlanComparison(
        n_windows=len(deltas), wins=int(np.sum(d < -tie_tol_pu)),
        ties=int(np.sum(np.abs(d) <= tie_tol_pu)), losses=int(np.sum(d > tie_tol_pu)),
        delta_p_mae_pu=ValueSummary.of(d), both_feasible=len(fa & fb),
        candidate_only_feasible=len(fa - fb), baseline_only_feasible=len(fb - fa), deltas=deltas,
    )  # fmt: skip
