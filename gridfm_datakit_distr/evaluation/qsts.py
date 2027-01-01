"""QSTS trajectory evaluation: a model's rollout of QSTS trajectories scored against the dataset.

A prediction (:class:`QstsTrajectoryPrediction`) names a trajectory ``(network_id, variant_id,
trajectory_id)`` and holds, per output step ``step_idx``, the node voltages (V, SI, the variant's
node order, as :func:`~gridfm_datakit_distr.evaluation.metrics.evaluate_pf_scenario` takes them)
and optionally the interval energies and the storage units' energy at the step's end; per
trajectory, optionally, its discrete control events.

The steps scored are the outputs with a power-flow label of the trajectories selected: those of
``split`` in ``splits`` (a table of several splits needs ``split``,
:func:`~gridfm_datakit_distr.io.splits.select_scenarios` ``one_split``; ``split`` alone is refused
on a QSTS dataset, whose hash split would mix correlated steps) or, with neither, every trajectory
predicted. A selected step without a prediction is an error; a predicted trajectory outside the
selection is ignored. A snapshot dataset (no ``trajectories/paths``) is refused.

Per trajectory (:class:`QstsTrajectoryScore`):

- ``pf``: :func:`~gridfm_datakit_distr.evaluation.metrics.aggregate_pf` of its steps: customer,
  phase and neutral voltage errors, VUF, violation detection;
- ``violation_duration``: per category of :data:`~gridfm_datakit_distr.evaluation.metrics.
  VIOLATIONS`, the steps and seconds (``duration_s``) in violation, true and predicted;
- ``peak``: the largest voltage excess over the OPF's bounds (pu,
  :func:`~gridfm_datakit_distr.opf.constraints.voltage_excess_pu`) and the largest transformer or
  line loading (1 at the rating) over the trajectory, true and predicted;
- ``energy``: ``energy_source_j`` and ``energy_losses_j`` against ``scenarios/scenario_meta``;
- ``storage``: the energy after each step against ``trajectories/storage.e_after_j`` (J, and as a
  fraction of capacity ``e_after_j / soc``);
- ``events``: predicted ``(engine_time_s, device, reason)`` against ``trajectories/events``, both
  kept inside the scored steps' intervals ``(t - duration_s, t]``, ``t = warmup_steps *
  input_step_s + elapsed_s`` (engine clock); per ``(device, reason)`` the pairs within
  ``event_tol_s`` (default: the trajectory's ``output_step_s``) matched nearest first, one to one:
  a match is a true positive, an unmatched prediction a false positive, an unmatched truth a false
  negative.

Rollout drift (:class:`HorizonBinSummary`): the steps binned by their offset ``h = step_idx`` from
the trajectory's start on ``horizon_edges`` ``e_0 < ... < e_k``: ``[0, e_0)``, ..., ``[e_k, inf)``.

:func:`evaluate_qsts_persistence` is the reference floor: each step predicted by the truth of the
previous labelled step (``previous_step``) or of the trajectory's first labelled step
(``initial_step``), the rollout's initial condition, which both predict exactly.
:func:`compare_qsts_reports` pairs two reports trajectory by trajectory.

Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.config.schema import resolve_v_nev_max_v
from gridfm_datakit_distr.evaluation.metrics import (
    VIOLATIONS,
    ConfusionCounts,
    PFMetrics,
    PFScenarioEvaluation,
    ValueSummary,
    aggregate_pf,
    evaluate_pf_scenario,
    to_plain,
)
from gridfm_datakit_distr.evaluation.splits import SPLITS, select_scenarios
from gridfm_datakit_distr.io.reader import DatasetReader, read_table, read_table_or_none
from gridfm_datakit_distr.opf.constraints import (
    line_loadings,
    transformer_loadings,
    voltage_excess_pu,
)
from gridfm_datakit_distr.opf.support import (
    ModelConstraints,
    TrafoThermalMode,
    model_constraints,
    thermal_mode_of,
)
from gridfm_datakit_distr.views.factor_graph import FactorGraph, denormalize_v

FloatArray = NDArray[np.float64]
TrajectoryKey = tuple[str, str, int]
"""``(network_id, variant_id, trajectory_id)``."""
PredictedEvent = tuple[float, str, str]
"""``(engine_time_s, device, reason)``, as a ``trajectories/events`` row."""
PersistenceMode = Literal["previous_step", "initial_step"]
DEFAULT_HORIZON_EDGES = (1, 4, 12, 24, 96)
_KEY = ("network_id", "variant_id", "trajectory_id")
_META = ["scenario_id", *_KEY, "step_idx", "elapsed_s", "duration_s", "energy_source_j",
         "energy_losses_j"]  # fmt: skip
Row = dict[str, Any]


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class QstsStepPrediction:
    """One rollout step: node voltages (V) and, NaN or empty when not predicted, the interval's
    source and loss energies (J) and each storage unit's energy at its end (J, by
    ``element_idx``)."""

    step_idx: int
    v_complex: NDArray[np.complex128]
    energy_source_j: float = math.nan
    energy_losses_j: float = math.nan
    storage_e_after_j: Mapping[int, float] = field(default_factory=dict)

    @classmethod
    def from_factor_graph(
        cls, graph: FactorGraph, v_pu: FloatArray, **optional: Any
    ) -> QstsStepPrediction:
        """The step of ``graph`` (a QSTS output) at per-unit voltages ``(N, 2)`` (re, im),
        denormalized by the graph's node bases; ``optional``: the other fields."""
        if graph.step_idx is None:
            raise ValueError(f"scenario {graph.scenario_id} is not a QSTS output")
        return cls(step_idx=graph.step_idx, v_complex=denormalize_v(graph, v_pu), **optional)


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class QstsTrajectoryPrediction:
    """A rollout of one trajectory; ``events`` None: events not predicted (not scored)."""

    network_id: str
    variant_id: str
    trajectory_id: int
    steps: Sequence[QstsStepPrediction]
    events: Sequence[PredictedEvent] | None = None

    @property
    def key(self) -> TrajectoryKey:
        return self.network_id, self.variant_id, self.trajectory_id


@dataclass(frozen=True, slots=True)
class ViolationDuration:
    """Steps and seconds in violation of one category, true and predicted, and the per-step
    detection counts; ``error_s`` is ``pred_s - true_s``."""

    true_steps: int = 0
    pred_steps: int = 0
    true_s: float = 0.0
    pred_s: float = 0.0
    counts: ConfusionCounts = field(default_factory=ConfusionCounts)

    @property
    def error_s(self) -> float:
        return self.pred_s - self.true_s

    def __add__(self, o: ViolationDuration) -> ViolationDuration:
        return ViolationDuration(self.true_steps + o.true_steps, self.pred_steps + o.pred_steps,
                                 self.true_s + o.true_s, self.pred_s + o.pred_s,
                                 self.counts + o.counts)  # fmt: skip


@dataclass(frozen=True, slots=True)
class PeakExcursion:
    """Largest voltage excess (pu) and transformer or line loading (1 at the rating) over a
    trajectory, true and predicted (NaN from a NaN prediction)."""

    true_v_excess_pu: float
    pred_v_excess_pu: float
    true_loading: float
    pred_loading: float


@dataclass(frozen=True, slots=True)
class EnergyErrors:
    """Interval energies over ``n`` steps: MAE (J) and ``sum |error| / sum |true|`` (NaN when the
    truth sums to 0) of the source's and the losses' energy."""

    n: int
    source_mae_j: float
    source_rel: float
    losses_mae_j: float
    losses_rel: float


@dataclass(frozen=True, slots=True)
class StorageErrors:
    """Energy after each step over ``n`` (step, unit) pairs: MAE and largest error (J), and as a
    fraction of the unit's capacity (NaN without a positive ``soc``)."""

    n: int
    e_mae_j: float
    e_max_j: float
    soc_mae: float
    soc_max: float


@dataclass(frozen=True, slots=True)
class EventScore:
    """Matched (tp), spurious (fp) and missed (fn) events, the mean ``|dt|`` (s) of the matched
    ones (NaN without) and, at the top level, the same per ``reason``."""

    counts: ConfusionCounts
    timing_mae_s: float
    by_reason: dict[str, EventScore] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class QstsTrajectoryScore:
    """One trajectory's scores (module docstring); None where not predicted."""

    network_id: str
    variant_id: str
    trajectory_id: int
    n_steps: int
    pf: PFMetrics
    violation_duration: dict[str, ViolationDuration]
    peak: PeakExcursion
    energy: EnergyErrors | None
    storage: StorageErrors | None
    events: EventScore | None


@dataclass(frozen=True, slots=True)
class HorizonBinSummary:
    """One horizon bin's steps: customer magnitude MAE and 95th percentile (pu), neutral
    magnitude MAE (pu) and VUF MAE, pooled over their pairs, nodes and buses (NaN without)."""

    label: str
    n_steps: int
    customer_v_mae_pu: float
    customer_v_p95_pu: float
    neutral_v_mae_pu: float
    vuf_mae: float


@dataclass(frozen=True, slots=True)
class QstsEvaluationReport:
    """A rollout's evaluation: micro (``overall``, every step pooled), macro (the unweighted mean
    of the trajectories' customer magnitude MAE), per network, trajectory and horizon bin, and the
    pooled durations, peak errors (mean over trajectories of ``|pred - true|``), energies,
    storage and events (None where not predicted)."""

    split: str | None
    n_trajectories: int
    n_steps: int
    overall: PFMetrics
    macro_customer_vm_mae_pu: float
    by_network: dict[str, PFMetrics]
    by_trajectory: dict[TrajectoryKey, QstsTrajectoryScore]
    by_horizon: tuple[HorizonBinSummary, ...]
    violation_duration: dict[str, ViolationDuration]
    peak_v_excess_mae_pu: float
    peak_loading_mae: float
    energy: EnergyErrors | None
    storage: StorageErrors | None
    events: EventScore | None

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values (NaN where undefined); ``by_trajectory`` a list."""
        out = to_plain(self)
        assert isinstance(out, dict)
        out["by_trajectory"] = [to_plain(s) for s in self.by_trajectory.values()]
        out["by_horizon"] = [to_plain(b) for b in self.by_horizon]
        return out


@dataclass(frozen=True, slots=True)
class QstsComparison:
    """Two reports of the same trajectories: per trajectory the candidate's customer magnitude
    MAE minus the baseline's (pu, negative when the candidate is better), their distribution and
    the candidate's wins, ties (``|delta| <= tie_tol_pu``) and losses."""

    n_trajectories: int
    wins: int
    ties: int
    losses: int
    delta_customer_vm_mae_pu: ValueSummary
    deltas: dict[TrajectoryKey, float]

    def to_dict(self) -> dict[str, Any]:
        out = to_plain(self)
        assert isinstance(out, dict)
        out["deltas"] = [[*k, d] for k, d in self.deltas.items()]
        return out


@dataclass(frozen=True, slots=True, eq=False)
class _Step:
    """A scored step: its ``scenario_meta`` row, prediction, evaluation and true and predicted
    voltage excess and loading."""

    row: Row
    pred: QstsStepPrediction
    ev: PFScenarioEvaluation
    peaks: tuple[float, float, float, float]


def evaluate_qsts(
    root: Path,
    predictions: Iterable[QstsTrajectoryPrediction],
    *,
    splits: pa.Table | Path | None = None,
    split: str | None = None,
    event_tol_s: float | None = None,
    horizon_edges: Sequence[int] = DEFAULT_HORIZON_EDGES,
) -> QstsEvaluationReport:
    """Score ``predictions`` against the QSTS dataset at ``root`` (module docstring).
    ``ValueError`` on a snapshot dataset, an unknown ``split``, a table of several splits without
    ``split``, a repeated trajectory or step, a selected step without a prediction, a storage
    prediction for a unit the trajectory lacks, or bad ``horizon_edges``."""
    labels = _bin_labels(horizon_edges)
    reader, _, meta = _reader(root, splits, split)
    given: dict[TrajectoryKey, QstsTrajectoryPrediction] = {}
    for p in predictions:
        if p.key in given:
            raise ValueError(f"repeated trajectory prediction {p.key}")
        given[p.key] = p
    rows = _trajectories(meta)
    if splits is None and split is None:
        rows = {k: v for k, v in rows.items() if k in given}
    missing = sorted(set(rows) - set(given))
    if missing:
        raise ValueError(f"no prediction for trajectories {missing[:5]} ({len(missing)})")
    if not rows:
        raise ValueError(f"{root}: no trajectory to evaluate")
    scored = {k: _score_steps(reader, rows[k], given[k]) for k in sorted(rows)}
    tables = {n: _table(root, f"trajectories/{n}") for n in ("storage", "events", "paths")}
    errors = {k: _storage_errors(k, steps, tables["storage"]) for k, steps in scored.items()}
    by_trajectory = {k: _trajectory(k, steps, given[k].events, errors[k], tables, event_tol_s)
                     for k, steps in scored.items()}  # fmt: skip
    every = [s for steps in scored.values() for s in steps]
    scores = list(by_trajectory.values())
    maes = [m for t in scores if not math.isnan(m := t.pf.customer_vm_pu.mae)]
    events = [t.events for t in scores if t.events is not None]
    peak = np.array([[t.peak.pred_v_excess_pu - t.peak.true_v_excess_pu,
                      t.peak.pred_loading - t.peak.true_loading] for t in scores])  # fmt: skip
    return QstsEvaluationReport(
        split=split, n_trajectories=len(scored), n_steps=len(every),
        overall=aggregate_pf(s.ev for s in every),
        macro_customer_vm_mae_pu=math.fsum(maes) / len(maes) if maes else math.nan,
        by_network={n: aggregate_pf(s.ev for s in every if s.row["network_id"] == n)
                    for n in sorted({k[0] for k in scored})},
        by_trajectory=by_trajectory, by_horizon=_horizon(every, horizon_edges, labels),
        violation_duration={c: sum((t.violation_duration[c] for t in scores), ViolationDuration())
                            for c in VIOLATIONS},
        peak_v_excess_mae_pu=float(np.mean(np.abs(peak[:, 0]))),
        peak_loading_mae=float(np.mean(np.abs(peak[:, 1]))), energy=_energy(every),
        storage=_storage([e for errs in errors.values() for e in errs]),
        events=_pool_events(events) if events else None,
    )  # fmt: skip


def _reader(
    root: Path, splits: pa.Table | Path | None, split: str | None
) -> tuple[DatasetReader, pa.Table, pa.Table]:
    """The dataset's reader and the ``scenario_meta`` rows of its labelled outputs, all and
    selected."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    if _table(root, "trajectories/paths") is None:
        raise ValueError(f"{root}: a snapshot dataset (no trajectories/paths): nothing to roll out")
    reader = DatasetReader(root)
    keep = reader.labelled_ids("pf")
    meta = read_table(root / "scenarios" / "scenario_meta", columns=_META)
    meta = meta.filter(
        pc.and_(
            pc.is_valid(meta["trajectory_id"]),
            pc.is_in(meta["scenario_id"], pa.array(keep, pa.int64())),
        )
    )
    if splits is None and split is None:
        return reader, meta, meta
    chosen = select_scenarios(reader, "pf", splits, split, one_split=True)
    return reader, meta, meta.filter(pc.is_in(meta["scenario_id"], pa.array(chosen, pa.int64())))


def _table(root: Path, name: str) -> pa.Table | None:
    table = read_table_or_none(root / name)
    return table if table is not None and table.num_rows else None


def _trajectories(meta: pa.Table) -> dict[TrajectoryKey, list[Row]]:
    """The rows of each trajectory, by step."""
    out: dict[TrajectoryKey, list[Row]] = defaultdict(list)
    for r in meta.to_pylist():
        out[(r["network_id"], r["variant_id"], int(r["trajectory_id"]))].append(r)
    return {k: sorted(v, key=lambda r: int(r["step_idx"])) for k, v in out.items()}


def _of_trajectory(table: pa.Table | None, key: TrajectoryKey) -> list[Row]:
    if table is None:
        return []
    mask = [k == key for k in zip(*(table[c].to_pylist() for c in _KEY), strict=True)]
    return list(table.filter(pa.array(mask, pa.bool_())).to_pylist())


def _score_steps(
    reader: DatasetReader, rows: list[Row], p: QstsTrajectoryPrediction
) -> list[_Step]:
    # shortcut: every step's evaluation stays in memory; stream through aggregate_pf if too big
    steps: dict[int, QstsStepPrediction] = {}
    for s in p.steps:
        if s.step_idx in steps:
            raise ValueError(f"trajectory {p.key}: repeated step {s.step_idx}")
        steps[s.step_idx] = s
    config = reader.manifest.config
    limits = config["networks"]["voltage_limits"]
    vmin, vmax = float(limits["vmin_pu"]), float(limits["vmax_pu"])
    v_nev, mode = resolve_v_nev_max_v(limits.get("v_nev_max_v")), thermal_mode_of(config)
    by_id = {int(r["scenario_id"]): r for r in rows}
    out = []
    for sc in reader.scenarios(list(by_id)):
        row = by_id[sc.scenario_id]
        pred = steps.get(int(row["step_idx"]))
        if pred is None:
            raise ValueError(f"trajectory {p.key}: no prediction for step {row['step_idx']}")
        model = reader.state_model(sc)
        ev = evaluate_pf_scenario(sc, pred.v_complex, vmin, vmax, model_at_state=model,
                                  trafo_thermal_mode=mode)  # fmt: skip
        c = model_constraints(model, vmin, vmax, v_nev)
        assert sc.v is not None  # labelled
        (tv, tl), (pv, pl) = _peaks(c, sc.v, mode), _peaks(c, pred.v_complex, mode)
        out.append(_Step(row, pred, ev, (tv, pv, tl, pl)))
    return sorted(out, key=lambda s: int(s.row["step_idx"]))


def _peaks(c: ModelConstraints, v: ArrayLike, mode: TrafoThermalMode) -> tuple[float, float]:
    """The voltage excess (pu) and the largest transformer or line loading at ``v`` (V)."""
    v = np.asarray(v, dtype=np.complex128)
    ex = voltage_excess_pu(v, c.pairs, c.vpn_lo_v, c.vpn_hi_v, c.vpn_nominal_v)
    load = [*transformer_loadings(c.transformers, v, mode).values(),
            *line_loadings(c.lines, v).values()]  # fmt: skip
    return ex, float(np.max(np.asarray(load, dtype=np.float64), initial=0.0))


def _durations(steps: Sequence[_Step]) -> dict[str, ViolationDuration]:
    out = dict.fromkeys(VIOLATIONS, ViolationDuration())
    for s in steps:
        d = float(s.row["duration_s"] or 0)
        for c in VIOLATIONS:
            a, p = s.ev.actual[c], s.ev.predicted[c]
            if a is not None and p is not None:
                out[c] += ViolationDuration(int(a), int(p), d * a, d * p, ConfusionCounts.of(p, a))
    return out


def _energy(steps: Sequence[_Step]) -> EnergyErrors | None:
    """The interval energies of the steps with a finite prediction of either."""
    x = np.asarray([(s.pred.energy_source_j, _nan(s.row["energy_source_j"]),
                     s.pred.energy_losses_j, _nan(s.row["energy_losses_j"])) for s in steps],
                   dtype=np.float64).reshape(-1, 4)  # fmt: skip
    x = x[np.isfinite(x[:, 0]) | np.isfinite(x[:, 2])]
    if not x.size:
        return None

    def of(pred: FloatArray, true: FloatArray) -> tuple[float, float]:
        e, total = np.abs(pred - true), float(np.sum(np.abs(true)))
        return float(e.mean()), float(e.sum()) / total if total > 0 else math.nan

    return EnergyErrors(int(x.shape[0]), *of(x[:, 0], x[:, 1]), *of(x[:, 2], x[:, 3]))


def _storage_errors(
    key: TrajectoryKey, steps: Sequence[_Step], table: pa.Table | None
) -> list[tuple[float, float]]:
    """Each predicted (step, unit) energy's absolute error (J) and fraction of capacity."""
    truth = {(int(r["step_idx"]), int(r["element_idx"])): r
             for r in _of_trajectory(table, key) if r["step_idx"] is not None}  # fmt: skip
    units = {u for _, u in truth}
    out = []
    for s in steps:
        for u, e in s.pred.storage_e_after_j.items():
            if u not in units:
                raise ValueError(f"trajectory {key}: no storage unit {u}")
            r = truth.get((int(s.row["step_idx"]), u))
            if r is not None:
                err = abs(float(e) - float(r["e_after_j"]))
                out.append((err, err * r["soc"] / r["e_after_j"] if r["soc"] > 0 else math.nan))
    return out


def _storage(errors: Sequence[tuple[float, float]]) -> StorageErrors | None:
    if not errors:
        return None
    e = np.asarray(errors, dtype=np.float64)
    soc = e[np.isfinite(e[:, 1]), 1]
    return StorageErrors(int(e.shape[0]), float(e[:, 0].mean()), float(e[:, 0].max()),
                         float(soc.mean()) if soc.size else math.nan,
                         float(soc.max()) if soc.size else math.nan)  # fmt: skip


def match_events(
    true_events: Sequence[PredictedEvent], predicted: Sequence[PredictedEvent], tol_s: float
) -> EventScore:
    """Events matched per ``(device, reason)``: every pair within ``tol_s`` (s), nearest first,
    each event at most once (module docstring)."""
    if not (math.isfinite(tol_s) and tol_s >= 0):
        raise ValueError(f"event tolerance must be finite and >= 0, got {tol_s}")
    groups: dict[tuple[str, str], tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for i, events in enumerate((true_events, predicted)):
        for t, device, reason in events:
            groups[(device, reason)][i].append(float(t))
    parts: dict[str, list[tuple[int, int, list[float]]]] = defaultdict(list)
    for (_, reason), (ts, ps) in groups.items():
        pairs = sorted((abs(a - b), i, j) for i, a in enumerate(ts) for j, b in enumerate(ps)
                       if abs(a - b) <= tol_s)  # fmt: skip
        used_t, used_p, dts = set(), set(), []
        for dt, i, j in pairs:
            if i not in used_t and j not in used_p:
                used_t.add(i)
                used_p.add(j)
                dts.append(dt)
        parts[reason].append((len(ps) - len(dts), len(ts) - len(dts), dts))

    def score(of: Sequence[tuple[int, int, list[float]]]) -> EventScore:
        dts = [d for *_, ds in of for d in ds]
        counts = ConfusionCounts(len(dts), sum(p[0] for p in of), sum(p[1] for p in of))
        return EventScore(counts, math.fsum(dts) / len(dts) if dts else math.nan)

    by_reason = {r: score(of) for r, of in sorted(parts.items())}
    return replace(score([p for of in parts.values() for p in of]), by_reason=by_reason)


def _events(
    key: TrajectoryKey, steps: Sequence[_Step], predicted: Sequence[PredictedEvent],
    tables: Mapping[str, pa.Table | None], tol_s: float | None,
) -> EventScore:  # fmt: skip
    """The events of the scored steps' intervals (module docstring)."""
    (path,) = _of_trajectory(tables["paths"], key)
    t0 = int(path["warmup_steps"]) * int(path["input_step_s"])
    ends = [(t0 + int(s.row["elapsed_s"]), int(s.row["duration_s"])) for s in steps]

    def inside(t: float) -> bool:
        return any(b - d < t <= b for b, d in ends)

    truth = [(float(r["engine_time_s"]), str(r["device"]), str(r["reason"]))
             for r in _of_trajectory(tables["events"], key)]  # fmt: skip
    tol = float(path["output_step_s"]) if tol_s is None else tol_s
    return match_events([e for e in truth if inside(e[0])],
                        [e for e in predicted if inside(float(e[0]))], tol)  # fmt: skip


def _trajectory(
    key: TrajectoryKey, steps: list[_Step], events: Sequence[PredictedEvent] | None,
    storage: list[tuple[float, float]], tables: Mapping[str, pa.Table | None],
    event_tol_s: float | None,
) -> QstsTrajectoryScore:  # fmt: skip
    peaks = np.asarray([s.peaks for s in steps], dtype=np.float64)
    return QstsTrajectoryScore(
        network_id=key[0], variant_id=key[1], trajectory_id=key[2], n_steps=len(steps),
        pf=aggregate_pf(s.ev for s in steps), violation_duration=_durations(steps),
        peak=PeakExcursion(*(float(np.max(peaks[:, i])) for i in range(4))),
        energy=_energy(steps), storage=_storage(storage),
        events=None if events is None else _events(key, steps, events, tables, event_tol_s),
    )  # fmt: skip


def _nan(x: float | None) -> float:
    return math.nan if x is None else float(x)


def _bin_labels(edges: Sequence[int]) -> tuple[str, ...]:
    if not edges or edges[0] <= 0 or any(b <= a for a, b in pairwise(edges)):
        raise ValueError(f"horizon edges must be positive and increase strictly, got {edges}")
    return (*(f"h_{a}_{b}" for a, b in pairwise([0, *edges])), f"h_ge_{edges[-1]}")


def _horizon(
    steps: Iterable[_Step], edges: Sequence[int], labels: Sequence[str]
) -> tuple[HorizonBinSummary, ...]:
    bins: list[list[PFScenarioEvaluation]] = [[] for _ in labels]
    for s in steps:
        bins[bisect_right(edges, int(s.row["step_idx"]))].append(s.ev)

    def pooled(arrays: list[FloatArray]) -> FloatArray:
        return np.concatenate(arrays) if arrays else np.zeros(0)

    def mean(arrays: list[FloatArray]) -> float:
        x = pooled(arrays)
        return float(x.mean()) if x.size else math.nan

    return tuple(
        HorizonBinSummary(label, len(evs), mean([e.customer_vm for e in evs]),
                          ValueSummary.of(pooled([e.customer_vm for e in evs])).p95,
                          mean([e.neutral_vm for e in evs]), mean([e.vuf for e in evs]))
        for label, evs in zip(labels, bins, strict=True)
    )  # fmt: skip


def _pool_events(scores: Sequence[EventScore]) -> EventScore:
    """Several trajectories' event scores summed (timing MAE weighted by matches)."""

    def pool(parts: Sequence[EventScore]) -> EventScore:
        counts = sum((p.counts for p in parts), ConfusionCounts())
        timed = math.fsum(p.timing_mae_s * p.counts.tp for p in parts if p.counts.tp)
        return EventScore(counts, timed / counts.tp if counts.tp else math.nan)

    reasons = sorted({r for s in scores for r in s.by_reason})
    by = {r: pool([s.by_reason[r] for s in scores if r in s.by_reason]) for r in reasons}
    return replace(pool(scores), by_reason=by)


def evaluate_qsts_persistence(
    root: Path,
    *,
    splits: pa.Table | Path | None = None,
    split: str | None = None,
    mode: PersistenceMode = "previous_step",
    horizon_edges: Sequence[int] = DEFAULT_HORIZON_EDGES,
) -> QstsEvaluationReport:
    """:func:`evaluate_qsts` of the persistence baseline (module docstring) on the selected
    trajectories (every one with neither ``splits`` nor ``split``): voltages, interval energies
    and storage energies persisted, no events predicted."""
    if mode not in ("previous_step", "initial_step"):
        raise ValueError(f"mode must be 'previous_step' or 'initial_step', not {mode!r}")
    reader, labelled, meta = _reader(root, splits, split)
    every = _trajectories(labelled)
    storage = _table(root, "trajectories/storage")
    preds = []
    for key in _trajectories(meta):
        rows = every[key]  # every labelled step: a selected step's predecessor may be outside
        v = {sc.scenario_id: sc.v for sc in reader.scenarios([r["scenario_id"] for r in rows])}
        e_after: dict[int, dict[int, float]] = defaultdict(dict)
        for r in _of_trajectory(storage, key):
            if r["step_idx"] is not None:
                e_after[int(r["step_idx"])][int(r["element_idx"])] = float(r["e_after_j"])
        steps = []
        for i, r in enumerate(rows):
            src = rows[0] if mode == "initial_step" else rows[max(i - 1, 0)]
            truth = v[src["scenario_id"]]
            assert truth is not None  # labelled
            steps.append(QstsStepPrediction(
                step_idx=int(r["step_idx"]), v_complex=truth,
                energy_source_j=_nan(src["energy_source_j"]),
                energy_losses_j=_nan(src["energy_losses_j"]),
                storage_e_after_j=e_after.get(int(src["step_idx"]), {}),
            ))  # fmt: skip
        preds.append(QstsTrajectoryPrediction(network_id=key[0], variant_id=key[1],
                                              trajectory_id=key[2], steps=steps))  # fmt: skip
    return evaluate_qsts(root, preds, splits=splits, split=split, horizon_edges=horizon_edges)


def compare_qsts_reports(
    candidate: QstsEvaluationReport, baseline: QstsEvaluationReport, *, tie_tol_pu: float = 0.0
) -> QstsComparison:
    """Pair ``candidate`` with ``baseline`` trajectory by trajectory (:class:`QstsComparison`).
    ``ValueError`` unless both scored the same trajectories with the same numbers of steps."""
    a, b = candidate.by_trajectory, baseline.by_trajectory
    if a.keys() != b.keys() or any(a[k].n_steps != b[k].n_steps for k in a):
        raise ValueError("the reports scored different trajectories or steps")
    deltas = {k: a[k].pf.customer_vm_pu.mae - b[k].pf.customer_vm_pu.mae for k in sorted(a)}
    d = np.asarray(list(deltas.values()), dtype=np.float64)
    return QstsComparison(
        n_trajectories=len(deltas), wins=int(np.sum(d < -tie_tol_pu)),
        ties=int(np.sum(np.abs(d) <= tie_tol_pu)), losses=int(np.sum(d > tie_tol_pu)),
        delta_customer_vm_mae_pu=ValueSummary.of(d), deltas=deltas,
    )  # fmt: skip
