"""Statistics of a generated dataset.

The summary reads only the manifest and the scenario-level tables: units by status, scenarios by
power-flow status per network, solve times and the size on disk; each network's rated lines and
transformers (``variants/elements``); with OPF labels, a summary of ``opf/opf_meta`` per network
(no OPF dependency: it reads the table only).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.io.card import RatedCounts, rated_elements
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import check_parts, read_table_or_none
from gridfm_datakit_distr.opf.support import SOLVED, is_opf_label

ACTIVE_COUNTS = {"vmin": "n_vmin_active", "vmax": "n_vmax_active", "rating": "n_rating_active"}
CURTAILED_W = 1.0
"""A scenario counts as curtailed above this ``curtailment_w`` (W): its round-off is of the order
of 1e-3 W either side (outputs.md)."""


@dataclass(slots=True)
class OPFSummary:
    """The OPF labels of one network (``opf/opf_meta``); a column an earlier dataset lacks counts
    as null."""

    statuses: Counter[str] = field(default_factory=Counter)
    """``opf_status`` -> scenarios."""
    classes: Counter[str] = field(default_factory=Counter)
    """``opf_class`` -> scenarios."""
    verified_true: int = 0
    verified_false: int = 0
    controls_hold_true: int = 0
    controls_hold_false: int = 0
    solve_ms: tuple[float, float] | None = None
    """Median and 95th percentile of ``t_solve_s`` (ms) of the scenarios solved by Ipopt."""
    n_curtailed: int = 0
    """Labels (:func:`~gridfm_datakit_distr.opf.support.is_opf_label`: verified) with
    ``curtailment_w`` above :data:`CURTAILED_W`; the curtailment totals and the active
    constraints count the labels too."""
    curtailment_total_w: float = 0.0
    curtailment_max_w: float = 0.0
    active_constraints: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(ACTIVE_COUNTS, 0)
    )
    """``vmin``, ``vmax``, ``rating`` -> scenarios with at least one such bound active."""

    def to_dict(self) -> dict[str, Any]:
        """As JSON-serialisable values."""
        return {
            "statuses": dict(sorted(self.statuses.items())),
            "classes": dict(sorted(self.classes.items())),
            "verified": {"true": self.verified_true, "false": self.verified_false},
            "controls_hold": {"true": self.controls_hold_true, "false": self.controls_hold_false},
            "solve_ms": (
                None
                if self.solve_ms is None
                else {"median": self.solve_ms[0], "p95": self.solve_ms[1]}
            ),
            "curtailment": {
                "n_scenarios": self.n_curtailed,
                "total_w": self.curtailment_total_w,
                "max_w": self.curtailment_max_w,
            },
            "active_constraints": dict(self.active_constraints),
        }


@dataclass(slots=True)
class TrajectorySummary:
    """QSTS trajectories of one network (``trajectories/paths``)."""

    n_paths: int = 0
    n_complete: int = 0
    n_planned_outputs: int = 0
    n_converged: int = 0
    n_failed: int = 0
    n_unreachable: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "n_paths": self.n_paths,
            "n_complete": self.n_complete,
            "n_planned_outputs": self.n_planned_outputs,
            "n_converged": self.n_converged,
            "n_failed": self.n_failed,
            "n_unreachable": self.n_unreachable,
        }


@dataclass(slots=True)
class PlanSummary:
    """Multi-period planned windows of one network (``plans/windows``)."""

    n_windows: int = 0
    n_complete: int = 0
    n_verified: int = 0
    solver_statuses: Counter[str] = field(default_factory=Counter)
    replay_statuses: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_windows": self.n_windows,
            "n_complete": self.n_complete,
            "n_verified": self.n_verified,
            "solver_statuses": dict(sorted(self.solver_statuses.items())),
            "replay_statuses": dict(sorted(self.replay_statuses.items())),
        }


@dataclass(slots=True)
class Summary:
    name: str
    schema_version: str
    units: Counter[str]
    scenarios: dict[str, Counter[str]]
    """network_id -> pf_status -> count."""
    solve_ms: dict[str, tuple[float, float]] = field(default_factory=dict)
    """network_id -> median and 95th percentile of ``t_solve_s`` (ms), converged scenarios."""
    bytes_by_dir: dict[str, int] = field(default_factory=dict)
    opf: dict[str, OPFSummary] = field(default_factory=dict)
    """network_id -> its OPF labels; empty without ``opf/opf_meta``."""
    rated: dict[str, RatedCounts] = field(default_factory=dict)
    """network_id -> its rated lines and switches and rated transformers, and their totals
    (:func:`~gridfm_datakit_distr.io.card.rated_elements`); empty without
    ``variants/elements``."""
    trajectories: dict[str, TrajectorySummary] = field(default_factory=dict)
    """network_id -> QSTS trajectory counts; empty for snapshot datasets."""
    plans: dict[str, PlanSummary] = field(default_factory=dict)
    """network_id -> multi-period planned window counts; empty without ``plans/windows``."""


def _opf(table: pa.Table, network_of: dict[int, str]) -> dict[str, OPFSummary]:
    """The OPF summary of each network of ``opf/opf_meta`` rows ``table``."""

    def column(name: str) -> list[Any]:
        if name in table.column_names:
            return table.column(name).to_pylist()
        return [None] * table.num_rows

    def numbers(name: str) -> NDArray[np.float64]:
        return np.array(column(name), dtype=np.float64)  # null -> NaN

    networks = np.array([network_of[s] for s in column("scenario_id")])
    status = np.array([str(s) for s in column("opf_status")])
    classes = np.array(column("opf_class"), dtype=object)
    verified = np.array(column("verified"), dtype=object)
    hold = np.array(column("controls_hold"), dtype=object)
    seconds, curtailment = numbers("t_solve_s"), numbers("curtailment_w")
    active = {k: numbers(c) for k, c in ACTIVE_COUNTS.items()}
    # an unsolved row's iterate, or an unverified dispatch, is no label
    pairs = zip(status.tolist(), verified.tolist(), strict=True)
    labelled = np.array([is_opf_label(s, v) for s, v in pairs], dtype=bool)
    out: dict[str, OPFSummary] = {}
    for network_id in sorted(set(networks.tolist())):
        mine = networks == network_id
        v, h = Counter(verified[mine].tolist()), Counter(hold[mine].tolist())
        t = seconds[mine & (status == SOLVED) & ~np.isnan(seconds)] * 1e3
        c = curtailment[mine & labelled & ~np.isnan(curtailment)]
        out[network_id] = OPFSummary(
            statuses=Counter(status[mine].tolist()),
            classes=Counter(str(k) for k in classes[mine] if k is not None),
            verified_true=v[True],
            verified_false=v[False],
            controls_hold_true=h[True],
            controls_hold_false=h[False],
            solve_ms=(float(np.median(t)), float(np.percentile(t, 95))) if t.size else None,
            n_curtailed=int((c > CURTAILED_W).sum()),
            curtailment_total_w=float(c.sum()),
            curtailment_max_w=float(c.max()) if c.size else 0.0,
            active_constraints={k: int((a[mine & labelled] > 0).sum()) for k, a in active.items()},
        )
    return out


def _trajectories(table: pa.Table) -> dict[str, TrajectorySummary]:
    out: dict[str, TrajectorySummary] = {}
    for row in table.to_pylist():
        nid = str(row["network_id"])
        s = out.setdefault(nid, TrajectorySummary())
        steps = int(row["steps"])
        conv = int(row["n_converged"])
        s.n_paths += 1
        s.n_complete += int(conv == steps)
        s.n_planned_outputs += steps
        s.n_converged += conv
        s.n_failed += int(row["n_failed"])
        s.n_unreachable += int(row["n_unreachable"])
    return dict(sorted(out.items()))


def _plans(table: pa.Table) -> dict[str, PlanSummary]:
    out: dict[str, PlanSummary] = {}
    for row in table.to_pylist():
        nid = str(row["network_id"])
        s = out.setdefault(nid, PlanSummary())
        complete = bool(row["complete"])
        s.n_windows += 1
        s.n_complete += int(complete)
        s.n_verified += int(complete and bool(row["plan_verified"]))
        if row["solver_status"] is not None:
            s.solver_statuses[str(row["solver_status"])] += 1
        if row["replay_status"] is not None:
            s.replay_statuses[str(row["replay_status"])] += 1
    return dict(sorted(out.items()))


def summary(dataset: Path) -> Summary:
    """The summary of the dataset in ``dataset``; ``ValueError`` if a done unit's part of
    ``scenarios/scenario_meta`` or ``opf/opf_meta`` is missing (its scenarios would not count)."""
    manifest = Manifest.load(dataset)
    check_parts(dataset, ["scenarios/scenario_meta", "opf/opf_meta"], manifest)
    units: Counter[str] = Counter(str(u.status) for u in manifest.units.values())
    scenarios: dict[str, Counter[str]] = {}
    solve_ms: dict[str, tuple[float, float]] = {}
    opf: dict[str, OPFSummary] = {}
    meta = read_table_or_none(
        dataset / "scenarios" / "scenario_meta",
        columns=["scenario_id", "network_id", "pf_status", "t_solve_s"],
    )
    if meta is not None:
        networks = np.array([str(n) for n in meta.column("network_id").to_pylist()])
        status = np.array([str(s) for s in meta.column("pf_status").to_pylist()])
        seconds = np.array(meta.column("t_solve_s").to_pylist(), dtype=np.float64)
        for network_id in sorted(set(networks.tolist())):
            mine = networks == network_id
            scenarios[network_id] = Counter(status[mine].tolist())
            t = seconds[mine & (status == "converged")] * 1e3
            if t.size:
                solve_ms[network_id] = (float(np.median(t)), float(np.percentile(t, 95)))
        # one row per scenario: every column fits
        opf_meta = read_table_or_none(dataset / "opf" / "opf_meta")
        if opf_meta is not None:
            sids = meta.column("scenario_id").to_numpy().tolist()
            opf = _opf(opf_meta, dict(zip(sids, networks.tolist(), strict=True)))
    paths = read_table_or_none(dataset / "trajectories" / "paths")
    windows = read_table_or_none(dataset / "plans" / "windows")
    sizes: Counter[str] = Counter()
    for path in dataset.rglob("*"):
        if path.is_file():
            sizes[path.relative_to(dataset).parts[0]] += path.stat().st_size
    return Summary(
        name=str(manifest.config.get("dataset_name", dataset.name)),
        schema_version=manifest.schema_version,
        units=units,
        scenarios=scenarios,
        solve_ms=solve_ms,
        bytes_by_dir=dict(sorted(sizes.items())),
        opf=opf,
        rated=rated_elements(dataset),
        trajectories={} if paths is None else _trajectories(paths),
        plans={} if windows is None else _plans(windows),
    )


def summary_text(s: Summary) -> str:
    """The summary as plain text."""

    def counts(c: Counter[str]) -> str:
        return ", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "none"

    total = sum((c for c in s.scenarios.values()), Counter())
    lines = [
        f"dataset {s.name} (schema {s.schema_version})",
        f"units: {counts(s.units)}",
        f"scenarios: {sum(total.values())} ({counts(total)})",
    ]
    for network_id, c in s.scenarios.items():
        tail = ""
        if network_id in s.solve_ms:
            median, p95 = s.solve_ms[network_id]
            tail = f"; solve {median:.1f} ms median, {p95:.1f} ms p95"
        if network_id in s.rated:
            r = s.rated[network_id]
            tail += (
                f"; rated lines {r['n_lines_rated']}/{r['n_lines_total']}, transformers "
                f"{r['n_transformers_rated']}/{r['n_transformers_total']}"
            )
        lines.append(f"  {network_id}: {counts(c)}{tail}")
    if s.opf:
        statuses = sum((o.statuses for o in s.opf.values()), Counter())
        lines.append(f"opf: {sum(statuses.values())} ({counts(statuses)})")
    for network_id, o in s.opf.items():
        a = o.active_constraints
        held = o.controls_hold_true + o.controls_hold_false  # None: no controls
        hold = f"; controls_hold {o.controls_hold_true}/{held}" if held else ""
        line = (
            f"  {network_id}: {counts(o.statuses)}; class {counts(o.classes)}; verified "
            f"{o.verified_true} true, {o.verified_false} false{hold}; active vmin {a['vmin']}, "
            f"vmax {a['vmax']}, rating {a['rating']}; curtailed {o.n_curtailed} "
            f"({o.curtailment_total_w / 1e3:.1f} kW total, {o.curtailment_max_w / 1e3:.1f} kW max)"
        )
        if o.solve_ms is not None:
            line += f"; solve {o.solve_ms[0]:.1f} ms median, {o.solve_ms[1]:.1f} ms p95"
        lines.append(line)
    if s.trajectories:
        n_paths = sum(t.n_paths for t in s.trajectories.values())
        n_complete = sum(t.n_complete for t in s.trajectories.values())
        lines.append(f"trajectories: {n_complete}/{n_paths} complete")
        for network_id, t in s.trajectories.items():
            lines.append(
                f"  {network_id}: {t.n_complete}/{t.n_paths} complete; outputs "
                f"{t.n_converged}/{t.n_planned_outputs} converged, {t.n_failed} failed, "
                f"{t.n_unreachable} unreachable"
            )
    if s.plans:
        n_win = sum(p.n_windows for p in s.plans.values())
        n_ver = sum(p.n_verified for p in s.plans.values())
        lines.append(f"plans: {n_ver}/{n_win} verified")
        for network_id, p in s.plans.items():
            replay = f"; replay {counts(p.replay_statuses)}" if p.replay_statuses else ""
            lines.append(
                f"  {network_id}: {p.n_complete}/{p.n_windows} complete, "
                f"{p.n_verified} verified{replay}"
            )
    size = sum(s.bytes_by_dir.values())
    lines.append(
        f"size: {size / 1e6:.1f} MB ("
        + ", ".join(f"{d} {b / 1e6:.1f}" for d, b in s.bytes_by_dir.items())
        + ")"
    )
    return "\n".join(lines) + "\n"
