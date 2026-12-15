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
from gridfm_datakit_distr.io.reader import read_table_or_none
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


def summary(dataset: Path) -> Summary:
    """The summary of the dataset in ``dataset``."""
    manifest = Manifest.load(dataset)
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
    size = sum(s.bytes_by_dir.values())
    lines.append(
        f"size: {size / 1e6:.1f} MB ("
        + ", ".join(f"{d} {b / 1e6:.1f}" for d, b in s.bytes_by_dir.items())
        + ")"
    )
    return "\n".join(lines) + "\n"
