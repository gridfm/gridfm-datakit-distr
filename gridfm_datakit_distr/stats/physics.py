"""Physical statistics of a dataset, streamed part by part.

Per network, over the converged scenarios:

- ``vm_<phase>``: |V| of each phase node to its bus's neutral, to ground at a bus without one (pu
  of the nominal line-to-neutral voltage, ``variants/nodes.kv_nominal_ln``, else the base), phases
  a, b, c and the split-phase halves s1, s2; in a zone whose voltage to ground is a numerical
  convention (``variants/nodes.ground_by_convention``) the phase-to-phase voltages, pu of √3 times
  it: the voltages the OPF bounds and verifies (``model.pairs.phase_neutral_pairs``);
- ``neutral_v``: |V| of the neutral nodes to ground (pu of the same voltage);
- ``vuf``: |V2| / |V1| of every bus with phases a, b and c and a positive sequence. The ratio is
  the same for phase-to-ground, phase-to-neutral and line-to-line voltages (a common-mode voltage
  has no sequence component; line voltages scale V1 and V2 by the same magnitude), so it is IEC's
  VUF;
- ``line_loading``: the largest |I| of a line's phase conductors (either end) over its normal
  ampacity; ``neutral_loading``: the same for its neutral conductors (currents are Yprim · V,
  recomputed from the stored primitive admittances at each scenario's network state);
- ``transformer_loading``: the largest loading of a rated transformer's coils and delta terminals
  in the dataset's ``networks.trafo_thermal_mode`` (the OPF's bound,
  :func:`~gridfm_datakit_distr.opf.support.transformer_loading`), at each scenario's network
  state;
- violation counts per scenario: a pair the OPF bounds outside ``networks.voltage_limits`` of its
  nominal voltage (``model.pairs.voltage_bound_pairs``: also phase to phase in a zone without a
  ground reference and across a delta or phase-to-phase unit), a line or transformer above 1, a
  neutral conductor above its line's ampacity.

Distributions are fixed-bin histograms (quantiles to within one bin; exact count, minimum, maximum
and mean), so a dataset of any size is read in one pass with bounded memory. ``stats.json`` stores
their counts merged to ``STORED_BINS`` bins; the quantiles are computed from the finer ones.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.io.manifest import Manifest, atomic_write_text
from gridfm_datakit_distr.io.model_parquet import NODES
from gridfm_datakit_distr.io.reader import (
    StatePlanCache,
    VariantTables,
    check_parts,
    node_voltages,
    read_table,
)
from gridfm_datakit_distr.io.writer import parse_part_key, part_key
from gridfm_datakit_distr.model.classes import LINE_CLASSES
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.extraction import ExtractionPlan
from gridfm_datakit_distr.model.pairs import (
    pair_nominal_v,
    pair_voltages,
    phase_neutral_pairs,
    voltage_bound_pairs,
)
from gridfm_datakit_distr.model.units import ALPHA, PHASE_LABELS
from gridfm_datakit_distr.opf.support import (
    TrafoThermalMode,
    rated_transformers,
    thermal_mode_of,
    thermal_rows,
)
from gridfm_datakit_distr.stats.compute import OPFSummary, PlanSummary, TrajectorySummary

RANGES = {
    "vm": (0.0, 2.0, 4000),
    "neutral_v": (0.0, 0.5, 5000),
    "vuf": (0.0, 0.2, 4000),
    "line_loading": (0.0, 5.0, 5000),
    "neutral_loading": (0.0, 5.0, 5000),
    "transformer_loading": (0.0, 5.0, 5000),
}
"""Histogram range and bins of each quantity: (low, high, bins); values outside are counted."""
STORED_BINS = 200
"""Bins of each histogram in ``stats.json``: its :data:`RANGES` bins merged (200 divides them)."""
QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)
REPORTED = ("vm_a", "vm_b", "vm_c", "neutral_v", "vuf", "line_loading", "transformer_loading")


def vuf(vabc: NDArray[np.complex128]) -> NDArray[np.float64]:
    """|V2| / |V1| of three-phase voltages ``vabc`` (..., 3), phases a, b, c last; NaN where
    ``V1 = 0`` (a bus at 0 V has no positive sequence)."""
    v1 = vabc[..., 0] + ALPHA * vabc[..., 1] + ALPHA**2 * vabc[..., 2]
    v2 = vabc[..., 0] + ALPHA**2 * vabc[..., 1] + ALPHA * vabc[..., 2]
    m1 = np.abs(v1)
    return np.divide(np.abs(v2), m1, out=np.full(m1.shape, np.nan), where=m1 > 0)


@dataclass(slots=True)
class Histogram:
    lo: float
    hi: float
    bins: int
    counts: NDArray[np.int64] = field(init=False)
    """``bins`` counts, then below ``lo`` and above ``hi``."""
    n: int = 0
    total: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")

    def __post_init__(self) -> None:
        self.counts = np.zeros(self.bins + 2, dtype=np.int64)

    def add(self, values: NDArray[np.float64]) -> None:
        v = np.asarray(values, dtype=np.float64).ravel()
        v = v[np.isfinite(v)]
        if not v.size:
            return
        width = (self.hi - self.lo) / self.bins
        below, above = v < self.lo, v >= self.hi
        inside = ~(below | above)
        # cast only the inside values (a huge one would overflow the int64 cast with a
        # RuntimeWarning) and clip the boundary ones (a value just below ``hi`` can round up to
        # ``bins``, which would break the bincount's shape)
        idx = np.floor((v[inside] - self.lo) / width).astype(np.int64)
        np.clip(idx, 0, self.bins - 1, out=idx)
        self.counts[: self.bins] += np.bincount(idx, minlength=self.bins)
        self.counts[self.bins] += int(below.sum())
        self.counts[self.bins + 1] += int(above.sum())
        self.n += int(v.size)
        self.total += float(v.sum())
        self.minimum = min(self.minimum, float(v.min()))
        self.maximum = max(self.maximum, float(v.max()))

    def quantile(self, q: float) -> float:
        """The ``q`` quantile, linear within its bin (exact for values outside the range: the
        minimum or maximum)."""
        if not self.n:
            return float("nan")
        rank = q * self.n
        below = self.counts[self.bins]
        if rank <= below:
            return self.minimum
        cumulative = below + np.cumsum(self.counts[: self.bins])
        k = int(np.searchsorted(cumulative, rank))
        if k >= self.bins:
            return self.maximum
        width = (self.hi - self.lo) / self.bins
        before = cumulative[k - 1] if k > 0 else below
        inside = (rank - before) / max(self.counts[k], 1)
        return float(np.clip(self.lo + (k + inside) * width, self.minimum, self.maximum))

    def stored_counts(self) -> list[int]:
        """The counts merged to :data:`STORED_BINS` bins, then below ``lo`` and above ``hi``."""
        merged = self.counts[: self.bins].reshape(STORED_BINS, -1).sum(axis=1)
        return [*merged.tolist(), *self.counts[self.bins :].tolist()]

    def summary(self) -> dict[str, Any]:
        if not self.n:
            return {"n": 0}
        return {
            "n": self.n,
            "mean": self.total / self.n,
            "min": self.minimum,
            "max": self.maximum,
            **{f"p{round(q * 100):02d}": self.quantile(q) for q in QUANTILES},
        }


@dataclass(slots=True)
class NetworkStats:
    network_id: str
    scenarios: int = 0
    histograms: dict[str, Histogram] = field(default_factory=dict)
    violations: dict[str, int] = field(default_factory=lambda: {"voltage": 0})
    """Scenarios with a violation; ``thermal`` and ``neutral`` only where something is rated
    (a line ampacity declared by the source, a transformer's kVA)."""

    def histogram(self, name: str) -> Histogram:
        if name not in self.histograms:
            lo, hi, bins = RANGES[name.split("_", 1)[0] if name.startswith("vm_") else name]
            self.histograms[name] = Histogram(lo, hi, bins)
        return self.histograms[name]

    def summary(self) -> dict[str, Any]:
        return {
            "scenarios": self.scenarios,
            "violation_rates": {
                k: (v / self.scenarios if self.scenarios else None)
                for k, v in self.violations.items()
            },
            "distributions": {k: h.summary() for k, h in sorted(self.histograms.items())},
        }


@dataclass(slots=True)
class _Variant:
    """Index arrays of one variant's model, and its model and plan at each network state."""

    key: tuple[int, int]
    """Network and variant index."""
    nominal_v: NDArray[np.float64]
    conductor: NDArray[np.str_]
    pairs: NDArray[np.int64]
    """(k, 2) node pairs of :func:`phase_neutral_pairs` (second :data:`GROUND`: to ground)."""
    pair_nominal: NDArray[np.float64]
    phase: dict[str, NDArray[np.intp]]
    """Rows of ``pairs`` per conductor label of their phase node."""
    neutral: NDArray[np.intp]
    abc: NDArray[np.intp]
    """(buses, 3) node indices of the three-phase buses."""
    element_class: NDArray[np.str_]
    rating_a: NDArray[np.float64]
    states: StatePlanCache
    rows: _Rows | None = None
    """Row layout of the extraction plan, the same at every state (set at the first)."""


@dataclass(frozen=True, slots=True)
class _Rows:
    line_phase: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]
    """(rows of line phase conductors, group of their line, the line's ampacity per row)."""
    line_neutral: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]


def _variant(root: Path, i: int, k: int) -> _Variant:
    stored = VariantTables(root, part_key(i, k))
    model = stored.model()  # buses, conductors and nominal voltages: the same at every state
    conductor = np.array([n.conductor for n in model.nodes])
    by_bus: dict[str, dict[str, int]] = {}
    for n in model.nodes:
        by_bus.setdefault(n.bus, {})[n.conductor] = n.idx
    abc = [[d["a"], d["b"], d["c"]] for d in by_bus.values() if {"a", "b", "c"} <= set(d)]
    # stored, not recomputed: a model without its state's Yprims may ground otherwise
    convention = stored.tables[NODES].column("ground_by_convention").to_numpy(zero_copy_only=False)
    pairs = phase_neutral_pairs(model, set(np.flatnonzero(convention).tolist()))
    return _Variant(
        key=(i, k),
        nominal_v=np.array([n.nominal_v_ln for n in model.nodes]),
        conductor=conductor,
        pairs=pairs,
        pair_nominal=pair_nominal_v(model, pairs),
        phase={c: np.flatnonzero(conductor[pairs[:, 0]] == c) for c in PHASE_LABELS},
        neutral=np.flatnonzero(conductor == "n"),
        abc=np.array(abc, dtype=np.intp).reshape(-1, 3),
        element_class=np.array([e.element_class for e in model.elements]),
        rating_a=np.array([e.rating_a for e in model.elements], dtype=np.float64),  # None: NaN
        states=StatePlanCache(stored),
    )


def _plan(m: _Variant, state_id: str) -> tuple[ExtractionPlan, _Rows]:
    """The extraction plan of the variant at a state and its row layout."""
    model, plan = m.states.at_state(state_id)
    if m.rows is None:
        m.rows = _rows(m, plan, model)
    return plan, m.rows


def _rows(m: _Variant, plan: ExtractionPlan, model: ElectricalModel) -> _Rows:
    """Row layout of the line currents of the extraction plan."""
    select = plan.select.tocsr()
    node = np.full(plan.element_idx.size, -1, dtype=np.intp)  # each row's node, -1 at ground
    node[np.diff(select.indptr) > 0] = select.indices
    element = plan.element_idx
    conductor = np.where(node >= 0, m.conductor[np.maximum(node, 0)], "0")
    cls, amps = m.element_class[element], m.rating_a[element]
    line = np.isin(cls, list(LINE_CLASSES)) & np.isfinite(amps) & (amps > 0)
    ph = line & np.isin(conductor, PHASE_LABELS)
    nn = line & (conductor == "n")

    def grouped(mask: NDArray[np.bool_]) -> NDArray[np.intp]:
        return np.unique(element[mask], return_inverse=True)[1].astype(np.intp)

    return _Rows(
        line_phase=(np.flatnonzero(ph), grouped(ph), amps[ph]),
        line_neutral=(np.flatnonzero(nn), grouped(nn), amps[nn]),
    )


def _transformer_loadings(
    model: ElectricalModel, v: NDArray[np.complex128], mode: TrafoThermalMode
) -> NDArray[np.float64]:
    """(scenarios, rated transformers): each one's largest loading at node voltages ``v``
    (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`), ``model`` at their state."""
    out = []
    for e in rated_transformers(model):
        local = np.array(e.local_nodes(), dtype=np.intp)
        vl = np.where(local >= 0, v[:, np.maximum(local, 0)], 0.0)  # (scenarios, positions)
        out.append(np.max(thermal_rows(e).loading(vl.T, mode), axis=0))
    return np.array(out, dtype=np.float64).reshape(-1, v.shape[0]).T


def _reduce(values: NDArray[Any], groups: NDArray[np.intp], op: np.ufunc) -> NDArray[Any]:
    """``op`` over the columns of each group, per row: (scenarios, columns) -> (scenarios,
    groups); groups are numbered 0 .. n - 1."""
    order = np.argsort(groups, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(groups[order]) != 0])
    return np.asarray(op.reduceat(values[:, order], starts, axis=1))


def physics(
    root: Path, vmin: float, vmax: float, mode: TrafoThermalMode | None = None
) -> dict[str, NetworkStats]:
    """Statistics of every network of the dataset in ``root`` (converged scenarios). Element
    currents are recomputed as Yprim · V from the stored tables (they need not be stored).
    ``mode``: the transformers' thermal limits; None: the dataset's
    (:func:`~gridfm_datakit_distr.opf.support.thermal_mode_of` of its manifest). ``ValueError`` if
    a done unit's part of ``scenarios/node_results`` or ``scenarios/scenario_meta`` is missing."""
    manifest = Manifest.load(root)
    check_parts(root, ["scenarios/node_results", "scenarios/scenario_meta"], manifest)
    if mode is None:
        mode = thermal_mode_of(manifest.config)
    networks = {
        int(r["network_idx"]): str(r["network_id"])
        for r in read_table(
            root / "catalog" / "networks", columns=["network_idx", "network_id"]
        ).to_pylist()
    }
    stats: dict[str, NetworkStats] = {}
    current: _Variant | None = None
    for part in sorted((root / "scenarios" / "node_results").glob("part-*.parquet")):
        i, k, _ = parse_part_key(part)
        s = stats.setdefault(networks[i], NetworkStats(networks[i]))
        meta = pq.read_table(
            root / "scenarios" / "scenario_meta" / part.name,
            columns=["scenario_id", "pf_status", "state_id"],
        )
        done = meta.filter(pc.equal(meta["pf_status"], pa.scalar("converged")))
        if done.num_rows == 0:  # nothing to read
            continue
        state_of = dict(
            zip(
                done.column("scenario_id").to_pylist(),
                done.column("state_id").to_pylist(),
                strict=True,
            )
        )
        if current is None or current.key != (i, k):  # one variant at a time
            current = _variant(root, i, k)
        _add_chunk(s, current, part, state_of, vmin, vmax, mode)
    return stats


def _add_chunk(
    s: NetworkStats,
    m: _Variant,
    nodes_part: Path,
    state_of: dict[Any, Any],
    vmin: float,
    vmax: float,
    mode: TrafoThermalMode,
) -> None:
    nodes = pq.read_table(nodes_part)
    if nodes.num_rows == 0:
        return
    sids, v = node_voltages(nodes, m.nominal_v.size, nodes_part)
    n_scen = sids.size
    vm = np.abs(pair_voltages(v, m.pairs)) / m.pair_nominal
    s.scenarios += n_scen
    for c, cols in m.phase.items():
        if cols.size:
            s.histogram(f"vm_{c}").add(vm[:, cols])
    states = np.array([str(state_of[int(sid)]) for sid in sids])
    if m.neutral.size:
        s.histogram("neutral_v").add(np.abs(v[:, m.neutral]) / m.nominal_v[m.neutral])
    if m.abc.size:
        s.histogram("vuf").add(vuf(v[:, m.abc]))  # NaN (no positive sequence) not counted
    thermal = np.zeros(n_scen, dtype=bool)
    voltage_viol = np.zeros(n_scen, dtype=bool)
    rated = False
    for state in np.unique(states).tolist():
        mine = np.flatnonzero(states == state)
        model, plan = m.states.at_state(state)
        # The bounded pairs at this state's Yprims: a switched grounded capacitor can toggle
        # a zone's ground reference across states, so the pairs are per state, not cached
        # from the first state read.
        pairs = voltage_bound_pairs(model)
        nominal = pair_nominal_v(model, pairs)
        bound = np.abs(pair_voltages(v[mine], pairs)) / nominal
        voltage_viol[mine] = ((bound < vmin) | (bound > vmax)).any(axis=1)
        if m.rows is None:
            m.rows = _rows(m, plan, model)
        i_local = plan.currents(v[mine].T).T  # (scenarios, local positions)
        xf = _transformer_loadings(model, v[mine], mode)
        found = _loadings(s, m.rows, i_local, xf)
        if found is not None:
            thermal[mine] |= found
            rated = True
    s.violations["voltage"] += int(voltage_viol.sum())
    if rated:
        s.violations["thermal"] = s.violations.get("thermal", 0) + int(thermal.sum())


def _loadings(
    s: NetworkStats,
    layout: _Rows,
    i_local: NDArray[np.complex128],
    xf: NDArray[np.float64],
) -> NDArray[np.bool_] | None:
    """Add the line, neutral and transformer (``xf``: (scenarios, transformers)) loadings;
    returns the thermal violation per row, None when no phase conductor or transformer is rated
    (a rated neutral alone counts as neutral violations, as ``evaluation.metrics`` counts them)."""
    thermal = np.zeros(i_local.shape[0], dtype=bool)
    i_abs = np.abs(i_local)
    rows, line, amps = layout.line_phase
    if rows.size:
        loading = _reduce(i_abs[:, rows] / amps, line, np.maximum)
        s.histogram("line_loading").add(loading)
        thermal |= (loading > 1).any(axis=1)
    rows, line, amps = layout.line_neutral
    if rows.size:
        loading = _reduce(i_abs[:, rows] / amps, line, np.maximum)
        s.histogram("neutral_loading").add(loading)
        s.violations["neutral"] = s.violations.get("neutral", 0) + int(
            (loading > 1).any(axis=1).sum()
        )
    if xf.size:
        s.histogram("transformer_loading").add(xf)
        thermal |= (xf > 1).any(axis=1)
    return thermal if layout.line_phase[0].size or xf.size else None


def write_report(
    root: Path,
    stats: dict[str, NetworkStats],
    vmin: float,
    vmax: float,
    *,
    opf: Mapping[str, OPFSummary] | None = None,
    rated: Mapping[str, Mapping[str, int]] | None = None,
    trajectories: Mapping[str, TrajectorySummary] | None = None,
    plans: Mapping[str, PlanSummary] | None = None,
    diversity: Mapping[str, Any] | None = None,
    topology: Mapping[str, Any] | None = None,
) -> Path:
    """``stats/stats.json`` (per network: violation rates, distribution summaries and the
    histograms' counts in :data:`STORED_BINS` bins; with ``opf``, a top-level ``opf`` map:
    network -> its OPF summary, for every network with OPF rows, converged or not; with
    ``rated``, a top-level ``rated_elements`` map: network -> its rated lines and transformers,
    :func:`~gridfm_datakit_distr.io.card.rated_elements`; with ``diversity`` and ``topology``,
    top-level ``diversity`` and ``topology`` entries as given:
    :meth:`~gridfm_datakit_distr.stats.diversity.Diversity.to_dict` and
    :func:`~gridfm_datakit_distr.stats.topology.topology_summary`); returns its path."""
    data: dict[str, Any] = {
        "voltage_limits_pu": [vmin, vmax],
        "ranges": {k: [lo, hi, STORED_BINS] for k, (lo, hi, _) in RANGES.items()},
        "networks": {
            nid: {
                **s.summary(),
                "histograms": {k: h.stored_counts() for k, h in s.histograms.items()},
            }
            for nid, s in sorted(stats.items())
        },
    }
    if opf:
        data["opf"] = {nid: o.to_dict() for nid, o in sorted(opf.items())}
    if rated:
        data["rated_elements"] = {nid: dict(c) for nid, c in sorted(rated.items())}
    if trajectories:
        data["trajectories"] = {nid: t.to_dict() for nid, t in sorted(trajectories.items())}
    if plans:
        data["plans"] = {nid: p.to_dict() for nid, p in sorted(plans.items())}
    if diversity:
        data["diversity"] = dict(diversity)
    if topology:
        data["topology"] = dict(topology)
    path = root / "stats" / "stats.json"
    atomic_write_text(path, _json(data) + "\n")
    return path


def _json(value: Any, indent: str = "") -> str:
    """``json.dumps(value, indent=1)`` with each list of numbers on one line: the histograms'
    counts take a line each, not one per bin."""
    inner = indent + " "
    if isinstance(value, dict) and value:
        items = [f"{inner}{json.dumps(str(k))}: {_json(v, inner)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{indent}}}"
    if isinstance(value, list | tuple) and not all(isinstance(x, int | float) for x in value):
        items = [inner + _json(v, inner) for v in value]
        return "[\n" + ",\n".join(items) + f"\n{indent}]"
    return json.dumps(value, separators=(",", ":"))


def report_text(stats: dict[str, NetworkStats]) -> str:
    """A short text report: violation rates and the main quantiles per network."""
    lines = []
    for nid, s in sorted(stats.items()):
        rates = ", ".join(
            f"{k} {v / s.scenarios:.1%}" for k, v in s.violations.items() if s.scenarios
        )
        lines.append(f"{nid}: {s.scenarios} converged scenarios; violations: {rates}")
        for name in REPORTED:
            h = s.histograms.get(name)
            if h is not None and h.n:
                p = h.summary()
                lines.append(
                    f"  {name}: p01 {p['p01']:.4f}, p50 {p['p50']:.4f}, p99 {p['p99']:.4f}, "
                    f"max {p['max']:.4f}"
                )
    return "\n".join(lines) + "\n"
