"""Diversity of a dataset: the normalized entropy of its quantities, its discrete states, its OPF
active sets, the spatial correlation of its customer loads, the dimensionality of its operating
space and, for QSTS, its temporal statistics; streamed part by part.

Per network, over its converged scenarios (the OPF quantities over its labels,
:func:`~gridfm_datakit_distr.io.opf_status.is_opf_label`):

- ``entropy``: group -> quantity -> the normalized Shannon entropy of its histogram
  (:func:`~gridfm_datakit_distr.stats.entropy.histogram_entropy`, in [0, 1]):

  - ``pf_state``: :data:`PF_STATE` over the fixed ``RANGES`` of :mod:`.physics` (its histograms,
    not read again when given), comparable across networks and datasets;
  - ``inputs``: ``p_load_w``, ``q_load_var`` (the feeder's ``Σ p_w`` and ``Σ q_var`` of
    ``scenarios/loads``, W and var), ``load_p_w`` (each customer's ``p_w``, W),
    ``der_p_avail_w`` (each unit's ``p_avail_w``, W), ``source_v_pu``, ``source_u2`` (when
    stored), ``der_penetration``;
  - ``opf``: ``source_c1`` (per W), ``source_p_w`` (W), ``curtailment_fraction``
    (``curtailment_w`` over the scenario's ``Σ min(p_avail_w, s_rated_va)`` of its PV and wind
    units, where that is positive), ``der_c1`` (per W), ``der_p_w`` (W), ``der_q_var`` (var) of
    ``opf/opf_der``;

  the inputs and OPF quantities over their own ``[min, max]`` in the network (scale-free: how
  evenly the values fill their support; one outlier stretches it). A quantity without values is
  left out; ``mean_entropy``: group -> the mean over its quantities, ``all`` over every one.
- ``states``: ``n_scenarios``, ``n_unique`` (distinct ``state_id``), ``entropy_nats`` and
  ``normalized_entropy`` of their counts (over ``ln n_unique``: Pielou's evenness; None with one
  state).
- ``opf_active_set`` (with ``opf/opf_meta``), over the labels with their three active counts:
  ``n_unique_binding_patterns`` and ``binding_pattern_entropy`` (normalized over the 8 patterns
  ``(n_vmin_active > 0, n_vmax_active > 0, n_rating_active > 0)``),
  ``n_unique_active_count_tuples`` and ``active_count_tuple_entropy`` (``nats``, ``normalized``
  over ``ln`` of the distinct tuples); over every label: ``opf_class_counts``,
  ``opf_class_entropy`` (normalized over A, B, C), ``controls_hold_rate`` (true over non-null;
  None: none), ``start_counts`` (``opf_start``) and ``n_starts`` (labels with one: solved).
- ``spatial_load_correlation``: per variant with at least 3 converged scenarios and 2
  non-constant sampled loads, the Pearson correlations between its customers' ``p_w`` across
  scenarios, of up to ``max_loads`` loads at an even stride over their ``element_idx``: the
  ``mean``, ``median``, ``p10`` and ``p90`` of the off-diagonal coefficients, averaged over the
  variants (``n_variants``).
- ``operating_space``: of the same variants, the eigenvalues ``λ`` of that correlation matrix
  (the covariance of the standardized loads, ``d`` of them): ``participation_ratio``
  ``(Σλ)² / Σλ²``, ``normalized_participation_ratio`` (over ``d``, in (0, 1]) and
  ``top3_variance`` (the share of the three largest), averaged over the variants (``dim``: the
  mean ``d``). With fewer scenarios than loads the rank, hence the ratio, is at most ``n - 1``.
- ``temporal`` (QSTS datasets): :func:`~gridfm_datakit_distr.stats.temporal.temporal`.

``macro``: ``n_networks`` and group -> the mean over the networks of their ``mean_entropy``.

Memory: one value per scenario for the scenario-level quantities (``scenario_meta`` and
``opf_meta`` are read whole, as :func:`~gridfm_datakit_distr.stats.compute.summary` reads them);
the unit-level tables (``loads``, ``der``, ``opf_der``) part by part, twice (the range, then the
counts); per variant, the first and second moments of at most ``max_loads`` loads.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.opf_status import opf_label_mask
from gridfm_datakit_distr.io.reader import check_parts, read_table, stored_columns
from gridfm_datakit_distr.stats.entropy import (
    histogram_entropy,
    normalized_shannon_entropy,
    shannon_entropy,
    value_histogram,
)
from gridfm_datakit_distr.stats.physics import Histogram, NetworkStats, physics
from gridfm_datakit_distr.stats.streaming import (
    NETWORK_SHIFT,
    VARIANT_SHIFT,
    ScenarioSums,
    floats,
    unit_histograms,
)
from gridfm_datakit_distr.stats.temporal import LAGS, temporal

__all__ = [
    "PF_STATE",
    "Diversity",
    "NetworkDiversity",
    "diversity",
    "diversity_text",
    "normalized_shannon_entropy",
    "shannon_entropy",
]

PF_STATE = (
    "vm_a",
    "vm_b",
    "vm_c",
    "neutral_v",
    "vuf",
    "line_loading",
    "neutral_loading",
    "transformer_loading",
)
INPUTS = (
    "p_load_w",
    "q_load_var",
    "load_p_w",
    "der_p_avail_w",
    "source_v_pu",
    "source_u2",
    "der_penetration",
)
OPF = ("source_c1", "source_p_w", "curtailment_fraction", "der_c1", "der_p_w", "der_q_var")
GROUPS = ("pf_state", "inputs", "opf")
ACTIVE = ("n_vmin_active", "n_vmax_active", "n_rating_active")
META = [
    "scenario_id",
    "network_id",
    "variant_id",
    "pf_status",
    "state_id",
    "source_v_pu",
    "source_u2",
    "der_penetration",
    "trajectory_id",
    "step_idx",
]
OPF_META = [
    "scenario_id",
    "opf_status",
    "verified",
    "opf_class",
    "controls_hold",
    "opf_start",
    "source_c1",
    "source_p_w",
    "curtailment_w",
    *ACTIVE,
]
RENEWABLE = ["pv", "wind"]
"""``der_type`` of the units whose curtailment ``opf_meta.curtailment_w`` counts."""


@dataclass(slots=True)
class _Moments:
    """First and second moments of rows of ``d`` values, shifted by the first rows' mean (which
    keeps the variance of large values with a small spread from cancelling)."""

    shift: NDArray[np.float64]
    n: int = 0
    s1: NDArray[np.float64] = field(init=False)
    s2: NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        self.s1 = np.zeros(self.shift.size)
        self.s2 = np.zeros((self.shift.size, self.shift.size))

    def add(self, x: NDArray[np.float64]) -> None:
        y = x - self.shift
        self.n += y.shape[0]
        self.s1 += y.sum(axis=0)
        self.s2 += y.T @ y

    def correlation(self) -> NDArray[np.float64] | None:
        """The Pearson correlation of the non-constant columns; None with fewer than 3 rows or
        2 such columns."""
        if self.n < 3:
            return None
        mean = self.s1 / self.n
        cov = self.s2 / self.n - np.outer(mean, mean)
        var = np.diag(cov)
        keep = var > 1e-12 * max(float(var.max()), 0.0)
        if keep.sum() < 2:
            return None
        sd = np.sqrt(var[keep])
        corr = np.clip(cov[np.ix_(keep, keep)] / np.outer(sd, sd), -1.0, 1.0)
        return np.asarray(corr, dtype=np.float64)


class _Loads:
    """The feeder totals of ``scenarios/loads`` per scenario and the moments of each variant's
    sampled customer loads."""

    def __init__(self, max_loads: int) -> None:
        self.max_loads = max_loads
        self.sums = ScenarioSums("p_w", "q_var")
        self.columns: dict[int, NDArray[np.int64]] = {}
        self.moments: dict[int, _Moments] = {}

    def __call__(self, t: pa.Table) -> None:
        sid = t["scenario_id"].to_numpy()
        p = floats(t, "p_w")
        self.sums.add(sid, p_w=p, q_var=floats(t, "q_var"))
        element = t["element_idx"].to_numpy().astype(np.int64)
        key = sid >> VARIANT_SHIFT
        for k in np.unique(key).tolist():
            rows = key == k
            self._sample(k, sid[rows], element[rows], p[rows])

    def _sample(
        self, key: int, sid: NDArray[np.int64], element: NDArray[np.int64], p: NDArray[np.float64]
    ) -> None:
        if key not in self.columns:  # the variant's loads, fixed at its first part
            loads = np.unique(element)
            n = min(self.max_loads, loads.size)
            stride = np.unique(np.linspace(0, loads.size - 1, n).round().astype(np.intp))
            self.columns[key] = loads[stride]
        cols = self.columns[key]
        if cols.size < 2:
            return
        scenarios, row = np.unique(sid, return_inverse=True)
        pos = np.minimum(np.searchsorted(cols, element), cols.size - 1)
        hit = cols[pos] == element
        x = np.full((scenarios.size, cols.size), np.nan)
        x[row[hit], pos[hit]] = p[hit]
        x = x[np.isfinite(x).all(axis=1)]
        if x.shape[0]:
            self.moments.setdefault(key, _Moments(x.mean(axis=0))).add(x)


def _der_part(sums: ScenarioSums, t: pa.Table) -> None:
    """Per scenario: ``Σ p_w`` of its units, ``Σ min(p_avail_w, s_rated_va)`` of its PV and
    wind units (NaN without ``der_type`` or ``s_rated_va``)."""
    sid = t["scenario_id"].to_numpy()
    if {"der_type", "s_rated_va", "p_avail_w"} <= set(t.column_names):
        renewable = pc.is_in(t["der_type"], pa.array(RENEWABLE)).to_numpy(zero_copy_only=False)
        cap = np.fmin(floats(t, "p_avail_w"), floats(t, "s_rated_va"))
        avail = np.where(renewable, cap, 0.0)
    else:
        avail = np.full(sid.size, np.nan)
    sums.add(sid, p_w=floats(t, "p_w"), avail=avail)


# ------------------------------------------------------------------------------------ summaries


def _num(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def _states(state_ids: Sequence[Any]) -> dict[str, Any]:
    c = Counter(str(s) for s in state_ids if s is not None)
    counts = list(c.values())
    return {
        "n_scenarios": len(state_ids),
        "n_unique": len(c),
        "entropy_nats": _num(shannon_entropy(counts)),
        "normalized_entropy": _num(normalized_shannon_entropy(counts)),
    }


def _active_set(rows: pa.Table) -> dict[str, Any]:
    """The active-set diversity of OPF label rows ``rows`` (columns it lacks count as null)."""

    def column(name: str) -> list[Any]:
        return rows[name].to_pylist() if name in rows.column_names else [None] * rows.num_rows

    counts = [c for c in zip(*(column(a) for a in ACTIVE), strict=True) if None not in c]
    patterns = Counter(tuple(int(v > 0) for v in c) for c in counts)
    tuples = Counter(counts)
    classes = Counter(str(k) for k in column("opf_class") if k is not None)
    hold = Counter(column("controls_hold"))
    held = hold[True] + hold[False]
    starts = Counter(str(s) for s in column("opf_start") if s is not None)
    return {
        "n_labels": rows.num_rows,
        "n_unique_binding_patterns": len(patterns),
        "binding_pattern_entropy": _num(
            normalized_shannon_entropy(
                [patterns[bits] for bits in itertools.product((0, 1), repeat=3)]
            )
        ),
        "n_unique_active_count_tuples": len(tuples),
        "active_count_tuple_entropy": {
            "nats": _num(shannon_entropy(list(tuples.values()))),
            "normalized": _num(normalized_shannon_entropy(list(tuples.values()))),
        },
        "opf_class_counts": dict(sorted(classes.items())),
        "opf_class_entropy": _num(normalized_shannon_entropy([classes[k] for k in "ABC"])),
        "controls_hold_rate": hold[True] / held if held else None,
        "n_starts": sum(starts.values()),
        "start_counts": dict(sorted(starts.items())),
    }


def _correlations(corrs: Sequence[NDArray[np.float64]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``spatial_load_correlation`` and ``operating_space`` of per-variant correlations."""
    spatial, space = [], []
    for c in corrs:
        d = c.shape[0]
        off = c[np.triu_indices(d, 1)]
        spatial.append([off.mean(), *np.percentile(off, [50, 10, 90])])
        lam = np.clip(np.linalg.eigvalsh(c), 0.0, None)
        pr = lam.sum() ** 2 / (lam**2).sum()
        space.append([d, pr, pr / d, np.sort(lam)[::-1][:3].sum() / lam.sum()])
    s, o = np.mean(spatial, axis=0).tolist(), np.mean(space, axis=0).tolist()
    n = {"n_variants": len(corrs)}
    return (
        n | dict(zip(("mean", "median", "p10", "p90"), s, strict=True)),
        n
        | dict(
            zip(
                ("dim", "participation_ratio", "normalized_participation_ratio", "top3_variance"),
                o,
                strict=True,
            )
        ),
    )


@dataclass(slots=True)
class NetworkDiversity:
    """The diversity of one network; the histograms of its quantities by group."""

    network_id: str
    pf_state: dict[str, Histogram] = field(default_factory=dict)
    inputs: dict[str, Histogram] = field(default_factory=dict)
    opf: dict[str, Histogram] = field(default_factory=dict)
    states: dict[str, Any] = field(default_factory=dict)
    opf_active_set: dict[str, Any] | None = None
    spatial_load_correlation: dict[str, Any] | None = None
    operating_space: dict[str, Any] | None = None
    temporal: dict[str, Any] | None = None

    def entropy(self) -> dict[str, dict[str, float]]:
        """Group -> quantity -> normalized entropy (NaN: no in-range value)."""
        groups = {"pf_state": self.pf_state, "inputs": self.inputs, "opf": self.opf}
        return {g: {q: histogram_entropy(h) for q, h in hs.items()} for g, hs in groups.items()}

    def mean_entropy(self) -> dict[str, float]:
        """Group (and ``all``) -> the mean entropy of its quantities (NaN: none)."""
        finite = {g: [v for v in e.values() if np.isfinite(v)] for g, e in self.entropy().items()}
        finite["all"] = [v for g in GROUPS for v in finite[g]]
        return {g: float(np.mean(v)) if v else float("nan") for g, v in finite.items()}

    def to_dict(self) -> dict[str, Any]:
        """As JSON-serialisable values (NaN as None)."""
        out: dict[str, Any] = {
            "entropy": self.entropy(),
            "mean_entropy": self.mean_entropy(),
            "states": self.states,
        }
        for name in ("opf_active_set", "spatial_load_correlation", "operating_space", "temporal"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return cast(dict[str, Any], _jsonable(out))


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return value


@dataclass(slots=True)
class Diversity:
    """The diversity of a dataset, by network."""

    networks: dict[str, NetworkDiversity]

    @property
    def histograms(self) -> dict[str, dict[str, Histogram]]:
        """Network id -> quantity -> histogram, every group
        (:func:`~gridfm_datakit_distr.stats.fidelity.compare_datasets`)."""
        return {nid: {**d.pf_state, **d.inputs, **d.opf} for nid, d in self.networks.items()}

    def macro(self) -> dict[str, Any]:
        """``n_networks`` and group -> the mean over the networks of their mean entropy."""
        means = [d.mean_entropy() for d in self.networks.values()]
        out: dict[str, Any] = {"n_networks": len(means)}
        for g in (*GROUPS, "all"):
            v = [m[g] for m in means if np.isfinite(m[g])]
            out[g] = float(np.mean(v)) if v else None
        return out

    def to_dict(self) -> dict[str, Any]:
        """The ``diversity`` entry of ``stats.json``: ``networks`` and ``macro``."""
        return {
            "networks": {nid: d.to_dict() for nid, d in sorted(self.networks.items())},
            "macro": _jsonable(self.macro()),
        }


# ---------------------------------------------------------------------------------- the dataset


def _opf(
    root: Path, networks: Mapping[int, str], avail: Callable[[NDArray[np.int64]], Any]
) -> tuple[dict[str, dict[str, Histogram]], dict[str, dict[str, Any]]]:
    """Network id -> OPF histograms, and -> its active-set diversity; both empty without
    ``opf/opf_meta``. ``avail``: the scenarios' renewable power available (W)."""
    path = root / "opf" / "opf_meta"
    stored = stored_columns(path)
    if not stored:
        return {}, {}
    table = read_table(path, columns=[c for c in OPF_META if c in stored])
    if {"opf_status", "verified"} <= stored:
        labels = table.filter(opf_label_mask(table)).sort_by("scenario_id")
    else:  # no verification: no label
        labels = table.slice(0, 0)
    sid = labels["scenario_id"].to_numpy()
    scenario = {
        name: floats(labels, name) if name in stored else np.full(sid.size, np.nan)
        for name in ("source_c1", "source_p_w", "curtailment_w")
    }
    a = np.asarray(avail(sid), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        scenario["curtailment_fraction"] = np.where(
            a > 0, scenario.pop("curtailment_w") / a, np.nan
        )
    hists = unit_histograms(
        root / "opf" / "opf_der",
        {"c1": "der_c1", "p_w": "der_p_w", "q_var": "der_q_var"},
        [],
        sid,
        networks,
    )
    net_all = table["scenario_id"].to_numpy() >> NETWORK_SHIFT
    net = sid >> NETWORK_SHIFT
    active: dict[str, dict[str, Any]] = {}
    for i in np.unique(net_all).tolist():
        nid, mine = networks[i], net == i
        own = {
            q: value_histogram(v[mine]) for q, v in scenario.items() if np.isfinite(v[mine]).any()
        }
        hists[nid] = own | hists.get(nid, {})
        active[nid] = _active_set(labels.filter(pa.array(mine)))
    return hists, active


def _ordered(hists: Mapping[str, Histogram], names: Sequence[str]) -> dict[str, Histogram]:
    return {q: hists[q] for q in names if q in hists}


def diversity(
    root: Path,
    stats: Mapping[str, NetworkStats] | None = None,
    *,
    max_loads: int = 64,
    lags: Sequence[int] = LAGS,
) -> Diversity:
    """The diversity of the dataset in ``root``. ``stats``: its
    :func:`~gridfm_datakit_distr.stats.physics.physics` (computed at the dataset's voltage
    limits when not given); ``max_loads``: loads sampled per variant; ``lags``: the QSTS
    autocorrelation lags. ``ValueError`` if a done unit's part of a table read is missing."""
    manifest = Manifest.load(root)
    tables = ["scenarios/scenario_meta", "scenarios/loads", "scenarios/der"]
    check_parts(root, [*tables, "opf/opf_meta", "opf/opf_der"], manifest)
    if stats is None:
        limits = manifest.config["networks"]["voltage_limits"]
        stats = physics(root, float(limits["vmin_pu"]), float(limits["vmax_pu"]))
    networks = {
        int(r["network_idx"]): str(r["network_id"])
        for r in read_table(
            root / "catalog" / "networks", columns=["network_idx", "network_id"]
        ).to_pylist()
    }
    path = root / tables[0]
    meta = read_table(path, columns=[c for c in META if c in stored_columns(path)])
    done = meta.filter(pc.equal(meta["pf_status"], pa.scalar("converged"))).sort_by("scenario_id")
    keep = done["scenario_id"].to_numpy()
    loads, der = _Loads(max_loads), ScenarioSums("p_w", "avail")
    unit = unit_histograms(
        root / tables[1], {"p_w": "load_p_w"}, ["element_idx", "q_var"], keep, networks, loads
    )
    der_hists = unit_histograms(
        root / tables[2],
        {"p_avail_w": "der_p_avail_w"},
        ["p_w", "der_type", "s_rated_va"],
        keep,
        networks,
        lambda t: _der_part(der, t),
    )
    scenario = {
        "p_load_w": loads.sums.at("p_w", keep),
        "q_load_var": loads.sums.at("q_var", keep),
        **{q: floats(done, q) for q in INPUTS if q in done.column_names},
    }
    opf_hists, active = _opf(root, networks, lambda ids: der.at("avail", ids))
    corrs: dict[str, list[NDArray[np.float64]]] = {}
    for key, m in sorted(loads.moments.items()):
        c = m.correlation()
        if c is not None:
            corrs.setdefault(networks[key >> 16], []).append(c)
    p_net = loads.sums.at("p_w", keep) - np.nan_to_num(der.at("p_w", keep))
    qsts = temporal(root, meta, networks, (keep, p_net), lags)
    net = keep >> NETWORK_SHIFT
    index = {nid: i for i, nid in networks.items()}
    out: dict[str, NetworkDiversity] = {}
    for nid in sorted({str(n) for n in meta["network_id"].to_pylist()}):
        mine = net == index[nid]
        own = {
            q: value_histogram(v[mine]) for q, v in scenario.items() if np.isfinite(v[mine]).any()
        }
        d = NetworkDiversity(
            nid,
            pf_state=_ordered(stats[nid].histograms if nid in stats else {}, PF_STATE),
            inputs=_ordered(own | unit.get(nid, {}) | der_hists.get(nid, {}), INPUTS),
            opf=_ordered(opf_hists.get(nid, {}), OPF),
            states=_states(done["state_id"].filter(pa.array(mine)).to_pylist()),
            opf_active_set=active.get(nid),
            temporal=qsts.get(nid),
        )
        if nid in corrs:
            d.spatial_load_correlation, d.operating_space = _correlations(corrs[nid])
        out[nid] = d
    return Diversity(out)


# ----------------------------------------------------------------------------------------- text


def _f(x: Any, fmt: str = ".3f") -> str:
    return "-" if x is None else format(x, fmt)


def diversity_text(
    diversity: Mapping[str, Any], topology: Mapping[str, Mapping[str, Any]] | None = None
) -> str:
    """A short text report of :meth:`Diversity.to_dict` (and of
    :func:`~gridfm_datakit_distr.stats.topology.topology_summary`)."""
    macro = diversity["macro"]
    lines = [
        f"diversity (mean normalized entropy over {macro['n_networks']} networks): "
        + ", ".join(f"{g} {_f(macro[g])}" for g in (*GROUPS, "all"))
    ]
    for nid, d in diversity["networks"].items():
        m, s = d["mean_entropy"], d["states"]
        line = (
            f"  {nid}: entropy "
            + ", ".join(f"{g} {_f(m[g])}" for g in (*GROUPS, "all"))
            + f"; states {s['n_unique']} of {s['n_scenarios']} (H {_f(s['normalized_entropy'])})"
        )
        if "spatial_load_correlation" in d:
            c, o = d["spatial_load_correlation"], d["operating_space"]
            line += (
                f"; load correlation {_f(c['mean'])} (p10 {_f(c['p10'])}, p90 {_f(c['p90'])}); "
                f"participation ratio {_f(o['participation_ratio'], '.2f')} of "
                f"{_f(o['dim'], '.1f')}, top-3 variance {_f(o['top3_variance'])}"
            )
        lines.append(line)
        if "opf_active_set" in d:
            a = d["opf_active_set"]
            hold = a["controls_hold_rate"]
            lines.append(
                f"    opf: {a['n_labels']} labels; binding patterns "
                f"{a['n_unique_binding_patterns']} (H {_f(a['binding_pattern_entropy'])}); "
                f"count tuples {a['n_unique_active_count_tuples']}; class "
                + (", ".join(f"{k} {v}" for k, v in a["opf_class_counts"].items()) or "none")
                + f" (H {_f(a['opf_class_entropy'])})"
                + ("" if hold is None else f"; controls_hold {hold:.1%}")
            )
        if "temporal" in d:
            t = d["temporal"]
            acf = t["p_net"]["acf"]
            lag = next(iter(acf), None)
            events = ", ".join(f"{k} {v}" for k, v in t["events"].items()) or "none"
            lines.append(
                f"    qsts: {t['n_trajectories']} trajectories; p_net acf"
                + ("" if lag is None else f"[{lag}] {_f(acf[lag])}")
                + f"; ramp p95 {_f(t['delta_p_norm'].get('p95'))} of peak, "
                f"|dV| p95 {_f(t['delta_vm_pu'].get('p95'), '.4f')} pu; events {events}"
            )
    for nid, t in (topology or {}).items():
        rx = t["r_over_x"]
        lines.append(
            f"  {nid}: {t['n_buses']} buses, {t['n_lines']} lines, {t['n_transformers']} "
            f"transformers, {t['n_galvanic_zones']} galvanic zones, cyclomatic "
            f"{t['cyclomatic_number']}, neutral {t['neutral_representation']}, R/X p50 "
            f"{_f(rx['p50'], '.2f')}"
        )
    return "\n".join(lines) + "\n"
