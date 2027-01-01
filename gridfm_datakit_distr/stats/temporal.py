"""Temporal statistics of the QSTS trajectories of a dataset (``trajectories/paths``).

A trajectory's series are indexed by ``step_idx`` (its outputs: the ``scenario_meta`` rows of one
``variant_id`` and ``trajectory_id``), NaN at an output without a value:

- ``p_net``: the feeder's net active load, ``Σ scenarios/loads.p_w - Σ scenarios/der.p_w`` (W)
  at the set-points of a converged output;
- ``vm_mean``: the mean phase-to-neutral ``|V|`` (to ground at a bus without a neutral, phase to
  phase in a zone grounded by convention; per unit of each pair's nominal voltage, as in
  :mod:`.physics`) of a converged output (``scenarios/node_results``).

Per network and series:

- ``acf``: lag -> the lag-``k`` autocorrelation ``r_k = Σ_j d_j d_{j+k} / Σ_j d_j²``,
  ``d_j = x_j - x̄``, ``x̄`` and the denominator over the outputs with a value, the numerator over
  the pairs with both; the mean over the trajectories longer than ``k`` with a non-constant
  series (a lag no trajectory reaches is left out; None: no such trajectory);
- ramps ``|x_{j+1} - x_j|`` over consecutive outputs with values: ``delta_p_w`` (W),
  ``delta_p_norm`` (over the network's peak ``|p_net|``), ``delta_vm_pu``, each with its ``n``,
  ``p50``, ``p95``, ``p99``, ``max`` and ``normalized_entropy``
  (:func:`~gridfm_datakit_distr.stats.entropy.value_histogram`'s);
- ``events``: the rows of ``trajectories/events`` per kind, the part before the first ``.`` of
  each space-separated word of ``reason`` (``RegControl``, ``CapControl``, ``trip_ov``,
  ``trip_uv``, ``reconnect``, ``ramp_done``).

The series are held in memory, one value per output (QSTS datasets have few outputs per network).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.io.model_parquet import NODES
from gridfm_datakit_distr.io.reader import VariantTables, node_voltages, read_table_or_none
from gridfm_datakit_distr.io.writer import part_key
from gridfm_datakit_distr.model.pairs import pair_nominal_v, pair_voltages, phase_neutral_pairs
from gridfm_datakit_distr.stats.entropy import histogram_entropy, value_histogram
from gridfm_datakit_distr.stats.streaming import NETWORK_SHIFT, VARIANT_SHIFT, lookup

LAGS = (1, 2, 4, 12, 24, 96)
"""Default autocorrelation lags (outputs)."""


def acf(x: NDArray[np.float64], lag: int) -> float:
    """The lag-``lag`` autocorrelation of series ``x`` (NaN: no value); NaN for a lag outside
    ``[1, len(x))``, fewer than two values, a constant series or no pair at that lag."""
    ok = np.isfinite(x)
    if not 1 <= lag < x.size or ok.sum() < 2:
        return float("nan")
    d = np.where(ok, x - x[ok].mean(), np.nan)
    den = float(np.nansum(d * d))
    prod = d[:-lag] * d[lag:]
    if not (den > 0 and np.isfinite(prod).any()):
        return float("nan")
    return float(np.nansum(prod) / den)


def _ramps(deltas: NDArray[np.float64]) -> dict[str, Any]:
    a = np.abs(deltas[np.isfinite(deltas)])
    if not a.size:
        return {"n": 0}
    p50, p95, p99 = np.percentile(a, [50, 95, 99]).tolist()
    entropy = histogram_entropy(value_histogram(a))
    return {
        "n": int(a.size),
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max": float(a.max()),
        "normalized_entropy": None if np.isnan(entropy) else entropy,
    }


def _series_stats(series: Sequence[NDArray[np.float64]], lags: Sequence[int]) -> dict[str, Any]:
    acfs: dict[str, float | None] = {}
    for lag in lags:
        r = [acf(x, lag) for x in series if x.size > lag]
        r = [v for v in r if np.isfinite(v)]
        if any(x.size > lag for x in series):
            acfs[str(lag)] = float(np.mean(r)) if r else None
    return {"acf": acfs}


def _vm_mean(root: Path, sids: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """The converged outputs of ``sids`` (sorted) and their :mod:`vm_mean <.temporal>`."""
    out_ids, out_vm = [], []
    layout: dict[int, tuple[int, NDArray[np.int64], NDArray[np.float64]]] = {}
    for part in sorted((root / "scenarios" / "node_results").glob("part-*.parquet")):
        table = pq.read_table(part)
        if table.num_rows == 0:
            continue
        first = int(table.column("scenario_id")[0].as_py())
        if not np.isin(first, sids):
            continue
        key = first >> VARIANT_SHIFT
        if key not in layout:
            stored = VariantTables(root, part_key(key >> 16, key & 0xFFFF))
            model = stored.model()
            convention = (
                stored.tables[NODES].column("ground_by_convention").to_numpy(zero_copy_only=False)
            )
            pairs = phase_neutral_pairs(model, set(np.flatnonzero(convention).tolist()))
            layout[key] = (len(model.nodes), pairs, pair_nominal_v(model, pairs))
        n_nodes, pairs, pair_nom = layout[key]
        ids, v = node_voltages(table, n_nodes, part)
        out_ids.append(ids)
        out_vm.append((np.abs(pair_voltages(v, pairs)) / pair_nom).mean(axis=1))
    if not out_ids:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    ids, vm = np.concatenate(out_ids), np.concatenate(out_vm)
    order = np.argsort(ids)
    return ids[order], vm[order]


def _trajectories(meta: pa.Table) -> list[NDArray[np.int64]]:
    """Each trajectory's output scenario ids by step (-1: a step without a row)."""
    rows = meta.filter(pc.is_valid(meta["trajectory_id"])).sort_by(
        [("variant_id", "ascending"), ("trajectory_id", "ascending"), ("step_idx", "ascending")]
    )
    if rows.num_rows == 0:
        return []
    sid, step = rows["scenario_id"].to_numpy(), rows["step_idx"].to_numpy()
    vid = np.array(rows["variant_id"].to_pylist())
    tid = rows["trajectory_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, (vid[1:] != vid[:-1]) | (tid[1:] != tid[:-1])])
    out = []
    for s, t in zip(np.split(sid, starts[1:]), np.split(step, starts[1:]), strict=True):
        ids = np.full(int(t.max()) + 1, -1, dtype=np.int64)
        ids[t] = s
        out.append(ids)
    return out


def _events(root: Path) -> dict[str, dict[str, int]]:
    table = read_table_or_none(root / "trajectories" / "events", columns=["network_id", "reason"])
    out: dict[str, Counter[str]] = {}
    if table is not None:
        for nid, reason in zip(
            table["network_id"].to_pylist(), table["reason"].to_pylist(), strict=True
        ):
            kinds = out.setdefault(str(nid), Counter())
            kinds.update(word.split(".", 1)[0] for word in str(reason or "").split())
    return {nid: dict(sorted(c.items())) for nid, c in out.items()}


def temporal(
    root: Path,
    meta: pa.Table,
    networks: Mapping[int, str],
    p_net: tuple[NDArray[np.int64], NDArray[np.float64]],
    lags: Sequence[int] = LAGS,
) -> dict[str, dict[str, Any]]:
    """Network id -> its temporal statistics; empty without ``trajectories/paths`` or the QSTS
    columns of ``meta`` (the dataset's ``scenario_meta`` rows: ``scenario_id``, ``variant_id``,
    ``trajectory_id``, ``step_idx``). ``networks``: network index -> id; ``p_net``: the converged
    scenarios' ids (sorted) and their ``p_net``."""
    needed = {"scenario_id", "variant_id", "trajectory_id", "step_idx"}
    if read_table_or_none(root / "trajectories" / "paths", ["trajectory_id"]) is None or not (
        needed <= set(meta.column_names)
    ):
        return {}
    paths = _trajectories(meta)
    all_ids = np.concatenate(paths) if paths else np.zeros(0, dtype=np.int64)
    vm_ids, vm = _vm_mean(root, np.sort(all_ids[all_ids >= 0]))
    events = _events(root)
    by_network: dict[str, list[tuple[NDArray[np.float64], NDArray[np.float64]]]] = {}
    for ids in paths:
        nid = networks[int(ids[ids >= 0][0]) >> NETWORK_SHIFT]
        by_network.setdefault(nid, []).append((lookup(*p_net, ids), lookup(vm_ids, vm, ids)))
    out: dict[str, dict[str, Any]] = {}
    for nid, series in sorted(by_network.items()):
        p = [s[0] for s in series]
        v = [s[1] for s in series]
        dp = np.concatenate([np.diff(x) for x in p])
        peak = max((float(np.nanmax(np.abs(x))) for x in p if np.isfinite(x).any()), default=0.0)
        out[nid] = {
            "n_trajectories": len(series),
            "p_net": _series_stats(p, lags),
            "vm_mean": _series_stats(v, lags),
            "delta_p_w": _ramps(dp),
            "delta_p_norm": _ramps(dp / peak if peak > 0 else np.zeros(0)),
            "delta_vm_pu": _ramps(np.concatenate([np.diff(x) for x in v])),
            "events": events.get(nid, {}),
        }
    return out
