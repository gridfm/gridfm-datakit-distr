"""Power balance of a positive-sequence export, as gridfm-datakit computes it."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.views.posseq import BASE_MVA


def power_balance(bus: pa.Table, branch: pa.Table, sn_mva: float = BASE_MVA) -> NDArray[np.float64]:
    """Largest |P| or |Q| mismatch (MW, MVAr) of every scenario: datakit's
    ``utils/power_balance.compute_bus_balance`` (injection - branch flows - shunt), per scenario
    in the order of first appearance in ``bus``."""
    sid = bus.column("load_scenario_idx").to_numpy()
    scenarios, first = np.unique(sid, return_index=True)
    scenarios = scenarios[np.argsort(first)]
    col = {c: bus.column(c).to_numpy() for c in ("Pd", "Qd", "Pg", "Qg", "Vm", "GS", "BS")}
    flow = {c: branch.column(c).to_numpy() for c in ("from_bus", "to_bus", "pf", "pt", "qf", "qt")}
    bus_rows = _rows_of(sid)
    branch_rows = _rows_of(branch.column("load_scenario_idx").to_numpy())
    none = np.zeros(0, dtype=np.intp)
    out = np.zeros(len(scenarios))
    for k, s in enumerate(scenarios.tolist()):
        rows, brows = bus_rows[s], branch_rows.get(s, none)
        n = rows.size
        b = {c: x[rows] for c, x in col.items()}
        f, t = flow["from_bus"][brows], flow["to_bus"][brows]
        p_out = np.bincount(f, flow["pf"][brows], n) + np.bincount(t, flow["pt"][brows], n)
        q_out = np.bincount(f, flow["qf"][brows], n) + np.bincount(t, flow["qt"][brows], n)
        v2 = b["Vm"] ** 2
        p_mis = b["Pg"] - b["Pd"] - p_out - b["GS"] * v2 * sn_mva
        q_mis = b["Qg"] - b["Qd"] - q_out + b["BS"] * v2 * sn_mva
        out[k] = np.abs(np.concatenate([p_mis, q_mis])).max()  # a NaN in either shows
    return out


def _rows_of(ids: NDArray[np.int64]) -> dict[int, NDArray[np.intp]]:
    """The row indices of each id, in their original order (one stable sort)."""
    order = np.argsort(ids, kind="stable")
    keys, starts = np.unique(ids[order], return_index=True)
    blocks = np.split(order, starts[1:]) if keys.size else []
    return dict(zip(keys.tolist(), blocks, strict=True))
