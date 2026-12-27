"""Sequence and multi-period planned-window views for machine learning (engine-free).

Two datasets built on :class:`~gridfm_datakit_distr.views.factor_graph.FactorGraphDataset`:

- :class:`SequenceGraphDataset`: fixed-length windows of consecutive labelled QSTS outputs
  (:func:`~gridfm_datakit_distr.io.sequences.dataset_windows`), each item a tuple of ``length``
  :class:`~gridfm_datakit_distr.views.factor_graph.FactorGraph` instances from one trajectory
  and one split.
- :class:`WindowGraphDataset`: planned multi-period windows from ``plans/*``
  (:func:`~gridfm_datakit_distr.io.windows.read_windows`), each item a
  :class:`PlannedWindowGraph` aligning the ``H`` per-unit graphs of the window's periods with the
  planned active/reactive dispatches (per unit of ``S_b``) and the storage energy trajectory (J).

A split table of several splits needs ``split``: neither view pools the splits of a table, so no
item mixes the outputs of two splits.

Imports none of OpenDSS, CasADi, PyTorch or ``evaluation/``. :func:`to_hetero_window` converts a
:class:`PlannedWindowGraph` to a list of PyTorch Geometric ``HeteroData`` objects on demand.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from gridfm_datakit_distr.io.sequences import dataset_windows
from gridfm_datakit_distr.io.splits import select_scenarios
from gridfm_datakit_distr.io.windows import read_windows, verified_plan_mask
from gridfm_datakit_distr.views.factor_dataset import FactorGraphDataset, _devices_of
from gridfm_datakit_distr.views.factor_schema import (
    DEFAULT_CACHE_SIZE,
    FactorGraph,
    FloatArray,
    IntArray,
    Task,
)

__all__ = [
    "PlannedWindowGraph",
    "SequenceGraphDataset",
    "WindowGraphDataset",
    "to_hetero_window",
]

_WindowKey = tuple[str, str, int, int]
"""``(run_id, variant_id, trajectory_id, window_id)``."""


class SequenceGraphDataset:
    """Consecutive labelled QSTS outputs as tuples of :class:`FactorGraph`, within one trajectory
    and one split (:func:`~gridfm_datakit_distr.io.sequences.dataset_windows`); a ``splits``
    table of several splits needs ``split`` (``ValueError`` without it)."""

    def __init__(
        self,
        root: Path,
        length: int,
        *,
        stride: int = 1,
        task: Task = "pf",
        splits: pa.Table | Path | None = None,
        split: str | None = None,
        s_base_va: float | None = None,
        cache_size: int = DEFAULT_CACHE_SIZE,
    ) -> None:
        self.root = root
        self.length = length
        self.stride = stride
        self.task = task
        wins = dataset_windows(root, length, stride=stride, task=task, splits=splits, split=split)
        self.window_ids: tuple[IntArray, ...] = tuple(wins)
        unique_ids = np.unique(np.concatenate(wins)).tolist() if wins else []
        self.graphs = FactorGraphDataset(
            root,
            task=task,
            scenario_ids=unique_ids,
            s_base_va=s_base_va,
            cache_size=cache_size,
        )

    def __len__(self) -> int:
        return len(self.window_ids)

    def __getitem__(self, i: int) -> tuple[FactorGraph, ...]:
        """The ``i``-th window, loaded in one batched read of its ``length`` scenarios."""
        return tuple(self.graphs.load(self.window_ids[i].tolist()))

    def __iter__(self) -> Iterator[tuple[FactorGraph, ...]]:
        for i in range(len(self)):
            yield self[i]


@dataclass(frozen=True, slots=True, eq=False)
class PlannedWindowGraph:
    """One multi-period planned window aligned with its ``H`` per-unit factor graphs."""

    run_id: str
    network_id: str
    variant_id: str
    trajectory_id: int
    window_id: int
    start_step: int
    horizon: int
    storage_mode: str
    terminal_rule: str
    plan_verified: bool
    replay_status: str | None
    objective_eur: float | None
    cost_eur: float | None
    graphs: tuple[FactorGraph, ...]
    """The ``H`` per-unit factor graphs of periods ``k = 0 .. H - 1``, in order."""
    dt_s: FloatArray
    """``(H,)``: duration of each period (s)."""
    source_p_pu: FloatArray
    """``(H,)``: planned source active power per period, per unit of ``S_b``."""
    period_eur: FloatArray
    """``(H,)``: planned energy cost per period (EUR; NaN if unpriced)."""
    unit_device: IntArray
    """``(U,)``: device index into ``graphs[0].static.devices`` of each controllable unit."""
    p_pu: FloatArray
    """``(H, U)``: planned active injection per period and unit, per unit of ``S_b``."""
    q_pu: FloatArray
    """``(H, U)``: planned reactive injection per period and unit, per unit of ``S_b``."""
    p_min_pu: FloatArray
    """``(H, U)``: active lower bound per period and unit, per unit of ``S_b``."""
    p_max_pu: FloatArray
    """``(H, U)``: active upper bound per period and unit, per unit of ``S_b``."""
    q_max_pu: FloatArray
    """``(H, U)``: reactive magnitude limit per period and unit, per unit of ``S_b``."""
    s_rated_pu: FloatArray
    """``(H, U)``: apparent-power rating per period and unit, per unit of ``S_b``."""
    storage_device: IntArray
    """``(B,)``: device index into ``graphs[0].static.devices`` of each storage unit."""
    e_planned_j: FloatArray
    """``(H + 1, B)``: planned stored energy at boundaries ``0 .. H`` (J)."""
    e_lo_j: FloatArray
    """``(H + 1, B)``: lower energy bound at boundaries ``0 .. H`` (J)."""
    e_hi_j: FloatArray
    """``(H + 1, B)``: upper energy bound at boundaries ``0 .. H`` (J)."""


def _group_by_window(table: pa.Table) -> dict[_WindowKey, list[dict[str, Any]]]:
    grouped: dict[_WindowKey, list[dict[str, Any]]] = {}
    for row in table.to_pylist():
        key: _WindowKey = (
            str(row["run_id"]),
            str(row["variant_id"]),
            int(row["trajectory_id"]),
            int(row["window_id"]),
        )
        grouped.setdefault(key, []).append(row)
    return grouped


class WindowGraphDataset:
    """Multi-period planned windows of a QSTS dataset as :class:`PlannedWindowGraph`.

    By default keeps only complete, verified plans (``only_verified=True``). Passing ``splits``
    and/or ``split`` keeps only windows whose every period falls in the selected split; a table
    of several splits needs ``split`` (``ValueError`` without it,
    :func:`~gridfm_datakit_distr.io.splits.select_scenarios` ``one_split``), and ``split`` alone
    is refused on QSTS datasets.
    """

    def __init__(
        self,
        root: Path,
        *,
        run_id: str | None = None,
        only_verified: bool = True,
        splits: pa.Table | Path | None = None,
        split: str | None = None,
        s_base_va: float | None = None,
        cache_size: int = DEFAULT_CACHE_SIZE,
    ) -> None:
        self.root = root
        self.graphs = FactorGraphDataset(
            root, task="pf", scenario_ids=[], s_base_va=s_base_va, cache_size=cache_size
        )
        reader = self.graphs.reader
        allowed: set[int] | None = None
        if splits is not None or split is not None:
            allowed = set(select_scenarios(reader, "pf", splits, split, one_split=True).tolist())
        meta = reader.meta
        if "trajectory_id" not in meta.column_names or "step_idx" not in meta.column_names:
            self._sid_of: dict[tuple[str, int, int], int] = {}
        else:
            self._sid_of = {
                (str(v), int(r), int(j)): int(sid)
                for sid, v, r, j in zip(
                    meta["scenario_id"].to_numpy().tolist(),
                    meta["variant_id"].to_pylist(),
                    meta["trajectory_id"].to_pylist(),
                    meta["step_idx"].to_pylist(),
                    strict=True,
                )
                if r is not None and j is not None
            }
        tables = read_windows(root)
        wins = tables["plans/windows"]
        steps_by_win = _group_by_window(tables["plans/window_steps"])
        actions_by_win = _group_by_window(tables["plans/window_actions"])
        energy_by_win = _group_by_window(tables["plans/window_energy"])
        mask = verified_plan_mask(wins, wins) if wins.num_rows else np.zeros(0, dtype=bool)
        selected: list[tuple[dict[str, Any], list[int], list[dict[str, Any]]]] = []
        for idx, row in enumerate(wins.to_pylist()):
            if run_id is not None and row["run_id"] != run_id:
                continue
            if only_verified and not bool(mask[idx]):
                continue
            if not bool(row["complete"]):
                continue
            key: _WindowKey = (
                str(row["run_id"]),
                str(row["variant_id"]),
                int(row["trajectory_id"]),
                int(row["window_id"]),
            )
            step_rows = sorted(steps_by_win.get(key, ()), key=lambda r: int(r["k"]))
            if len(step_rows) != int(row["horizon"]):
                continue
            sids: list[int] = []
            ok = True
            for sr in step_rows:
                sid = self._sid_of.get(
                    (str(row["variant_id"]), int(row["trajectory_id"]), int(sr["step_idx"]))
                )
                if sid is None or (allowed is not None and sid not in allowed):
                    ok = False
                    break
                sids.append(sid)
            if ok:
                selected.append((row, sids, step_rows))
        self._windows = selected
        self._actions = actions_by_win
        self._energy = energy_by_win

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, i: int) -> PlannedWindowGraph:
        row, sids, step_rows = self._windows[i]
        key: _WindowKey = (
            str(row["run_id"]),
            str(row["variant_id"]),
            int(row["trajectory_id"]),
            int(row["window_id"]),
        )
        graphs = tuple(self.graphs.load(sids))
        for k, (g, sr) in enumerate(zip(graphs, step_rows, strict=True)):
            if g.static.state_id != str(sr["state_id"]):
                raise ValueError(
                    f"window {key} period {k}: stored state_id {sr['state_id']!r} "
                    f"differs from scenario {g.scenario_id}'s {g.static.state_id!r}"
                )
        h = int(row["horizon"])
        s_base = graphs[0].static.s_base_va
        dev = graphs[0].static.devices
        dt_s = np.array([float(sr["dt_s"]) for sr in step_rows], dtype=np.float64)
        source_p_pu = np.array(
            [float(sr["source_p_w"]) / s_base for sr in step_rows], dtype=np.float64
        )
        period_eur = np.array(
            [np.nan if sr["cost_eur"] is None else float(sr["cost_eur"]) for sr in step_rows],
            dtype=np.float64,
        )
        act_rows = self._actions.get(key, ())
        unit_eidx = sorted({int(r["element_idx"]) for r in act_rows})
        unit_pos = {e: u for u, e in enumerate(unit_eidx)}
        u_cnt = len(unit_eidx)
        unit_device = (
            _devices_of(dev, np.array(unit_eidx, dtype=np.int64), sids[0])
            if u_cnt
            else np.zeros(0, dtype=np.int64)
        )
        p_pu = np.zeros((h, u_cnt), dtype=np.float64)
        q_pu = np.zeros((h, u_cnt), dtype=np.float64)
        p_min_pu = np.zeros((h, u_cnt), dtype=np.float64)
        p_max_pu = np.zeros((h, u_cnt), dtype=np.float64)
        q_max_pu = np.zeros((h, u_cnt), dtype=np.float64)
        s_rated_pu = np.zeros((h, u_cnt), dtype=np.float64)
        for ar in act_rows:
            k, u = int(ar["k"]), unit_pos[int(ar["element_idx"])]
            p_pu[k, u] = float(ar["p_w"]) / s_base
            q_pu[k, u] = float(ar["q_var"]) / s_base
            p_min_pu[k, u] = float(ar["p_min_w"]) / s_base
            p_max_pu[k, u] = float(ar["p_max_w"]) / s_base
            q_max_pu[k, u] = float(ar["q_max_var"]) / s_base
            s_rated_pu[k, u] = float(ar["s_rated_va"]) / s_base
        en_rows = self._energy.get(key, ())
        bess_eidx = sorted({int(r["element_idx"]) for r in en_rows})
        bess_pos = {e: b for b, e in enumerate(bess_eidx)}
        b_cnt = len(bess_eidx)
        storage_device = (
            _devices_of(dev, np.array(bess_eidx, dtype=np.int64), sids[0])
            if b_cnt
            else np.zeros(0, dtype=np.int64)
        )
        e_planned_j = np.zeros((h + 1, b_cnt), dtype=np.float64)
        e_lo_j = np.zeros((h + 1, b_cnt), dtype=np.float64)
        e_hi_j = np.zeros((h + 1, b_cnt), dtype=np.float64)
        for er in en_rows:
            b_idx, u = int(er["boundary"]), bess_pos[int(er["element_idx"])]
            e_planned_j[b_idx, u] = float(er["e_planned_j"])
            e_lo_j[b_idx, u] = float(er["e_lo_j"])
            e_hi_j[b_idx, u] = float(er["e_hi_j"])
        return PlannedWindowGraph(
            run_id=str(row["run_id"]),
            network_id=str(row["network_id"]),
            variant_id=str(row["variant_id"]),
            trajectory_id=int(row["trajectory_id"]),
            window_id=int(row["window_id"]),
            start_step=int(row["start_step"]),
            horizon=h,
            storage_mode=str(row["storage_mode"]),
            terminal_rule=str(row["terminal_rule"]),
            plan_verified=bool(row["plan_verified"]),
            replay_status=None if row["replay_status"] is None else str(row["replay_status"]),
            objective_eur=None if row["objective_eur"] is None else float(row["objective_eur"]),
            cost_eur=None if row["cost_eur"] is None else float(row["cost_eur"]),
            graphs=graphs,
            dt_s=dt_s,
            source_p_pu=source_p_pu,
            period_eur=period_eur,
            unit_device=unit_device,
            p_pu=p_pu,
            q_pu=q_pu,
            p_min_pu=p_min_pu,
            p_max_pu=p_max_pu,
            q_max_pu=q_max_pu,
            s_rated_pu=s_rated_pu,
            storage_device=storage_device,
            e_planned_j=e_planned_j,
            e_lo_j=e_lo_j,
            e_hi_j=e_hi_j,
        )

    def __iter__(self) -> Iterator[PlannedWindowGraph]:
        for i in range(len(self)):
            yield self[i]


def to_hetero_window(window: PlannedWindowGraph, *, dtype: str = "float32") -> list[Any]:
    """Convert ``window`` into a list of ``H`` PyTorch Geometric ``HeteroData`` objects, attaching
    each period's planned dispatch (``device.plan_mask``, ``p_plan_pu``, ``q_plan_pu``), storage
    energy bounds (``device.storage_plan_mask``, ``e_before_j``, ``e_after_j``) and window metadata
    (``window_id``, ``dt_s``, ``source_p_plan_pu``)."""
    from gridfm_datakit_distr.views.torch_graph import require, to_hetero_data

    torch = require("torch")
    real = getattr(torch, dtype)
    out: list[Any] = []
    for k, g in enumerate(window.graphs):
        data = to_hetero_data(g, dtype=dtype)
        n_dev = g.static.devices.kind.size
        plan_mask = np.zeros(n_dev, dtype=bool)
        p_plan = np.zeros(n_dev, dtype=np.float64)
        q_plan = np.zeros(n_dev, dtype=np.float64)
        if window.unit_device.size:
            plan_mask[window.unit_device] = True
            p_plan[window.unit_device] = window.p_pu[k]
            q_plan[window.unit_device] = window.q_pu[k]
        data["device"].plan_mask = torch.as_tensor(plan_mask, dtype=torch.bool)
        data["device"].p_plan_pu = torch.as_tensor(p_plan, dtype=real)
        data["device"].q_plan_pu = torch.as_tensor(q_plan, dtype=real)

        s_mask = np.zeros(n_dev, dtype=bool)
        e_before = np.zeros(n_dev, dtype=np.float64)
        e_after = np.zeros(n_dev, dtype=np.float64)
        if window.storage_device.size:
            s_mask[window.storage_device] = True
            e_before[window.storage_device] = window.e_planned_j[k]
            e_after[window.storage_device] = window.e_planned_j[k + 1]
        data["device"].storage_plan_mask = torch.as_tensor(s_mask, dtype=torch.bool)
        data["device"].e_before_j = torch.as_tensor(e_before, dtype=real)
        data["device"].e_after_j = torch.as_tensor(e_after, dtype=real)

        data.window_id = torch.as_tensor([window.window_id], dtype=torch.long)
        data.dt_s = torch.as_tensor([window.dt_s[k]], dtype=real)
        data.source_p_plan_pu = torch.as_tensor([window.source_p_pu[k]], dtype=real)
        out.append(data)
    return out
