"""Sequence and multi-period planned-window views for machine learning (engine-free).

Two datasets built on :class:`~gridfm_datakit_distr.views.factor_graph.FactorGraphDataset`:

- :class:`SequenceGraphDataset`: fixed-length windows of consecutive labelled QSTS outputs
  (:func:`~gridfm_datakit_distr.io.sequences.dataset_windows`), each item a tuple of ``length``
  :class:`~gridfm_datakit_distr.views.factor_graph.FactorGraph` instances from one trajectory
  and one split.
- :class:`WindowGraphDataset`: planned multi-period windows from ``plans/*``
  (:data:`~gridfm_datakit_distr.io.schema.WINDOW_TABLES`), each item a
  :class:`PlannedWindowGraph` aligning the ``H`` per-unit graphs of the window's periods with the
  planned active/reactive dispatches (per unit of ``S_b``) and the storage energy trajectory (J),
  next to the ex-ante inputs that determine them (tariff, efficiencies, prescribed directions).

A split table of several splits needs ``split``: neither view pools the splits of a table, so no
item mixes the outputs of two splits.

Imports none of OpenDSS, CasADi, PyTorch or ``evaluation/``. :func:`to_hetero_window` converts a
:class:`PlannedWindowGraph` to a list of PyTorch Geometric ``HeteroData`` objects on demand.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import read_table
from gridfm_datakit_distr.io.schema import WINDOW_TABLES
from gridfm_datakit_distr.io.sequences import dataset_windows
from gridfm_datakit_distr.io.splits import select_scenarios
from gridfm_datakit_distr.io.windows import duplicated_keys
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

_KEY = ["run_id", "variant_id", "trajectory_id", "window_id"]
"""The key of a window in every ``plans/*`` table."""
_STEP_OF = ["variant_id", "trajectory_id", "step_idx"]
"""The columns that name a window period's output in ``scenarios/scenario_meta`` (a variant id
holds its network's)."""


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
    """One multi-period planned window aligned with its ``H`` per-unit factor graphs.

    Its fields fall in three groups, to keep a model's inputs apart from its targets:

    - ex-ante inputs, declared before the window is solved: the graphs (each period's realised
      inputs: perfect foresight), ``dt_s``, the bounds ``p_min_pu`` to ``s_rated_pu``, the
      initial energy ``e_planned_j[0]`` with the limits ``e_lo_j`` and ``e_hi_j``, the tariff
      (``buy_eur_per_mwh``, ``sell_eur_per_mwh``, ``use_eur_per_mwh``), the efficiencies
      ``eta_ch`` and ``eta_dis``, ``terminal_rule`` with ``terminal_value_eur_per_mwh``, and
      ``storage_mode`` with ``charging``;
    - planned labels, the solution: ``p_pu``, ``q_pu``, ``source_p_pu``, ``period_eur``,
      ``e_planned_j[1:]``, ``objective_eur`` and ``cost_eur``;
    - diagnostics, never inputs: ``plan_verified`` and ``replay_status``.

    The tariff, the efficiencies and the terminal value are those the manifest declares
    (``scenarios.plans``, ``scenarios.storage``) for the run ``generate`` wrote
    (``scenarios.plans.run_id``); a run written otherwise declares none, and has None there.
    """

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
    """``(H + 1, B)``: planned stored energy at boundaries ``0 .. H`` (J); row 0 is the initial
    energy, an input."""
    e_lo_j: FloatArray
    """``(H + 1, B)``: lower energy bound at boundaries ``0 .. H`` (J)."""
    e_hi_j: FloatArray
    """``(H + 1, B)``: upper energy bound at boundaries ``0 .. H`` (J)."""
    buy_eur_per_mwh: FloatArray | None = None
    """``(H,)``: import price per period (EUR/MWh); None when the dataset declares none."""
    sell_eur_per_mwh: FloatArray | None = None
    """``(H,)``: export price per period (EUR/MWh); None when the dataset declares none."""
    use_eur_per_mwh: FloatArray | None = None
    """``(H,)``: storage AC throughput price per period (EUR/MWh); None when not declared."""
    eta_ch: FloatArray | None = None
    """``(B,)``: charging efficiency of each storage unit; None when not declared."""
    eta_dis: FloatArray | None = None
    """``(B,)``: discharging efficiency of each storage unit; None when not declared."""
    terminal_value_eur_per_mwh: float | None = None
    """Value of the energy left at boundary ``H`` (EUR/MWh) under ``terminal_rule`` ``value``;
    None under another rule or when not declared."""
    charging: NDArray[np.bool_] | None = None
    """``(H, B)``: the prescribed direction of each storage unit, true to charge (zero power
    allowed either way); None unless ``storage_mode`` is ``prescribed``."""


@dataclass(frozen=True, slots=True)
class _Declared:
    """The ex-ante inputs the manifest declares for the run ``generate`` wrote."""

    run_id: str
    horizon: int
    storage_mode: str
    terminal_rule: str
    buy: FloatArray
    sell: FloatArray
    use: FloatArray
    eta_ch: float
    eta_dis: float
    terminal_value: float | None


def _declared(config: Mapping[str, Any]) -> _Declared | None:
    """The run of the manifest ``config``'s ``scenarios.plans`` with the efficiencies of its
    ``scenarios.storage``; None without them."""
    scenarios = config.get("scenarios") or {}
    plans, storage = scenarios.get("plans"), scenarios.get("storage")
    if not plans or not storage:
        return None
    h, tariff = int(plans["horizon"]), plans["tariff"]

    def series(value: float | list[float]) -> FloatArray:  # a constant or one per period
        return np.broadcast_to(np.asarray(value, dtype=np.float64), (h,)).copy()

    value = plans.get("terminal_value_eur_per_mwh")
    return _Declared(
        run_id=str(plans["run_id"]), horizon=h, storage_mode=str(plans["storage_mode"]),
        terminal_rule=str(plans["terminal_rule"]), buy=series(tariff["buy_eur_per_mwh"]),
        sell=series(tariff.get("sell_eur_per_mwh", 0.0)),
        use=series(tariff.get("use_eur_per_mwh", 0.0)), eta_ch=float(storage["eta_charge"]),
        eta_dis=float(storage["eta_discharge"]),
        terminal_value=None if value is None else float(value),
    )  # fmt: skip


def _read_plans(root: Path, name: str, run_id: str | None) -> pa.Table:
    """The rows of ``plans/<name>`` of run ``run_id`` (every run if None), cast to its schema;
    empty without the table. Reads that run's rows alone."""
    expected = WINDOW_TABLES[name]
    try:
        data = read_table(
            root / name, filters=None if run_id is None else [("run_id", "=", run_id)]
        )
    except FileNotFoundError:
        return expected.empty_table()
    return data.cast(expected)


def _blocks(rows: pa.Table, wins: pa.Table, order: tuple[str, ...]) -> tuple[pa.Table, IntArray]:
    """The rows of the windows of ``wins`` (numbered by its ``_w`` column), by window then
    ``order``, and where each window's rows start: ``(len(wins) + 1,)``."""
    rows = rows.join(wins.select([*_KEY, "_w"]), keys=_KEY, join_type="inner")
    rows = rows.sort_by([("_w", "ascending"), *((c, "ascending") for c in order)])
    w = np.asarray(rows["_w"].to_numpy(), dtype=np.int64)
    return rows, np.searchsorted(w, np.arange(wins.num_rows + 1)).astype(np.int64)


def _grid(k: IntArray, element: IntArray, n: int, what: str) -> IntArray:
    """The elements of a window's rows sorted by ``(k, element)``, ``k`` a period or a boundary;
    ``ValueError`` unless they are every ``(k, element)`` of ``k = 0 .. n - 1`` once."""
    units = np.unique(element)
    if not (
        np.array_equal(k, np.repeat(np.arange(n), units.size))
        and np.array_equal(element, np.tile(units, n))
    ):
        raise ValueError(
            f"{what}: {k.size} row(s) for {n} x {units.size} (k, element_idx) keys: a row is "
            "missing, repeated or out of range"
        )
    return units


class WindowGraphDataset:
    """Multi-period planned windows of a QSTS dataset as :class:`PlannedWindowGraph`.

    Keeps the complete windows, and of them only the verified plans by default
    (``only_verified=True``); reads the rows of run ``run_id`` alone when given. Every window
    kept is checked whole at construction: ``ValueError`` unless its ``window_steps`` are its
    periods ``0 .. H - 1``, its ``window_actions`` every period of each controllable unit and its
    ``window_energy`` every boundary ``0 .. H`` of each coupled storage unit, once (a verified
    window with coupled storage needs its energy rows); nothing missing is read as 0. A unit
    absent from every period of a window cannot be told from a unit it does not control.

    Passing ``splits`` and/or ``split`` keeps only windows whose every period falls in the
    selected split; a table of several splits needs ``split`` (``ValueError`` without it,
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
        allowed = None
        if splits is not None or split is not None:
            allowed = select_scenarios(reader, "pf", splits, split, one_split=True)
        self._declared = _declared(reader.manifest.config)
        wins = _read_plans(root, "plans/windows", run_id)
        keep = wins["complete"]
        if only_verified:
            keep = pc.and_(keep, wins["plan_verified"])
        wins = wins.filter(keep).sort_by([(c, "ascending") for c in _KEY])
        if n := duplicated_keys(wins, tuple(_KEY)):
            raise ValueError(f"{root}: plans/windows holds {n} row(s) of a repeated key {_KEY}")
        self._wins = wins.append_column("_w", pa.array(np.arange(wins.num_rows), pa.int64()))
        self._keys = list(zip(*(wins[c].to_pylist() for c in _KEY), strict=True))
        self._steps, self._sids, self._kept = self._select(reader.meta, allowed, run_id)
        self._acts, self._a_at = _blocks(
            _read_plans(root, "plans/window_actions", run_id), self._wins, ("k", "element_idx")
        )
        self._energy, self._e_at = _blocks(
            _read_plans(root, "plans/window_energy", run_id),
            self._wins,
            ("boundary", "element_idx"),
        )
        self._check_blocks()

    def _select(
        self, meta: pa.Table, allowed: IntArray | None, run_id: str | None
    ) -> tuple[pa.Table, IntArray, IntArray]:
        """The periods of the windows (``window_steps`` by window and ``k``, each window's rows
        from ``self._s_at``), each period's ``scenario_id`` (-1 for none) and the windows kept:
        every period an output of the dataset, in ``allowed`` if given. ``ValueError`` when the
        periods of a window are not ``0 .. H - 1``."""
        steps = _read_plans(self.root, "plans/window_steps", run_id)
        if set(_STEP_OF) <= set(meta.column_names):  # a snapshot dataset has no trajectory
            outputs = meta.select([*_STEP_OF, "scenario_id"])
            steps = steps.join(outputs, keys=_STEP_OF, join_type="left outer")
        else:
            steps = steps.append_column("scenario_id", pa.nulls(steps.num_rows, pa.int64()))
        steps, self._s_at = _blocks(steps, self._wins, ("k",))
        w, k = _ints(steps, "_w"), _ints(steps, "k")
        wrong = np.diff(self._s_at) != _ints(self._wins, "horizon")
        np.logical_or.at(wrong, w, k != np.arange(w.size) - self._s_at[w])
        if wrong.any():
            raise ValueError(
                f"{self.root}: window {self._keys[int(np.argmax(wrong))]}: plans/window_steps "
                "are not its periods 0 .. H - 1, once each"
            )
        sids = np.asarray(
            steps["scenario_id"].fill_null(pa.scalar(-1, pa.int64())).to_numpy(), dtype=np.int64
        )
        good = sids >= 0
        if allowed is not None:
            good &= np.isin(sids, allowed)
        ok = np.ones(self._wins.num_rows, dtype=bool)
        np.logical_and.at(ok, w, good)
        return steps, sids, np.flatnonzero(ok)

    def _check_blocks(self) -> None:
        """``ValueError`` unless the actions and energy of every window kept are whole (class
        docstring)."""
        ak, ae = _ints(self._acts, "k"), _ints(self._acts, "element_idx")
        eb, ee = _ints(self._energy, "boundary"), _ints(self._energy, "element_idx")
        bess = pc.equal(self._acts["der_type"], pa.scalar("bess"))
        coupled = np.asarray(pc.and_(bess, pc.is_valid(self._acts["mode"])).to_numpy(), dtype=bool)
        horizon = _ints(self._wins, "horizon")
        verified = np.asarray(self._wins["plan_verified"].to_numpy(), dtype=bool)
        for j in self._kept:
            what = f"{self.root}: window {self._keys[j]}"
            a, b, c, d = self._a_at[j], self._a_at[j + 1], self._e_at[j], self._e_at[j + 1]
            _grid(ak[a:b], ae[a:b], int(horizon[j]), f"{what}: plans/window_actions")
            stored = _grid(eb[c:d], ee[c:d], int(horizon[j]) + 1, f"{what}: plans/window_energy")
            want = np.unique(ae[a:b][coupled[a:b]])
            if (stored.size or verified[j]) and not np.array_equal(stored, want):
                raise ValueError(
                    f"{what}: plans/window_energy holds the storage elements {stored.tolist()}, "
                    f"plans/window_actions the coupled storage elements {want.tolist()}"
                )

    def __len__(self) -> int:
        return int(self._kept.size)

    def __getitem__(self, i: int) -> PlannedWindowGraph:
        j = int(self._kept[i])
        row = self._wins.slice(j, 1).to_pylist()[0]
        h, at = int(row["horizon"]), int(self._s_at[j])
        steps = self._steps.slice(at, h)
        sids = self._sids[at : at + h].tolist()
        graphs = tuple(self.graphs.load(sids))
        for k, (g, state) in enumerate(zip(graphs, steps["state_id"].to_pylist(), strict=True)):
            if g.static.state_id != state:
                raise ValueError(
                    f"window {self._keys[j]} period {k}: stored state_id {state!r} "
                    f"differs from scenario {g.scenario_id}'s {g.static.state_id!r}"
                )
        s_base = graphs[0].static.s_base_va
        acts = self._acts.slice(self._a_at[j], self._a_at[j + 1] - self._a_at[j])
        energy = self._energy.slice(self._e_at[j], self._e_at[j + 1] - self._e_at[j])
        units, bess = _ints(acts, "element_idx")[: acts.num_rows // h], _ints(energy, "element_idx")
        bess = bess[: bess.size // (h + 1)]

        def grid(table: pa.Table, col: str, rows: int, scale: float = 1.0) -> FloatArray:
            values = np.asarray(table[col].to_numpy(), dtype=np.float64)
            return values.reshape(rows, values.size // rows) / scale

        def devices(element_idx: IntArray) -> IntArray:
            return _devices_of(graphs[0].static.devices, element_idx, sids[0])

        charging = None
        if row["storage_mode"] == "prescribed":
            charging = _charging(acts, h, units, bess, f"{self.root}: window {self._keys[j]}")
        return PlannedWindowGraph(
            run_id=str(row["run_id"]), network_id=str(row["network_id"]),
            variant_id=str(row["variant_id"]), trajectory_id=int(row["trajectory_id"]),
            window_id=int(row["window_id"]), start_step=int(row["start_step"]), horizon=h,
            storage_mode=str(row["storage_mode"]), terminal_rule=str(row["terminal_rule"]),
            plan_verified=bool(row["plan_verified"]),
            replay_status=None if row["replay_status"] is None else str(row["replay_status"]),
            objective_eur=None if row["objective_eur"] is None else float(row["objective_eur"]),
            cost_eur=None if row["cost_eur"] is None else float(row["cost_eur"]),
            graphs=graphs, dt_s=grid(steps, "dt_s", h).ravel(),
            source_p_pu=grid(steps, "source_p_w", h, s_base).ravel(),
            period_eur=grid(steps, "cost_eur", h).ravel(),  # a null cost reads NaN
            unit_device=devices(units), p_pu=grid(acts, "p_w", h, s_base),
            q_pu=grid(acts, "q_var", h, s_base), p_min_pu=grid(acts, "p_min_w", h, s_base),
            p_max_pu=grid(acts, "p_max_w", h, s_base), q_max_pu=grid(acts, "q_max_var", h, s_base),
            s_rated_pu=grid(acts, "s_rated_va", h, s_base), storage_device=devices(bess),
            e_planned_j=grid(energy, "e_planned_j", h + 1), e_lo_j=grid(energy, "e_lo_j", h + 1),
            e_hi_j=grid(energy, "e_hi_j", h + 1), charging=charging,
            **self._ex_ante(row, bess.size),
        )  # fmt: skip

    def _ex_ante(self, row: Mapping[str, Any], b: int) -> dict[str, Any]:
        """The tariff, efficiencies (``b`` storage units) and terminal value the manifest declares
        for ``row``'s run; none for another run. ``ValueError`` when the window's horizon, storage
        mode or terminal rule is not the declared one."""
        d = self._declared
        if d is None or d.run_id != row["run_id"]:
            return {}
        stored = (row["horizon"], row["storage_mode"], row["terminal_rule"])
        if stored != (d.horizon, d.storage_mode, d.terminal_rule):
            raise ValueError(
                f"{self.root}: window {tuple(row[c] for c in _KEY)}: horizon, storage mode and "
                f"terminal rule {stored} are not those of the manifest's scenarios.plans "
                f"{(d.horizon, d.storage_mode, d.terminal_rule)}"
            )
        return {
            "buy_eur_per_mwh": d.buy.copy(), "sell_eur_per_mwh": d.sell.copy(),
            "use_eur_per_mwh": d.use.copy(), "eta_ch": np.full(b, d.eta_ch),
            "eta_dis": np.full(b, d.eta_dis), "terminal_value_eur_per_mwh": d.terminal_value,
        }  # fmt: skip

    def __iter__(self) -> Iterator[PlannedWindowGraph]:
        for i in range(len(self)):
            yield self[i]


def _ints(table: pa.Table, col: str) -> IntArray:
    return np.asarray(table[col].to_numpy(), dtype=np.int64)


def _charging(
    acts: pa.Table, h: int, units: IntArray, bess: IntArray, what: str
) -> NDArray[np.bool_]:
    """``(H, B)``: the prescribed direction of the storage units ``bess`` from the ``mode`` of
    their actions (``acts``: a window's rows by ``k`` then unit, the ``units``)."""
    modes = np.array(acts["mode"].fill_null(pa.scalar("", pa.string())).to_pylist(), dtype=np.str_)
    modes = modes.reshape(h, units.size)[:, np.searchsorted(units, bess)]
    if not np.isin(modes, ["charge", "discharge"]).all():
        raise ValueError(f"{what}: prescribed storage with modes {sorted(set(modes.ravel()))}")
    return np.asarray(modes == "charge", dtype=np.bool_)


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
