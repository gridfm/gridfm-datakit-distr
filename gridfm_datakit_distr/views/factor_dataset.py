"""The dataset of the factor-graph view: :class:`FactorGraphDataset`, which reads the
scenarios of a split as :class:`~gridfm_datakit_distr.views.factor_schema.FactorGraph` on the
indexed :class:`~gridfm_datakit_distr.io.reader.DatasetReader` — one read of each table's parts
per batch — and keeps the arrays of each ``(variant_id, state_id)``, which the scenarios
sharing it share. The static per-unit arrays themselves are built by
:mod:`gridfm_datakit_distr.views.factor_physics`. Engine-free, like
:mod:`gridfm_datakit_distr.io.reader` itself.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import resolve_v_nev_max_v
from gridfm_datakit_distr.io.model_parquet import NODES
from gridfm_datakit_distr.io.opf_status import is_opf_label
from gridfm_datakit_distr.io.parquet_utils import GroupedRows
from gridfm_datakit_distr.io.reader import (
    NODE_COLUMNS,
    VARIANTS,
    DatasetReader,
    ScenarioData,
    voltage_block,
)
from gridfm_datakit_distr.io.splits import PF_LABEL_STATUS, SPLITS, select_scenarios
from gridfm_datakit_distr.model.cache import BoundedCache
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.ids import split_variant_id
from gridfm_datakit_distr.model.pairs import voltage_bound_pairs
from gridfm_datakit_distr.model.source import scenario_e
from gridfm_datakit_distr.opf.support import (
    ObjectiveSettings,
    ideal_grounds,
    tiebreak,
    vpn_bounds,
)
from gridfm_datakit_distr.views.factor_physics import (
    _conductors,
    _devices,
    _pairs,
    _pd_elements,
    _VariantArrays,
    placed_units,
    y_state_pu,
)
from gridfm_datakit_distr.views.factor_schema import (
    DEFAULT_CACHE_SIZE,
    DEVICE_KINDS,
    META_COLUMNS,
    OPF_KINDS,
    TEMPORAL_META_COLUMNS,
    ComplexArray,
    Conductors,
    Devices,
    FactorGraph,
    FactorGraphStatic,
    FloatArray,
    IntArray,
    OPFTargets,
    Task,
)
from gridfm_datakit_distr.views.stored import PosSeqSettings


class FactorGraphDataset:
    """The scenarios of a dataset as :class:`FactorGraph`, those with a label of ``task``
    (``pf``: a converged power flow; ``opf``: a verified OPF label,
    :func:`~gridfm_datakit_distr.io.opf_status.is_opf_label`, with the PF label too where there is
    one: a class-C scenario has none, :attr:`FactorGraph.v_pf_pu` None, and its graph is at the
    state of its OPF, :attr:`OPFTargets.state_id`).

    Selection: ``scenario_ids`` (``ValueError`` with ``split`` or ``splits``); else the rows of
    ``splits`` (a :data:`~gridfm_datakit_distr.io.splits.SPLIT_SCHEMA` table or the path of
    one, :func:`~gridfm_datakit_distr.io.splits.write_splits`), those of ``split`` if given; else,
    with ``split`` alone, that split of ``make_splits(root, task=task)`` (``in_distribution``);
    else every labelled scenario. ``ValueError`` if a selected scenario has no label of ``task``,
    or ``splits`` has a row that names no scenario of the dataset or a scenario in two splits
    (:func:`~gridfm_datakit_distr.io.splits.select_scenarios`). With
    ``require_controls_hold`` (``opf`` only), the selected scenarios whose
    ``opf_meta.controls_hold`` is False are left out: those without controls (None) and those
    whose controls hold stay. Scenarios are held in ``scenario_id`` order, which groups them by
    network, variant and chunk.

    ``s_base_va`` overrides the power base of every network. The arrays of the
    ``cache_size`` most recent ``(variant_id, state_id)`` are kept."""

    def __init__(
        self,
        root: Path,
        *,
        task: Task = "pf",
        split: str | None = None,
        splits: pa.Table | Path | None = None,
        scenario_ids: Sequence[int] | None = None,
        s_base_va: float | None = None,
        cache_size: int = DEFAULT_CACHE_SIZE,
        require_controls_hold: bool = False,
    ) -> None:
        if task not in ("pf", "opf"):
            raise ValueError(f"task must be 'pf' or 'opf', not {task!r}")
        if require_controls_hold and task != "opf":
            raise ValueError("require_controls_hold applies to task 'opf' alone")
        if s_base_va is not None and not s_base_va > 0:
            raise ValueError(f"s_base_va must be positive, got {s_base_va}")
        self.root, self.task = root, task
        self.reader = reader = DatasetReader(root)
        settings = PosSeqSettings.from_manifest(reader.manifest.config)
        self.vmin_pu, self.vmax_pu = settings.vmin_pu, settings.vmax_pu
        """``networks.voltage_limits``, per unit of each bus's nominal voltage."""
        limits = reader.manifest.config.get("networks", {}).get("voltage_limits", {})
        self.v_nev_max_v = resolve_v_nev_max_v(limits.get("v_nev_max_v"))
        """``networks.voltage_limits.v_nev_max_v`` (V), None without a cap."""
        self.objective_settings = ObjectiveSettings.from_config(reader.manifest.config)
        """The terms of the OPF's objective beyond the stored costs."""
        self._s_base = s_base_va if s_base_va is not None else settings.s_base_va
        catalog = pq.read_table(root / "catalog" / "networks.parquet",
                                columns=["network_id", "s_base_va"]).to_pydict()  # fmt: skip
        self._catalog_s_base = dict(zip(catalog["network_id"], catalog["s_base_va"], strict=True))
        self.scenario_ids: IntArray = self._select(split, splits, scenario_ids)
        if require_controls_hold:  # after the label check: a left-out scenario is labelled
            # through the reader: a dataset before schema 2.3.0 has no controls_hold column
            # (no controls, nothing to hold: none is left out)
            held = reader.labelled_ids("opf", require_controls_hold=True)
            self.scenario_ids = np.intersect1d(self.scenario_ids, held)
        self._variants: BoundedCache[str, _VariantArrays] = BoundedCache(cache_size)
        self._states: BoundedCache[tuple[str, str], FactorGraphStatic] = BoundedCache(cache_size)

    def _select(
        self, split: str | None, splits: pa.Table | Path | None, ids: Sequence[int] | None
    ) -> IntArray:
        if ids is not None and (split is not None or splits is not None):
            raise ValueError("give scenario_ids, or split and/or splits, not both")
        labelled = self.reader.labelled_ids(self.task)
        if split is not None and split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
        if ids is not None:
            chosen = np.asarray(list(ids), dtype=np.int64)
        elif splits is None and split is None:
            chosen = labelled
        else:
            chosen = select_scenarios(self.reader, self.task, splits, split)
        missing = np.setdiff1d(chosen, labelled)
        if missing.size:
            raise ValueError(f"{self.root}: scenarios without a {self.task} label: "
                             f"{missing[:5].tolist()} (make_splits(..., task={self.task!r}) "
                             "selects the labelled ones)")  # fmt: skip
        return np.unique(chosen)

    def __len__(self) -> int:
        return int(self.scenario_ids.size)

    def __getitem__(self, i: int) -> FactorGraph:
        """The ``i``-th scenario (one read of its parts; :meth:`batches` reads many at once)."""
        return self.load([int(self.scenario_ids[i])])[0]

    def __iter__(self) -> Iterator[FactorGraph]:
        for batch in self.batches():
            yield from batch

    def batches(self, batch_size: int = 64) -> Iterator[list[FactorGraph]]:
        """The scenarios, ``batch_size`` at a time, in order (:meth:`load`)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        for a in range(0, len(self), batch_size):
            yield self.load(self.scenario_ids[a : a + batch_size].tolist())

    # ------------------------------------------------------------------ static arrays

    def s_base_va(self, network_id: str) -> float:
        """The power base of a network (VA): the override, else the configured, else the
        catalog's."""
        return float(self._s_base if self._s_base is not None else self._catalog_s_base[network_id])

    def static(self, variant_id: str, state_id: str) -> FactorGraphStatic:
        """The arrays of a ``(variant_id, state_id)``, built once while cached; the conductors and
        devices are the variant's, shared by its states."""
        return self._states.get_or_set(
            (variant_id, state_id), lambda: self._build(variant_id, state_id)
        )

    def _variant_arrays(self, variant_id: str) -> _VariantArrays:
        """The variant's conductors and devices (state-independent parts). The conductors'
        ``v_limit_mask``, ``vmin_pu`` and ``vmax_pu`` are state-dependent (a switched grounded
        capacitor can toggle a zone's ground reference across states) and are computed per
        state in :meth:`_build`."""
        variant = self.reader.variant(variant_id)
        convention = pq.read_table(
            self.root / NODES / f"part-{variant.part_key}.parquet",
            columns=["node_idx", "ground_by_convention"],
        ).sort_by("node_idx")
        if convention.num_rows != variant.model.n_nodes:
            raise ValueError(f"{variant_id}: {convention.num_rows} rows in {NODES}, "
                             f"{variant.model.n_nodes} nodes")  # fmt: skip
        gbc = np.asarray(convention.column("ground_by_convention").to_numpy(), dtype=bool)
        row = pq.read_table(self.root / VARIANTS / f"part-{variant.part_key}.parquet",
                            columns=["variant_id", "perturbation"]).to_pydict()  # fmt: skip
        perturbation = dict(zip(row["variant_id"], row["perturbation"], strict=True))[variant_id]
        n_nodes = variant.model.n_nodes
        return _VariantArrays(
            variant=variant,
            conductors=_conductors(
                variant.model, gbc, np.zeros(n_nodes, dtype=bool), self.vmin_pu, self.vmax_pu
            ),
            devices=_devices(variant, placed_units(perturbation)),
        )

    def _state_conductors(self, arrays: _VariantArrays, model: ElectricalModel) -> Conductors:
        """The conductors of ``arrays`` with the voltage limits of ``model``'s state: the
        bounded pairs at this state's Yprims tell which nodes are bounded to their neutral or
        to ground (:attr:`Conductors.v_limit_mask`)."""
        base = arrays.conductors
        pairs = voltage_bound_pairs(model)
        conductor = np.array([n.conductor for n in model.nodes])
        q = pairs[:, 1]
        to_reference = pairs[(q == GROUND) | (conductor[np.maximum(q, 0)] == "n"), 0]
        bounded = np.zeros(model.n_nodes, dtype=bool)
        bounded[to_reference] = True
        ratio = base.nominal_ratio
        return replace(
            base,
            v_limit_mask=bounded,
            vmin_pu=np.where(bounded, self.vmin_pu * ratio, 0.0),
            vmax_pu=np.where(bounded, self.vmax_pu * ratio, 0.0),
        )

    def _build(self, variant_id: str, state_id: str) -> FactorGraphStatic:
        arrays = self._variants.get_or_set(variant_id, lambda: self._variant_arrays(variant_id))
        variant = arrays.variant
        network_id, _ = split_variant_id(variant_id)
        s_base = self.s_base_va(network_id)
        model = self.reader.model_at(variant_id, state_id)
        base = variant.base_v
        pd = _pd_elements(model, base, s_base)
        pairs, lo, hi = vpn_bounds(model, self.vmin_pu, self.vmax_pu, self.v_nev_max_v)
        conductors = self._state_conductors(arrays, model)
        # Strip the source nodes tied to ideal ground (:func:`live_source` in opf.support):
        # the OPF and the evaluation see the source without them.
        grounds = ideal_grounds(model)
        live = ~np.isin(variant.source_nodes, grounds)
        src_nodes = np.asarray(variant.source_nodes[live], dtype=np.int64)
        b_s = base[src_nodes]
        y_s = variant.y_s[np.ix_(live, live)]
        e_v = variant.e_v[live]
        return FactorGraphStatic(
            network_id=network_id,
            variant_id=variant_id,
            state_id=state_id,
            s_base_va=s_base,
            base_v=base,
            conductors=conductors,
            pd_elements=pd,
            devices=arrays.devices,
            source_nodes=src_nodes,
            y_s_pu=y_s * np.outer(b_s, b_s) / s_base,
            e_pu=e_v / b_s,
            y_state_pu=y_state_pu(pd, model.n_nodes),
            bounded_pairs=pairs,
            pair_vmin_pu=lo / base[pairs[:, 0]],
            pair_vmax_pu=hi / base[pairs[:, 0]],
        )

    # ------------------------------------------------------------------- scenarios

    def load(self, ids: Sequence[int]) -> list[FactorGraph]:
        """The scenarios ``ids``, in that order: each table read once for all of them
        (``DatasetReader.rows``), its rows grouped by scenario with NumPy."""
        ids = [int(i) for i in ids]
        if not ids:
            return []
        reader, opf = self.reader, self.task == "opf"
        try:
            at = reader.meta_rows(ids)  # the reader's index: a binary search, not a scan
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from None
        meta_cols = [
            *META_COLUMNS,
            *(c for c in TEMPORAL_META_COLUMNS if c in reader.meta.column_names),
        ]
        m = reader.meta.select(meta_cols).take(at).to_pydict()
        not_converged = [(sid, s) for sid, s in zip(ids, m["pf_status"], strict=True)
                         if s != PF_LABEL_STATUS]  # fmt: skip
        if not_converged and not opf:
            raise ValueError(f"{self.root}: scenarios without a power-flow label (scenario_id, "
                             f"pf_status): {not_converged[:5]}")  # fmt: skip
        unit = ["scenario_id", "element_idx", "p_w", "q_var"]
        loads = GroupedRows(reader.rows("scenarios/loads", ids, unit), "scenario_id")
        der = GroupedRows(
            reader.rows("scenarios/der", ids, [*unit, "p_avail_w", "s_rated_va"]), "scenario_id"
        )
        nodes = GroupedRows(reader.rows("scenarios/node_results", ids, NODE_COLUMNS), "scenario_id")
        if opf:
            columns = ["scenario_id", "opf_status", "verified", "controls_hold", "objective",
                       "source_p_w", "source_c1", "source_c2", "source_c1_export",
                       "source_c2_export", "opf_state_id"]  # fmt: skip
            opf_meta = reader.rows("opf/opf_meta", ids, columns).to_pydict()
            opf_row = {sid: n for n, sid in enumerate(opf_meta["scenario_id"])}
            opf_der = GroupedRows(reader.rows("opf/opf_der", ids), "scenario_id")
            opf_nodes = GroupedRows(
                reader.rows("opf/opf_node_results", ids, NODE_COLUMNS), "scenario_id"
            )
        out = []
        for n, sid in enumerate(ids):
            state = m["state_id"][n]
            if opf and sid in opf_row:  # the state of the OPF (a class-C scenario's apart)
                state = opf_meta["opf_state_id"][opf_row[sid]] or state
            if state is None or m["source_v_pu"][n] is None:
                raise ValueError(f"scenario {sid} has no network state or source voltage")
            st = self.static(m["variant_id"][n], state)
            dev, s_base = st.devices, st.s_base_va
            p0, q0 = np.zeros(dev.kind.size), np.zeros(dev.kind.size)
            for rows, sign in ((loads, 1.0), (der, -1.0)):
                at = _devices_of(dev, rows.of(sid, "element_idx"), sid)
                p0[at] = sign * rows.of(sid, "p_w").astype(np.float64) / s_base
                q0[at] = sign * rows.of(sid, "q_var").astype(np.float64) / s_base
            u2, angle = float(m["source_u2"][n] or 0.0), m["source_u2_angle_rad"][n]
            v_pu = float(m["source_v_pu"][n])
            targets, v_pf = None, None
            if m["pf_status"][n] == PF_LABEL_STATUS:
                v_pf = _pairs(_voltages(nodes, sid, st, "scenarios/node_results") / st.base_v)
            if opf:
                targets = self._opf_targets(sid, st, opf_meta, opf_row, opf_der, der, opf_nodes)
            out.append(
                FactorGraph(
                    scenario_id=sid,
                    static=st,
                    source_v_pu=v_pu,
                    source_u2=u2,
                    source_u2_angle_rad=angle,
                    e_s_pu=scenario_e(st.e_pu, v_pu, u2, angle),  # linear: e_pu = e_v / V_b
                    p0_pu=p0,
                    q0_pu=q0,
                    v_pf_pu=v_pf,
                    opf=targets,
                    trajectory_id=_opt_int(m, "trajectory_id", n),
                    step_idx=_opt_int(m, "step_idx", n),
                    elapsed_s=_opt_int(m, "elapsed_s", n),
                    duration_s=_opt_int(m, "duration_s", n),
                )
            )
        return out

    def _opf_targets(
        self,
        sid: int,
        st: FactorGraphStatic,
        meta: dict[str, list[Any]],
        row: dict[int, int],
        opf_der: GroupedRows,
        der: GroupedRows,
        nodes: GroupedRows,
    ) -> OPFTargets:
        n = row.get(sid)
        status = None if n is None else meta["opf_status"][n]
        if n is None or not is_opf_label(str(status), meta["verified"][n]):
            verified = None if n is None else meta["verified"][n]
            raise ValueError(f"scenario {sid} has no OPF label ({status}, verified {verified})")
        s_base, dev = st.s_base_va, st.devices
        unit = _devices_of(dev, opf_der.of(sid, "element_idx"), sid)
        bad = [dev.names[d] for d in unit if DEVICE_KINDS[dev.kind[d]] not in OPF_KINDS]
        if bad:
            raise ValueError(f"scenario {sid}: OPF controls that are not PV, wind, storage or "
                             f"DG: {bad}")  # fmt: skip
        p_avail, s_rated = np.zeros(dev.kind.size), np.zeros(dev.kind.size)
        at = _devices_of(dev, der.of(sid, "element_idx"), sid)
        p_avail[at] = der.of(sid, "p_avail_w").astype(np.float64)
        s_rated[at] = der.of(sid, "s_rated_va").astype(np.float64)
        # A DG's capability circle at the scenario's availability (inverter_kva_per_kw times
        # its available capacity), not its rating at availability 1: the circle the OPF
        # bounded |p + jq| by, as OPFScenarioSpec.from_dataset computes it.
        dg_kind = DEVICE_KINDS.index("dg")
        dg_mask = dev.kind == dg_kind
        if dg_mask.any():
            kva_per_kw = (self.reader.manifest.config.get("dg") or {}).get("inverter_kva_per_kw")
            if kva_per_kw is not None:
                s_rated[dg_mask] = float(kva_per_kw) * p_avail[dg_mask]

        def column(name: str) -> FloatArray:
            return np.asarray(opf_der.of(sid, name), dtype=np.float64)

        objective, p_source = meta["objective"][n], meta["source_p_w"][n]
        if objective is None or p_source is None:
            raise ValueError(f"scenario {sid}: an OPF label without objective or source power")
        settings = self.objective_settings
        c1, c2 = float(meta["source_c1"][n]), float(meta["source_c2"][n])
        c1e, c2e = meta["source_c1_export"][n], meta["source_c2_export"][n]
        return OPFTargets(
            status=str(status),
            objective=float(objective),
            source_p_pu=float(p_source) / s_base,
            source_c1_pu=c1 * s_base,
            source_c2_pu=c2 * s_base**2,
            unit_device=unit,
            p_avail_pu=p_avail[unit] / s_base,
            s_rated_pu=s_rated[unit] / s_base,
            q_max_pu=column("q_max_var") / s_base,
            c1_pu=column("c1") * s_base,
            c2_pu=column("c2") * s_base**2,
            p_pu=column("p_w") / s_base,
            q_pu=column("q_var") / s_base,
            v_pu=_pairs(_voltages(nodes, sid, st, "opf/opf_node_results") / st.base_v),
            controls_hold=meta["controls_hold"][n],
            cq_pu=tiebreak(settings.q_tiebreak_pu, s_rated[unit]) * s_base**2,
            zip_objective=settings.zip_objective,
            source_power_at=settings.source_power_at,
            # null before schema 2.3.0: one quadratic for import and export
            source_c1_export_pu=(c1 if c1e is None else float(c1e)) * s_base,
            source_c2_export_pu=(c2 if c2e is None else float(c2e)) * s_base**2,
            state_id=st.state_id,
        )

    # ------------------------------------------------------------ scenario data

    def scenario(self, graph: FactorGraph) -> ScenarioData:
        """The reader's :class:`~gridfm_datakit_distr.io.reader.ScenarioData` of ``graph``, at
        the network state of its OPF with task ``opf``."""
        opf_state = self.task == "opf"
        return next(iter(self.reader.scenarios([graph.scenario_id], opf_state=opf_state)))


def _opt_int(meta: dict[str, list[Any]], col: str, row: int) -> int | None:
    vals = meta.get(col)
    if vals is None or vals[row] is None:
        return None
    return int(vals[row])


def _devices_of(dev: Devices, element_idx: NDArray[np.generic], sid: int) -> IntArray:
    """The devices of stored ``element_idx`` (``ValueError`` for an element that is none)."""
    idx = np.asarray(element_idx, dtype=np.int64)
    inside = (idx >= 0) & (idx < dev.device_of_element.size)
    at = np.where(inside, dev.device_of_element[np.where(inside, idx, 0)], -1)
    if (at < 0).any():
        raise ValueError(f"scenario {sid}: elements {idx[at < 0][:5].tolist()} are no device")
    return np.asarray(at, dtype=np.int64)


def _voltages(nodes: GroupedRows, sid: int, st: FactorGraphStatic, table: str) -> ComplexArray:
    """A scenario's stored node voltages (V) in node order, from its rows of ``table`` grouped by
    scenario: one row per node (:func:`~gridfm_datakit_distr.io.reader.voltage_block`, which
    names ``table`` and the scenario on a missing, extra, duplicate, null, negative or
    out-of-range row)."""
    return voltage_block(nodes.table_of(sid), st.n_nodes, f"{table}: scenario {sid}")
