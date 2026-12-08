"""Tables of a variant and of a chunk of its scenarios (outputs.md §4-§6).

``variants_table``: the accepted variants' rows. ``variant_tables``: the variant's row and its model
(nodes, elements, terminals, tap-independent Yprims). ``variant_ybus_table``: the variant's network
admittance as compiled. ``state_tables``: the states a chunk met (row, tap-dependent Yprims, the
entries of their network admittance that differ from the variant's). ``kron_ybus_table``: the
network admittances of the Kron view's states. ``chunk_tables``: ``scenario_meta`` for every
scenario; ``loads`` and ``der`` (setpoints) for every scenario with draws; ``node_results`` for
converged scenarios only.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import pyarrow as pa
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.io import model_parquet, schema
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner, der_setpoints
from gridfm_datakit_distr.variants.generate import VariantResult


def variants_table(results: list[VariantResult]) -> pa.Table:
    """``variants/variants`` rows of the accepted variants (outputs.md §4)."""
    rows = [r.record() for r in results if r.status == "ok"]
    return pa.Table.from_pylist(rows, schema=schema.VARIANTS)


def variant_tables(
    result: VariantResult, backbone_owner: Mapping[str, str] | None = None
) -> dict[str, pa.Table]:
    """``variants/variants`` and the variant's model tables; ``backbone_owner``: the backbone bus
    of each bus (``variants/nodes.backbone_bus``)."""
    if result.model is None:
        raise ValueError(f"{result.variant_id} failed: no tables")
    tables = {"variants/variants": variants_table([result])}
    # tap-dependent Yprims: per state
    tables.update(model_parquet.variant_level_tables(result.model, backbone_owner))
    return tables


def _ybus_table(
    ident: str, rows: NDArray[Any], cols: NDArray[Any], values: NDArray[Any], table: pa.Schema
) -> pa.Table:
    """Rows ``(ident, row, col, g, b)`` of admittance entries; the id's column is ``table``'s
    first (``variant_id`` or ``state_id``)."""
    return pa.table(
        {
            table.names[0]: [ident] * values.size,
            "row": rows.astype(np.int32),
            "col": cols.astype(np.int32),
            "g": values.real,
            "b": values.imag,
        },
        schema=table,
    )


def variant_ybus_table(variant_id: str, y: sp.csr_matrix) -> pa.Table:
    """``variants/ybus``: the non-zero entries of ``y``, the variant's network admittance."""
    coo = y.tocoo()
    return _ybus_table(variant_id, coo.row, coo.col, coo.data, schema.VARIANT_YBUS)


def kron_ybus_table(states: Mapping[str, ElectricalModel]) -> pa.Table | None:
    """``views/kron/ybus``: the non-zero entries of the states' network admittances (None
    without a state)."""
    parts = []
    for sid, model in states.items():
        y = model.ybus().tocoo()
        parts.append(_ybus_table(sid, y.row, y.col, y.data, schema.YBUS_STATE))
    return pa.concat_tables(parts) if parts else None


def ybus_changes(
    y: sp.csr_matrix, base: sp.csr_matrix
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rows, cols, values)`` of the entries of ``y`` that differ from ``base`` (an absent
    entry is zero, so a vanished one comes back as a zero), in row-major order."""
    changed = cast(sp.csr_matrix, y != base).tocoo()  # elementwise: a boolean sparse matrix
    order = np.lexsort((changed.col, changed.row))
    rows, cols = changed.row[order], changed.col[order]
    if not rows.size:  # scipy returns a sparse matrix for an empty selection
        return rows, cols, np.zeros(0, dtype=np.complex128)
    return rows, cols, np.asarray(y[rows, cols], dtype=np.complex128).ravel()


def state_tables(
    states: dict[str, tuple[NetworkState, ElectricalModel]], base: sp.csr_matrix
) -> dict[str, pa.Table]:
    """Rows of the states met by a chunk; ``base``: the
    variant's network admittance (:func:`variant_ybus_table`)."""
    if not states:
        return {}
    rows, yprims, ybus = [], [], []
    for sid, (state, model) in states.items():
        rows.append(
            {
                "state_id": sid,
                "variant_id": state.variant_id,
                "taps": state.taps_json(),
                "capacitor_states": state.capacitors_json(),
            }
        )
        yprim = model_parquet.state_table(model, sid)
        if yprim is not None:
            yprims.append(yprim)
        ybus.append(_ybus_table(sid, *ybus_changes(model.ybus(), base), schema.YBUS_STATE))
    out = {
        "states/states": pa.Table.from_pylist(rows, schema=schema.STATES),
        "states/ybus": pa.concat_tables(ybus),
    }
    if yprims:
        out["states/yprim_state"] = pa.concat_tables(yprims)
    return out


def chunk_tables(
    runner: VariantRunner,
    outcomes: Sequence[ScenarioOutcome],
    *,
    config_hash: str,
    versions: dict[str, str],
) -> dict[str, pa.Table]:
    """The scenario-level tables of a chunk."""
    layout = runner.layout
    load_idx, der_idx = layout.load_idx, layout.der_idx
    engines = json.dumps({k: v for k, v in versions.items() if k != "generator"}, sort_keys=True)
    meta = [
        {
            "scenario_id": o.scenario_id,
            "network_id": o.network_id,
            "variant_id": o.variant_id,
            "state_id": o.state_id,
            "origin": o.origin,
            "seed": o.seed,
            "profile_time_s": o.profile_time_s,
            "pv_time_utc_s": o.pv_time_utc_s,
            "profile_source": o.profile_source,
            "der_penetration": o.der_penetration,
            "source_v_pu": o.source_v_pu if o.load_p_w.size else None,
            "source_u2": o.source_u2 if o.load_p_w.size else None,
            "source_u2_angle_rad": o.source_u2_angle_rad if o.load_p_w.size else None,
            "pf_status": o.pf_status,
            "pf_message": o.message,
            "n_off_setpoint": o.n_off_setpoint,
            "n_pv_tripped": None if o.pv_tripped is None else int(o.pv_tripped.sum()),
            "pf_iterations": o.pf_iterations,
            "residual_rel": o.residual_rel,
            "t_solve_s": o.t_solve_s,
            "t_extract_s": o.t_extract_s,
            "generator_version": versions["generator"],
            "schema_version": schema.SCHEMA_VERSION,
            "engine_versions": engines,
            "config_hash": config_hash,
        }
        for o in outcomes
    ]
    tables = {"scenarios/scenario_meta": pa.Table.from_pylist(meta, schema=schema.SCENARIO_META)}

    # one table per output, of the scenarios' arrays concatenated: a table per scenario cost a
    # quarter of the scenario's power flow on CSIRO n21_f3
    drawn = [o for o in outcomes if o.load_p_w.size]
    tables["scenarios/loads"] = pa.table(
        {
            "scenario_id": np.repeat(_ids(o.scenario_id for o in drawn), load_idx.size),
            "element_idx": np.tile(load_idx, len(drawn)),
            "p_w": _cat([o.load_p_w for o in drawn]),
            "q_var": _cat([o.load_q_var for o in drawn]),
        }
    ).cast(schema.LOADS)
    der: list[tuple[int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = []
    tripped: list[bool | None] = []
    for o in drawn:
        p, q = der_setpoints(o.pv_p_w, o.pv_q_var, o.bess_p_w, o.dg_p_w)
        if p is None or q is None:
            continue
        # storage: its p; DG: its available capacity
        p_avail = [a for a in (o.pv_p_avail_w, o.bess_p_w, o.dg_p_avail_w) if a is not None]
        der.append((o.scenario_id, p, q, np.concatenate(p_avail)))
        flags: list[bool | None] = [None] * der_idx.size  # null: storage, DG, no der.pv.trip
        if o.pv_tripped is not None:  # per PV unit, the first DER generators
            assert o.pv_tripped.size == layout.n_pv
            flags[: layout.n_pv] = o.pv_tripped.tolist()
        tripped += flags
    tables["scenarios/der"] = pa.table(
        {
            "scenario_id": np.repeat(_ids(d[0] for d in der), der_idx.size),
            "element_idx": np.tile(der_idx, len(der)),
            "der_type": pa.array(list(layout.der_type) * len(der), pa.string()),
            "p_w": _cat([d[1] for d in der]),
            "q_var": _cat([d[2] for d in der]),
            "p_avail_w": _cat([d[3] for d in der]),
            "s_rated_va": np.tile(layout.rated, len(der)),
            "tripped": pa.array(tripped, pa.bool_()),
        }
    ).cast(schema.DER)
    sids, voltages = [], []
    for o in outcomes:
        if o.pf_status == "converged":
            assert o.v is not None
            sids.append(o.scenario_id)
            voltages.append(o.v)
    n_nodes = len(runner.model.nodes)
    v = _cat(voltages)
    tables["scenarios/node_results"] = pa.table(
        {
            "scenario_id": np.repeat(_ids(sids), n_nodes),
            "node_idx": np.tile(np.arange(n_nodes, dtype=np.int32), len(sids)),
            "v_re": v.real,
            "v_im": v.imag,
        }
    ).cast(schema.NODE_RESULTS)
    return tables


def _ids(sids: Iterable[int]) -> NDArray[np.int64]:
    return np.fromiter(sids, dtype=np.int64)


def _cat(parts: list[NDArray[Any]]) -> NDArray[Any]:
    return np.concatenate(parts) if parts else np.zeros(0)
