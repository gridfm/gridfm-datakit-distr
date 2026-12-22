"""Tables of a variant and of a chunk of its scenarios (outputs.md §4-§6).

``variant_tables``: the variant's row (with its voltage source) and its model (nodes, elements,
terminals, tap-independent Yprims). ``state_tables``: the states a chunk met
(row, tap-dependent Yprims; a state's network admittance is assembled from its Yprims by the
reader). ``chunk_tables``:
``scenario_meta`` for every scenario; ``loads`` and ``der`` (setpoints) for every scenario with
draws; ``node_results`` for converged scenarios only. A QSTS part adds the temporal columns of
each output (:data:`~gridfm_datakit_distr.io.schema.TEMPORAL_COLUMNS`); a snapshot leaves them null.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.io import model_parquet, schema
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.source import Source
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.solve.pf_batch import ChunkLayout, ScenarioOutcome, der_setpoints
from gridfm_datakit_distr.variants.generate import VariantResult


class ScenarioWriter(Protocol):
    """What a runner gives the scenario tables: its rows' layout and its model's nodes."""

    @property
    def layout(self) -> ChunkLayout: ...

    @property
    def model(self) -> ElectricalModel: ...


def variant_tables(result: VariantResult, source: Source) -> dict[str, pa.Table]:
    """``variants/variants`` (the variant's row with its voltage ``source``) and the variant's
    model tables."""
    if result.model is None:
        raise ValueError(f"{result.variant_id} failed: no tables")
    row = {**result.record(), **model_parquet.source_columns(result.model, source)}
    tables = {"variants/variants": pa.Table.from_pylist([row], schema=schema.VARIANTS)}
    # tap-dependent Yprims: per state
    tables.update(model_parquet.variant_level_tables(result.model))
    return tables


def state_tables(states: dict[str, tuple[NetworkState, ElectricalModel]]) -> dict[str, pa.Table]:
    """Rows of the states met by a chunk: ``states/states`` and, with tap-dependent elements,
    ``states/yprim_state``."""
    if not states:
        return {}
    rows, yprims = [], []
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
    out = {"states/states": pa.Table.from_pylist(rows, schema=schema.STATES)}
    if yprims:
        out["states/yprim_state"] = pa.concat_tables(yprims)
    return out


def chunk_tables(
    runner: ScenarioWriter,
    outcomes: Sequence[ScenarioOutcome],
    temporal: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, pa.Table]:
    """The scenario-level tables of a chunk; ``temporal``: the temporal columns of each outcome
    (a QSTS part), else null."""
    layout = runner.layout
    times = temporal if temporal is not None else [{}] * len(outcomes)
    if len(times) != len(outcomes):
        raise ValueError(f"{len(times)} temporal rows for {len(outcomes)} scenarios")
    load_idx, der_idx = layout.load_idx, layout.der_idx
    meta = [
        {
            "scenario_id": o.scenario_id,
            "network_id": o.network_id,
            "variant_id": o.variant_id,
            "state_id": o.state_id,
            "origin": o.origin,
            "seed": o.seed,
            "profile_time_s": o.profile_time_s,
            "profile_source": o.profile_source,
            "der_penetration": o.der_penetration,
            "source_v_pu": o.source_v_pu if o.inputs_drawn else None,
            "source_u2": o.source_u2 if o.inputs_drawn else None,
            "source_u2_angle_rad": o.source_u2_angle_rad if o.inputs_drawn else None,
            "pf_status": o.pf_status,
            "pf_message": o.message,
            "n_off_setpoint": o.n_off_setpoint,
            "n_pv_tripped": None if o.pv_tripped is None else int(o.pv_tripped.sum()),
            "pf_iterations": o.pf_iterations,
            "residual_rel": o.residual_rel,
            "t_solve_s": o.t_solve_s,
            "t_extract_s": o.t_extract_s,
            **dict.fromkeys(schema.TEMPORAL_COLUMNS),
            **time,
        }
        for o, time in zip(outcomes, times, strict=True)
    ]
    tables = {"scenarios/scenario_meta": pa.Table.from_pylist(meta, schema=schema.SCENARIO_META)}

    # one table per output, of the scenarios' arrays concatenated: a table per scenario cost a
    # quarter of the scenario's power flow on CSIRO n21_f3
    drawn = [o for o in outcomes if o.inputs_drawn]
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
        p, q = der_setpoints(o.pv_p_w, o.pv_q_var, o.bess_p_w, o.dg_p_w, o.wind_p_w, o.wind_q_var)
        if o.native_p_w is not None and o.native_q_var is not None:  # then the network's own
            p = o.native_p_w if p is None else np.r_[p, o.native_p_w]
            q = o.native_q_var if q is None else np.r_[q, o.native_q_var]
        if p is None or q is None:
            continue
        # storage: its p; DG: its available capacity; the network's own units: their p
        avail = (o.pv_p_avail_w, o.wind_p_avail_w, o.bess_p_w, o.dg_p_avail_w, o.native_p_w)
        p_avail = [a for a in avail if a is not None]
        der.append((o.scenario_id, p, q, np.concatenate(p_avail)))
        flags: list[bool | None] = [None] * der_idx.size  # null but PV units with pv.trip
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
