"""PyArrow schemas of the optional planned-window tables (docs/manual/outputs.md §6.2).

Registered in :mod:`~gridfm_datakit_distr.io.schema` (:data:`WINDOW_TABLES`), the single source
of truth of the dataset's schemas; kept apart so that module stays cohesive. The tables are
outside every other table list: a dataset without plans reads and merges unchanged.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa


def _required(name: str, type_: pa.DataType) -> pa.Field[Any]:
    return pa.field(name, type_, nullable=False)


def _nullable(name: str, type_: pa.DataType) -> pa.Field[Any]:
    return pa.field(name, type_, nullable=True)


_WINDOW_KEY = [
    _required("run_id", pa.string()),
    _required("network_id", pa.string()),
    _required("variant_id", pa.string()),
    _required("trajectory_id", pa.int32()),
]
_F64, _I32, _STR = pa.float64(), pa.int32(), pa.string()
PLAN_WINDOWS = pa.schema(
    [
        *_WINDOW_KEY,
        _required("window_id", _I32),
        _required("issue_time_s", pa.int64()),
        _required("start_s", pa.int64()),
        _required("start_step", _I32),
        _required("horizon", _I32),
        _required("information", _STR),
        _required("model_digest", _STR),
        _required("initial_digest", _STR),
        _required("storage_mode", _STR),
        _required("terminal_rule", _STR),
        _required("complete", pa.bool_()),
        _nullable("solver_status", _STR),
        _nullable("iterations", _I32),
        _nullable("objective_eur", _F64),
        _nullable("cost_eur", _F64),
        _required("stage_verified", pa.bool_()),
        _required("joint_verified", pa.bool_()),
        _required("plan_verified", pa.bool_()),
        _nullable("failure_reason", _STR),
        _nullable("replay_status", _STR),
        _nullable("replay_reason", _STR),
        *(_nullable(n, _I32) for n in ("n_changed_states", "n_overridden", "n_violations")),
        *(
            _nullable(n, _F64)
            for n in (
                "max_dispatch_gap_va",
                "unserved_j",
                "max_energy_gap_j",
                "max_v_excess_pu",
                "max_loading",
                "t_build_s",
                "t_solve_s",
                "t_verify_s",
                "t_replay_s",
            )
        ),
    ]
)
"""``plans/windows``: one row per planned window (added in 2.5.0; optional)."""

PLAN_WINDOW_STEPS = pa.schema(
    [
        *_WINDOW_KEY,
        _required("window_id", _I32),
        _required("k", _I32),
        _required("target_time_s", pa.int64()),
        _required("step_idx", _I32),
        _required("dt_s", _F64),
        _required("state_id", _STR),
        _required("source_p_w", _F64),
        _nullable("cost_eur", _F64),
        _required("stage_verified", pa.bool_()),
        _nullable("stage_reason", _STR),
        _nullable("max_dv_pu", _F64),
        _nullable("max_bound_excess_pu", _F64),
        _nullable("controls_hold", pa.bool_()),
    ]
)
"""``plans/window_steps``: one row per period of a planned window (added in 2.5.0; optional)."""

PLAN_WINDOW_ACTIONS = pa.schema(
    [
        *_WINDOW_KEY,
        _required("window_id", _I32),
        _required("k", _I32),
        _required("element_idx", _I32),
        _required("der_type", _STR),
        _required("owner", _STR),
        _nullable("mode", _STR),
        _required("p_w", _F64),
        _required("q_var", _F64),
        _nullable("p_charge_w", _F64),
        _nullable("p_discharge_w", _F64),
        _nullable("p_avail_w", _F64),
        _required("p_min_w", _F64),
        _required("p_max_w", _F64),
        _required("q_max_var", _F64),
        _required("s_rated_va", _F64),
    ]
)
"""``plans/window_actions``: one row per period and controllable unit of a planned window
(added in 2.5.0; optional)."""

PLAN_WINDOW_ENERGY = pa.schema(
    [
        *_WINDOW_KEY,
        _required("window_id", _I32),
        _required("boundary", _I32),
        _required("element_idx", _I32),
        _required("time_s", pa.int64()),
        _required("e_planned_j", _F64),
        _required("e_rebuilt_j", _F64),
        _required("error_j", _F64),
        _required("e_lo_j", _F64),
        _required("e_hi_j", _F64),
    ]
)
"""``plans/window_energy``: one row per energy boundary and storage unit of a planned window
(added in 2.5.0; optional)."""

PLAN_EXECUTIONS = pa.schema(
    [
        *_WINDOW_KEY,
        _required("decision_id", _I32),
        _required("segment", _I32),
        _required("element_idx", _I32),
        _required("window_id", _I32),
        _required("k", _I32),
        _required("start_s", pa.int64()),
        _required("end_s", pa.int64()),
        *(
            _required(n, _F64)
            for n in (
                "p_cmd_w",
                "q_cmd_var",
                "p_applied_w",
                "q_applied_var",
                "p_delivered_w",
                "q_delivered_var",
                "e_before_j",
                "e_after_j",
            )
        ),
        _required("outcome", _STR),
        _nullable("override", _STR),
        _nullable("fallback_reason", _STR),
    ]
)
"""``plans/executions``: one row per storage unit and accepted live tick of a replayed window
(added in 2.5.0; optional)."""

WINDOW_TABLES = {
    "plans/windows": PLAN_WINDOWS,
    "plans/window_steps": PLAN_WINDOW_STEPS,
    "plans/window_actions": PLAN_WINDOW_ACTIONS,
    "plans/window_energy": PLAN_WINDOW_ENERGY,
    "plans/executions": PLAN_EXECUTIONS,
}
"""Optional tables of planned windows and their live executions (one part per trajectory and
run), outside every other table list so that a dataset without plans reads and merges
unchanged."""
WINDOW_KEYS = {
    "plans/windows": ("run_id", "variant_id", "trajectory_id", "window_id"),
    "plans/window_steps": ("run_id", "variant_id", "trajectory_id", "window_id", "k"),
    "plans/window_actions": (
        "run_id",
        "variant_id",
        "trajectory_id",
        "window_id",
        "k",
        "element_idx",
    ),
    "plans/window_energy": (
        "run_id",
        "variant_id",
        "trajectory_id",
        "window_id",
        "boundary",
        "element_idx",
    ),
    "plans/executions": (
        "run_id",
        "variant_id",
        "trajectory_id",
        "window_id",
        "decision_id",
        "segment",
        "element_idx",
    ),
}
"""The key of each table of :data:`WINDOW_TABLES`: unique within a dataset."""
