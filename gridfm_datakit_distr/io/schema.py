"""PyArrow schemas of the dataset tables, the single source of truth (see docs/manual/outputs.md).

Every table written by the package is checked against these schemas. A change to an existing
schema gets a new ``SCHEMA_VERSION`` and a migration note.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from gridfm_datakit_distr.io import datakit_columns as datakit
from gridfm_datakit_distr.io.window_schema import WINDOW_KEYS as WINDOW_KEYS
from gridfm_datakit_distr.io.window_schema import WINDOW_TABLES as WINDOW_TABLES

SCHEMA_VERSION = "2.5.0"


def _required(name: str, type_: pa.DataType) -> pa.Field[Any]:
    return pa.field(name, type_, nullable=False)


def _nullable(name: str, type_: pa.DataType) -> pa.Field[Any]:
    return pa.field(name, type_, nullable=True)


def _list(type_: pa.DataType, item: str = "item") -> pa.DataType:
    """A list of non-null ``type_`` values."""
    return pa.list_(pa.field(item, type_, nullable=False))


# ---------------------------------------------------------------- variant level (outputs.md §4)

NODES = pa.schema(
    [
        _required("variant_id", pa.string()),
        _required("node_idx", pa.int32()),
        _required("bus", pa.string()),
        _required("conductor", pa.string()),
        _required("opendss_node", pa.string()),
        _required("kv_base_ln", pa.float64()),
        _nullable("kv_nominal_ln", pa.float64()),
        _required("is_grounded", pa.bool_()),
        _nullable("r_ground_ohm", pa.float64()),
        _nullable("x_ground_ohm", pa.float64()),
        _required("is_source", pa.bool_()),
        _required("ground_by_convention", pa.bool_()),
    ]
)

ELEMENTS = pa.schema(
    [
        _required("variant_id", pa.string()),
        _required("element_idx", pa.int32()),
        _required("name", pa.string()),
        _required("element_class", pa.string()),
        _required("is_pd", pa.bool_()),
        _required("n_terminals", pa.int8()),
        _required("n_conductors", pa.int8()),
        _required("enabled", pa.bool_()),
        _required("is_tap_dependent", pa.bool_()),
        _nullable("rating_a", pa.float32()),
        _nullable("rating_va", pa.float32()),
        _nullable("load_v_rated_v", pa.float64()),
        _nullable("zip_zp", pa.float64()),
        _nullable("zip_ip", pa.float64()),
        _nullable("zip_pp", pa.float64()),
        _nullable("zip_zq", pa.float64()),
        _nullable("zip_iq", pa.float64()),
        _nullable("zip_pq", pa.float64()),
        _nullable("n_phases", pa.int8()),
        _nullable("is_delta", pa.bool_()),
        # "element": Parquet's name of a list's items, which a stored table reads back with
        _nullable("winding_rating_va", _list(pa.float32(), "element")),
        _nullable("winding_rating_a", _list(pa.float32(), "element")),
    ]
)
"""``variants/elements``: one row per element. ``load_v_rated_v`` and ``zip_*`` are a ZIP load's
rated branch voltage (V) and OpenDSS ``ZIPV`` weights (``z + i + p = 1`` for P and for Q), null
for every other element (constant power); added in 2.1.0. ``n_phases`` and ``is_delta`` are a
load's or generator's OpenDSS ``Phases`` and ``Conn``, added in 2.2.0, and from 2.4.0 a PV
system's or storage unit's too; null for every other element. ``winding_rating_va`` and
``winding_rating_a`` are a transformer's rating (VA) and rated coil current (A) per winding, in
terminal order, null for every other element; added in 2.3.0."""
ZIP_COLUMNS = ("load_v_rated_v", "zip_zp", "zip_ip", "zip_pp", "zip_zq", "zip_iq", "zip_pq")
"""The columns of ``variants/elements`` that schema 2.0.0 did not have (null when absent)."""
CONNECTION_COLUMNS = ("n_phases", "is_delta")
"""The columns of ``variants/elements`` that schemas before 2.2.0 did not have (null when
absent: the branches follow the nodes)."""
WINDING_COLUMNS = ("winding_rating_va", "winding_rating_a")
"""The columns of ``variants/elements`` that schemas before 2.3.0 did not have (null when
absent: every winding has ``rating_va``)."""

ELEMENT_TERMINALS = pa.schema(
    [
        _required("variant_id", pa.string()),
        _required("element_idx", pa.int32()),
        _required("terminal", pa.int8()),
        _required("position", pa.int8()),
        _required("node_idx", pa.int32()),
    ]
)

YPRIM = pa.schema(
    [
        _required("variant_id", pa.string()),
        _required("element_idx", pa.int32()),
        _required("row", pa.int16()),
        _required("col", pa.int16()),
        _required("g", pa.float64()),
        _required("b", pa.float64()),
    ]
)

VARIANTS = pa.schema(
    [
        _required("variant_id", pa.string()),
        _required("network_id", pa.string()),
        _required("variant_idx", pa.int32()),
        _required("seed", pa.uint64()),
        _required("perturbation", pa.string()),
        _required("perturbation_script_sha1", pa.string()),
        _required("n_nodes", pa.int32()),
        _required("n_elements", pa.int32()),
        _required("source_element_idx", pa.int32()),
        _required("source_positions", _list(pa.int8())),
        _required("source_node_idx", _list(pa.int32())),
        _required("source_e_re", _list(pa.float64())),
        _required("source_e_im", _list(pa.float64())),
        _required("source_yprim_row", _list(pa.int16())),
        _required("source_yprim_col", _list(pa.int16())),
        _required("source_yprim_g", _list(pa.float64())),
        _required("source_yprim_b", _list(pa.float64())),
    ]
)
"""``variants/variants``: one row per accepted variant; ``perturbation`` is JSON. The ``source_*``
columns are its voltage source: the Vsource's ideal voltage (V, at 1 pu) per conductor of its
terminal 1 (``source_positions``, ``source_node_idx``, ``source_e_*``, one item per conductor) and
the non-zero entries of its admittance (S) between the ideal voltages and its nodes
(``source_yprim_*``; ``row``/``col`` are ``source_positions`` values)."""

# ---------------------------------------------------- network-state level (outputs.md §5)

YPRIM_STATE = pa.schema([_required("state_id", pa.string()), *YPRIM])

STATES = pa.schema(
    [
        _required("state_id", pa.string()),
        _required("variant_id", pa.string()),
        _required("taps", pa.string()),
        _required("capacitor_states", pa.string()),
    ]
)
"""``states/states``: one row per distinct network state of a variant; JSON columns."""

# ---------------------------------------------------------------- network level (outputs.md §3)

CATALOG_NETWORKS = pa.schema(
    [
        _required("network_id", pa.string()),
        _required("network_idx", pa.int32()),
        _nullable("representation", pa.string()),
        _required("source", pa.string()),
        _required("original_format", pa.string()),
        _nullable("converter", pa.string()),
        _required("license", pa.string()),
        _required("citation", pa.string()),
        _required("n_buses", pa.int32()),
        _required("n_nodes", pa.int32()),
        _required("n_elements", pa.int32()),
        _required("neutral_representation", pa.string()),
        _required("has_split_phase", pa.bool_()),
        _required("s_base_va", pa.float64()),
        _required("frequency_hz", pa.float64()),
        _required("engine_version", pa.string()),
        _required("source_sha256", pa.string()),
    ]
)
"""``catalog/networks``: one row per network of the dataset, its provenance (catalog source,
licence, citation, checksum of the fetched files) and what was compiled."""

# ---------------------------------------------------------------- scenario level (outputs.md §6)

# float32 for currents, powers and setpoints; float64 for voltages, admittances and costs.

SCENARIO_META = pa.schema(
    [
        _required("scenario_id", pa.int64()),
        _required("network_id", pa.string()),
        _required("variant_id", pa.string()),
        _nullable("state_id", pa.string()),
        _nullable("origin", pa.string()),
        _required("seed", pa.uint64()),
        _nullable("profile_time_s", pa.int64()),
        _required("profile_source", pa.string()),
        _required("der_penetration", pa.float32()),
        _nullable("source_v_pu", pa.float32()),
        _nullable("source_u2", pa.float32()),
        _nullable("source_u2_angle_rad", pa.float32()),
        _required("pf_status", pa.string()),
        _nullable("pf_message", pa.string()),
        _required("n_off_setpoint", pa.int32()),
        _nullable("n_pv_tripped", pa.int32()),
        _required("pf_iterations", pa.int16()),
        _nullable("residual_rel", pa.float32()),
        _required("t_solve_s", pa.float32()),
        _required("t_extract_s", pa.float32()),
        _nullable("trajectory_id", pa.int32()),
        _nullable("step_idx", pa.int32()),
        _nullable("elapsed_s", pa.int64()),
        _nullable("duration_s", pa.int64()),
        _nullable("transition_status", pa.string()),
        _nullable("energy_source_j", pa.float64()),
        _nullable("energy_losses_j", pa.float64()),
    ]
)
"""``scenarios/scenario_meta``: one row per scenario. The generator and engine versions, the schema
version and the config hash are the dataset's, in ``manifest.json``. The temporal columns
(:data:`TEMPORAL_COLUMNS`, added in 2.5.0) are set on every planned output of a QSTS trajectory
and null on a snapshot scenario."""
TEMPORAL_COLUMNS = (
    "trajectory_id",
    "step_idx",
    "elapsed_s",
    "duration_s",
    "transition_status",
    "energy_source_j",
    "energy_losses_j",
)
"""The columns of ``scenarios/scenario_meta`` that schemas before 2.5.0 did not have (null when
absent: a snapshot scenario)."""
TRANSITION_STATUSES = ("ok", "verification_failed", "diverged", "unreachable")
"""``scenario_meta.transition_status`` of a QSTS output: the live step reached a state (``ok``),
it did but its frozen label disagrees with it (``verification_failed``), the live step failed
(``diverged``), or the path ended before it (``unreachable``)."""

TRAJECTORY_PATHS = pa.schema(
    [
        _required("network_id", pa.string()),
        _required("variant_id", pa.string()),
        _required("trajectory_id", pa.int32()),
        _required("start_index", pa.int64()),
        _required("warmup_steps", pa.int32()),
        _required("steps", pa.int32()),
        _required("input_step_s", pa.int32()),
        _required("output_step_s", pa.int32()),
        _required("control_step_s", pa.int32()),
        _nullable("calendar_origin", pa.string()),
        _nullable("solar_day_of_year", pa.int16()),
        _required("source_digest", pa.string()),
        _required("mapping_digest", pa.string()),
        _required("seed_fingerprint", pa.uint64()),
        _required("init_method", pa.string()),
        _required("n_converged", pa.int32()),
        _required("n_failed", pa.int32()),
        _required("n_unreachable", pa.int32()),
        _nullable("first_failed_step", pa.int32()),
        _nullable("failure_reason", pa.string()),
        _nullable("n_clipped_source_v", pa.int32()),
        _nullable("n_clipped_source_u2", pa.int32()),
        _nullable("n_clipped_cloudiness", pa.int32()),
        _nullable("n_clipped_wind", pa.int32()),
    ]
)
"""``trajectories/paths``: one row per QSTS trajectory of a variant (added in 2.5.0; absent from
a snapshot dataset), in the part of the trajectory's first chunk."""

TRAJECTORY_EVENTS = pa.schema(
    [
        _required("network_id", pa.string()),
        _required("variant_id", pa.string()),
        _required("trajectory_id", pa.int32()),
        _required("engine_time_s", pa.int64()),
        _required("order_in_tick", pa.int32()),
        _required("device", pa.string()),
        _nullable("winding", pa.int32()),
        _required("before", pa.float64()),
        _required("after", pa.float64()),
        _required("reason", pa.string()),
    ]
)
"""``trajectories/events``: one row per controlled device whose state changed in a solved tick of
a QSTS trajectory's live path (a tap, capacitor steps, or a PV inverter's status: 0 tripped,
1 reconnecting, 2 connected), warm-up included (added in 2.5.0; absent from a snapshot dataset),
in the part of the trajectory's first chunk (an empty part when nothing moved)."""

TRAJECTORY_STORAGE = pa.schema(
    [
        _required("network_id", pa.string()),
        _required("variant_id", pa.string()),
        _required("trajectory_id", pa.int32()),
        _nullable("step_idx", pa.int32()),
        _required("element_idx", pa.int32()),
        _required("e_before_j", pa.float64()),
        _required("e_after_j", pa.float64()),
        _required("soc", pa.float64()),
        _required("e_charge_j", pa.float64()),
        _required("e_discharge_j", pa.float64()),
        _required("p_req_w", pa.float64()),
        _required("q_req_var", pa.float64()),
        _required("p_w", pa.float64()),
        _required("q_var", pa.float64()),
        _required("p_ch_limit_w", pa.float64()),
        _required("p_dis_limit_w", pa.float64()),
        _required("n_limited_ticks", pa.int32()),
        _nullable("limit_reason", pa.string()),
    ]
)
"""``trajectories/storage``: one row per generated storage unit and closed interval of a QSTS
trajectory's live path, the warm-up (``step_idx`` null) then each reached output (added in 2.5.0;
absent from a snapshot dataset), in the part of the trajectory's first chunk (an empty part
without storage units)."""

NODE_RESULTS = pa.schema(
    [
        _required("scenario_id", pa.int64()),
        _required("node_idx", pa.int32()),
        _required("v_re", pa.float64()),
        _required("v_im", pa.float64()),
    ]
)
"""Node voltages; float64. Injections are ``Y_state V``."""

LOADS = pa.schema(
    [
        _required("scenario_id", pa.int64()),
        _required("element_idx", pa.int32()),
        _required("p_w", pa.float32()),
        _required("q_var", pa.float32()),
    ]
)

DER = pa.schema(
    [
        _required("scenario_id", pa.int64()),
        _required("element_idx", pa.int32()),
        _required("der_type", pa.string()),
        _required("p_w", pa.float32()),
        _required("q_var", pa.float32()),
        _required("p_avail_w", pa.float32()),
        _required("s_rated_va", pa.float32()),
        _nullable("tripped", pa.bool_()),
    ]
)

OPF_META = pa.schema(
    [
        _required("scenario_id", pa.int64()),
        _required("opf_status", pa.string()),
        _nullable("opf_message", pa.string()),
        _required("opf_class", pa.string()),
        _required("cost_preset", pa.string()),
        _required("source_c1", pa.float64()),
        _required("source_c2", pa.float64()),
        _nullable("objective", pa.float64()),
        _nullable("source_p_w", pa.float64()),
        _nullable("iterations", pa.int32()),
        _nullable("t_solve_s", pa.float32()),
        _nullable("curtailment_w", pa.float32()),
        _nullable("verified", pa.bool_()),
        _nullable("verify_reason", pa.string()),
        _nullable("verify_max_dv_pu", pa.float64()),
        _nullable("verify_max_bound_excess_pu", pa.float64()),
        _nullable("controls_hold", pa.bool_()),
        _nullable("n_vmin_active", pa.int32()),
        _nullable("n_vmax_active", pa.int32()),
        _nullable("n_rating_active", pa.int32()),
        _nullable("opf_start", pa.string()),
        _nullable("source_c1_export", pa.float64()),
        _nullable("source_c2_export", pa.float64()),
        _nullable("opf_state_id", pa.string()),
    ]
)
"""``opf/opf_meta``: one row per scenario of a dataset with OPF labels. ``source_c1_export``,
``source_c2_export`` (the source's cost of exported power) and ``opf_state_id`` (the network state
of the OPF) were added in 2.3.0."""
OPF_META_COLUMNS_2_3 = ("source_c1_export", "source_c2_export", "opf_state_id")
"""The columns of ``opf/opf_meta`` that schemas before 2.3.0 did not have (null when absent: the
export costs those of import, the state the scenario's)."""

OPF_DER = pa.schema(
    [
        _required("scenario_id", pa.int64()),
        _required("element_idx", pa.int32()),
        _required("p_w", pa.float32()),
        _required("q_var", pa.float32()),
        _required("q_max_var", pa.float32()),
        _required("c1", pa.float64()),
        _required("c2", pa.float64()),
    ]
)
"""``opf/opf_der``: the dispatch of each controllable DER unit (the PV units, the wind units, the
storage units at their active set-points, then the dispatchable generators: the rows of
``scenarios/der``), for the scenarios with an OPF label (verified:
:func:`~gridfm_datakit_distr.opf.support.is_opf_label`)."""

# ----------------------------------------- positive-sequence view (outputs.md §7.2), datakit's


def _datakit(table: str, extras: list[pa.Field[Any]]) -> pa.Schema:
    """datakit's columns of ``table`` in its order and types (int64, int8, else float64), then
    the ``x_`` extras."""
    columns = {
        "bus": datakit.BUS_COLUMNS,
        "gen": datakit.GEN_COLUMNS,
        "branch": datakit.BRANCH_COLUMNS,
        "y_bus": datakit.YBUS_COLUMNS,
    }[table]
    ints = datakit.INT_COLUMNS[table]
    types = {"int64": pa.int64(), "int8": pa.int8()}
    fields = [_required(c, types.get(ints.get(c, ""), pa.float64())) for c in columns]
    return pa.schema(fields + extras)


_X_SCENARIO = _required("x_scenario_id", pa.int64())
DATAKIT_BUS = _datakit(
    "bus",
    [
        _X_SCENARIO,
        _required("x_truth_Vm", pa.float64()),
        _required("x_truth_Va", pa.float64()),
        _required("x_der_p_mw", pa.float64()),
        _required("x_der_q_mvar", pa.float64()),
        _required("x_der_p_avail_mw", pa.float64()),
    ],
)
DATAKIT_GEN = _datakit("gen", [_X_SCENARIO])
DATAKIT_BRANCH = _datakit("branch", [_X_SCENARIO, _required("x_vector_shift_deg", pa.float64())])
DATAKIT_YBUS = _datakit("y_bus", [_X_SCENARIO])
DATAKIT_TABLES = {
    "bus": DATAKIT_BUS,
    "gen": DATAKIT_GEN,
    "branch": DATAKIT_BRANCH,
    "y_bus": DATAKIT_YBUS,
}
"""datakit's tables of the positive-sequence view as ``export-posseq`` writes them (not dataset
tables)."""

# The positive-sequence export's files next to datakit's tables (outputs.md §7.2).
POSSEQ_SCENARIOS = pa.schema(
    [
        _required("scenario_id", pa.int64()),
        _required("variant_id", pa.string()),
        _required("view_status", pa.string()),
        _nullable("view_message", pa.string()),
    ]
)
"""``posseq_scenarios.parquet``: every scenario whose full model converged and its view's
status."""
POSSEQ_MAPPING = pa.schema(
    [
        _required("variant_id", pa.string()),
        _required("posseq_bus", pa.int64()),
        _required("backbone_bus", pa.string()),
        _required("aggregated_buses", pa.string()),
    ]
)
"""``posseq_mapping.parquet``: the buses of the full model each bus of the view aggregates."""

TRAJECTORY_TABLES = {
    "trajectories/paths": TRAJECTORY_PATHS,
    "trajectories/events": TRAJECTORY_EVENTS,
    "trajectories/storage": TRAJECTORY_STORAGE,
}
"""Optional tables of a QSTS dataset (one part per trajectory), outside the snapshot table lists
so that a snapshot dataset reads and merges unchanged."""

SCENARIO_TABLES = {
    "scenarios/scenario_meta": SCENARIO_META,
    "scenarios/node_results": NODE_RESULTS,
    "scenarios/loads": LOADS,
    "scenarios/der": DER,
    "opf/opf_meta": OPF_META,
    "opf/opf_der": OPF_DER,
    "opf/opf_node_results": NODE_RESULTS,
}
"""Scenario-level tables (one part per chunk) -> schema."""

TABLES: dict[str, pa.Schema] = {
    "catalog/networks": CATALOG_NETWORKS,
    "variants/variants": VARIANTS,
    "variants/nodes": NODES,
    "variants/elements": ELEMENTS,
    "variants/element_terminals": ELEMENT_TERMINALS,
    "variants/yprim": YPRIM,
    "states/yprim_state": YPRIM_STATE,
    "states/states": STATES,
}
"""Every other dataset table (network, variant and state level): its path (relative to the dataset
root, without extension) -> schema."""


def check_schema(table: pa.Table, schema: pa.Schema, name: str) -> None:
    """Raise ``ValueError`` unless ``table`` has exactly ``schema`` (names, types, nullability)."""
    if not table.schema.equals(schema, check_metadata=False):
        raise ValueError(
            f"table {name!r} does not match its schema:\n{table.schema}\nexpected:\n{schema}"
        )
