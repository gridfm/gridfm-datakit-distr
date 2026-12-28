"""Causal, asynchronous measurements over QSTS trajectories: exact aggregation, a placement fixed
across tap changes, delayed SCADA and smart meter deliveries, interrupted windows, and readings
of the past that no change to a later step can alter.

The dataset is the regulated feeder of ``test_qsts_dataset``: two overlapping trajectories of
twelve one-minute outputs, whose regulator changes tap at step 3 of trajectory 0; its smart
meters integrate three-minute windows ``(0, 180] ... (540, 720]``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sp
from pydantic import ValidationError

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.temporal_splits import make_temporal_splits
from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.temporal import (
    TemporalMeasurementStreamer,
    TrajectoryTelemetry,
    aggregate_voltage,
    integrate_energy_wh,
    interval_average,
    interval_sigma,
    readings_available_at,
)
from gridfm_datakit_distr.measurements.temporal_types import (
    INSTANTANEOUS_QUANTITIES,
    TemporalMeasurementConfig,
    TemporalReading,
)
from gridfm_datakit_distr.solve.executor import generate
from tests.test_qsts_dataset import CONFIG, catalog

VARIANT = "t/q/v0000"
SERVICES = ("svc:a.1->ground", "svc:b.2->ground", "svc:b.3->ground")
BASE = MeasurementConfig.model_validate(
    {
        "study": "temporal",
        "services": {"share": 1.0},
        "head": {"selector": "explicit", "explicit": [["Transformer.ra", 0]]},
    }
)
STUDY = TemporalMeasurementConfig(
    base=BASE,
    scada_delay_s=5,
    scada_jitter_s=90,
    smart_meter_window_s=180,
    smart_meter_delay_s=30,
    smart_meter_jitter_s=60,
    allow_partial_windows=True,
)
"""SCADA within ``[5, 95]`` s, smart meters within ``[30, 90]`` s of their window's end."""


def generate_dataset(
    root: Path, scenarios: dict[str, Any] | None = None, *, steps: int = 12
) -> Path:
    """The QSTS dataset of the module doc (``steps`` outputs per trajectory), or a snapshot one
    of the same feeder."""
    data = copy.deepcopy(CONFIG)
    data["scenarios"]["trajectories"].update({"start_indices": [0, 3], "steps": steps})
    if scenarios is not None:
        data["scenarios"] = scenarios
    generate(GenerationConfig.model_validate(data), root / "out", catalog=catalog(root), root=root)
    return root / "out"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_dataset(tmp_path_factory.mktemp("temporal"))


def simulate(
    root: Path, config: TemporalMeasurementConfig = STUDY, trajectory: int = 0
) -> TrajectoryTelemetry:
    streamer = TemporalMeasurementStreamer(DatasetReader(root), config)
    return streamer.simulate_trajectory(VARIANT, trajectory)


def rewrite(root: Path, table: str, change: Callable[[dict[str, Any]], None]) -> None:
    """Apply ``change`` to every row of every part of ``table``, in place."""
    for part in sorted((root / table).rglob("*.parquet")):
        stored = pq.read_table(part)
        rows = stored.to_pylist()
        for row in rows:
            change(row)
        pq.write_table(pa.Table.from_pylist(rows, schema=stored.schema), part)


def interrupt(root: Path, statuses: dict[int, tuple[str, str]]) -> None:
    """Give the outputs ``statuses`` (scenario id: pf and transition status) those statuses; a
    failed live step reaches no state."""

    def change(row: dict[str, Any]) -> None:
        if row["scenario_id"] in statuses:
            row["pf_status"], row["transition_status"] = statuses[row["scenario_id"]]
            if row["transition_status"] != "verification_failed":
                row["state_id"] = None

    rewrite(root, "scenarios/scenario_meta", change)


def bits(value: Any) -> Any:
    """A bit-exact, comparable image of ``value`` (floats by their hex, arrays by their bytes)."""
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if sp.issparse(value):
        csr = sp.csr_matrix(value)
        return csr.shape, bits(csr.data), bits(csr.indices), bits(csr.indptr)
    if isinstance(value, tuple | list):
        return tuple(bits(v) for v in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return type(value).__name__, tuple(
            bits(getattr(value, f.name)) for f in dataclasses.fields(value)
        )
    return value.hex() if isinstance(value, float) else value


def is_head(r: TemporalReading) -> bool:
    return not r.sensor_id.startswith("service_meter@")


# ----------------------------------------------------------------------- exact aggregation


@pytest.mark.parametrize("durations", [[900], [300] * 3, [60] * 15])
def test_constant_power_over_a_quarter_hour(durations: list[int]) -> None:
    power = [1000.0] * len(durations)
    assert integrate_energy_wh(power, durations) == 250.0
    assert abs(integrate_energy_wh(np.array(power), np.array(durations)) - 250.0) <= 1e-12
    assert interval_average(power, durations) == 1000.0


def test_voltage_aggregation_by_hand() -> None:
    """220 V for 300 s, then 240 V for 600 s."""
    v, dt = [220.0, 240.0], [300, 600]
    mean = (220.0 * 300 + 240.0 * 600) / 900  # 700 / 3
    rms = math.sqrt((220.0**2 * 300 + 240.0**2 * 600) / 900)  # sqrt(163600 / 3)
    assert aggregate_voltage(v, dt, "instantaneous") == 240.0
    assert math.isclose(aggregate_voltage(v, dt, "arithmetic_mean"), 700 / 3, rel_tol=1e-15)
    assert math.isclose(aggregate_voltage(v, dt, "arithmetic_mean"), mean, rel_tol=1e-15)
    assert math.isclose(aggregate_voltage(v, dt, "rms"), math.sqrt(163600 / 3), rel_tol=1e-15)
    assert math.isclose(aggregate_voltage(v, dt, "rms"), rms, rel_tol=1e-15)
    assert aggregate_voltage(v, dt, "rms") > aggregate_voltage(v, dt, "arithmetic_mean")
    assert aggregate_voltage([230.0], [60], "rms") == 230.0


def test_interval_sigma_is_the_spread_of_the_weighted_mean() -> None:
    assert interval_sigma(2.0, [60]) == 2.0
    assert math.isclose(interval_sigma(2.0, [60] * 4), 1.0, rel_tol=1e-15)
    assert math.isclose(interval_sigma(3.0, [300, 600]), math.sqrt(5.0), rel_tol=1e-15)
    energy = interval_sigma(3.0, [300, 600], is_energy_wh=True)
    assert math.isclose(energy, math.sqrt(5.0) * 900 / 3600, rel_tol=1e-15)
    # the formula against the spread of the weighted mean of independent per-step errors
    dt = np.array([60, 120, 300, 420])
    eps = np.random.default_rng(0).standard_normal((200_000, dt.size)) * 3.0
    spread = float(np.std(eps @ (dt / dt.sum())))
    assert math.isclose(spread, interval_sigma(3.0, dt), rel_tol=0.01)


@pytest.mark.parametrize(
    ("values", "durations"),
    [
        ([1.0, 2.0], [60]),
        ([], []),
        ([1.0], [0]),
        ([1.0], [-60]),
        ([math.nan], [60]),
        ([math.inf], [60]),
        ([1.0], [60.0]),
        ([[1.0]], [[60]]),
    ],
)
def test_primitives_refuse_bad_series(values: Any, durations: Any) -> None:
    for aggregate in (integrate_energy_wh, interval_average):
        with pytest.raises(ValueError, match=r"values|durations"):
            aggregate(values, durations)
    with pytest.raises(ValueError, match=r"values|durations"):
        aggregate_voltage(values, durations, "rms")


def test_primitives_refuse_bad_modes_and_sigmas() -> None:
    with pytest.raises(ValueError, match="aggregation"):
        aggregate_voltage([230.0], [60], "median")  # type: ignore[arg-type]
    for sigma in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="sigma"):
            interval_sigma(sigma, [60])
    with pytest.raises(ValueError, match="durations"):
        interval_sigma(1.0, [60, 0])


# ----------------------------------------------------------------------- placement, SCADA


def test_the_placement_holds_across_tap_changes(dataset: Path) -> None:
    telemetry = simulate(dataset)
    truth = [t for t in telemetry.truth_steps if t.info.eligible]
    assert len(truth) == len(telemetry.steps) == 12
    by_state = {t.info.state_id: t for t in truth}
    assert len(by_state) >= 2  # the regulator moved
    yprims = [t.model.elements[1].yprim for t in by_state.values() if t.model is not None]
    assert not np.array_equal(yprims[0], yprims[1])  # Transformer.ra at another tap
    layouts = [t.layout for t in truth if t.layout is not None]
    assert {layout.channel_ids for layout in layouts} == {layouts[0].channel_ids}
    assert telemetry.placement_service_ids == SERVICES
    for layout in layouts:
        metered = [s.location_id for s in layout.sensors if s.kind == "service_meter"]
        assert tuple(metered) == SERVICES
    # the meters read every step, and the other trajectory of the variant has the same
    assert {r.sensor_id for r in telemetry.readings} == {s.sensor_id for s in layouts[0].sensors}
    assert simulate(dataset, trajectory=1).placement_service_ids == SERVICES


def test_scada_reads_each_step_and_arrives_late(dataset: Path) -> None:
    telemetry = simulate(dataset)
    head = [r for r in telemetry.readings if is_head(r)]
    layout = telemetry.truth_steps[0].layout
    assert layout is not None
    head_channels = [c for c in layout.channels if not c.sensor_id.startswith("service_meter@")]
    assert len(head) == 12 * len(head_channels)
    for r in head:
        step = telemetry.steps[r.step_indices[0]]
        assert r.quantity_kind in INSTANTANEOUS_QUANTITIES
        assert r.interval_start_s == r.interval_end_s == r.obs_time_s == step.elapsed_s
        assert 5 <= r.arrival_time_s - r.obs_time_s <= 95
        assert r.present
    assert {r.quantity_kind for r in head} == INSTANTANEOUS_QUANTITIES
    late = [r for r in head if r.arrival_time_s > r.obs_time_s + 60]
    assert late  # delivered after the next step's reading was made


# ------------------------------------------------------------------------- smart meters


def test_smart_meters_integrate_the_trajectory(dataset: Path) -> None:
    """Four complete windows of three steps; each reading is its clean aggregate of the stored
    states plus one standardized error, shared by a channel's energy and average power."""
    telemetry = simulate(dataset)
    meters = [r for r in telemetry.readings if not is_head(r)]
    assert len(meters) == 4 * 3 * 5  # windows x meters x (Wh, varh, W, var, V)
    layout = telemetry.truth_steps[0].layout
    assert layout is not None
    position = {c.channel_id: i for i, c in enumerate(layout.channels)}
    errors: dict[tuple[str, int], list[float]] = {}
    for r in meters:
        assert not r.is_partial
        assert r.covered_duration_s == 180
        assert r.obs_time_s == r.interval_end_s
        assert (r.interval_start_s, r.interval_end_s) == (r.interval_end_s - 180, r.interval_end_s)
        assert 30 <= r.arrival_time_s - r.obs_time_s <= 90
        steps = [telemetry.truth_steps[k] for k in r.step_indices]
        assert [s.info.elapsed_s for s in steps] == list(
            range(r.interval_start_s + 60, r.interval_end_s + 1, 60)
        )
        channel = r.channel_id
        assert channel in position  # the layout channel itself, whatever the quantity
        series = [float(s.clean_instantaneous[position[channel]]) for s in steps]  # type: ignore[index]
        dt = [60, 60, 60]
        clean = {
            "active_energy_wh": integrate_energy_wh,
            "reactive_energy_varh": integrate_energy_wh,
            "interval_avg_w": interval_average,
            "interval_avg_var": interval_average,
            "interval_v_rms": lambda v, d: aggregate_voltage(v, d, "rms"),
        }[r.quantity_kind](series, dt)
        energy = r.quantity_kind.endswith(("_wh", "_varh"))
        sigma = 50.0 if r.channel_kind != "v_mag" else 1.0
        assert r.sigma == interval_sigma(sigma, dt, is_energy_wh=energy)
        eps = (r.value - clean) / r.sigma
        assert abs(eps) < 6.0
        errors.setdefault((channel, r.interval_end_s), []).append(eps)
    assert len(errors) == 4 * 3 * 3
    assert all(max(e) - min(e) < 1e-6 for e in errors.values())  # one per channel and window


def test_voltage_aggregation_modes_and_outputs(dataset: Path) -> None:
    mean = simulate(dataset, STUDY.with_updates(voltage_aggregation="arithmetic_mean"))
    snap = simulate(dataset, STUDY.with_updates(voltage_aggregation="instantaneous"))
    energy = simulate(dataset, STUDY.with_updates(smart_meter_emit_avg_w=False))
    assert {
        r.quantity_kind for r in mean.readings if r.channel_kind == "v_mag" and not is_head(r)
    } == {"interval_v_mean"}
    instant = [r for r in snap.readings if r.channel_kind == "v_mag" and not is_head(r)]
    assert {r.quantity_kind for r in instant} == {"instantaneous_v"}
    for r in instant:  # the voltage at the window's last step, observed at its end
        assert r.interval_start_s == r.interval_end_s == r.obs_time_s
        assert r.step_indices == (r.interval_end_s // 60 - 1,)
        assert r.sigma == 1.0
    kinds = {r.quantity_kind for r in energy.readings if not is_head(r)}
    assert kinds == {"active_energy_wh", "reactive_energy_varh", "interval_v_rms"}


def test_interrupted_windows_are_never_bridged(dataset: Path, tmp_path: Path) -> None:
    """Step 4 fails verification (the path goes on), step 7 diverges and the rest is
    unreachable: window (180, 360] keeps the runs (180, 240] and (300, 360], window
    (360, 540] the run (360, 420], window (540, 720] nothing."""
    copy_ = tmp_path / "copy"
    shutil.copytree(dataset, copy_)
    sid = {s.step_idx: s.scenario_id for s in simulate(dataset).steps}
    statuses = {sid[4]: ("converged", "verification_failed"), sid[7]: ("not_converged", "diverged")}
    statuses |= {sid[k]: ("error", "unreachable") for k in range(8, 12)}
    interrupt(copy_, statuses)
    telemetry = simulate(copy_)
    eligible = [s.step_idx for s in telemetry.steps if s.eligible]
    assert eligible == [0, 1, 2, 3, 5, 6]
    reasons = {s.step_idx: s.skip_reason for s in telemetry.steps if not s.eligible}
    assert reasons[4] == "transition_verification_failed"
    assert reasons[7] == reasons[11] == "pf_not_converged"
    assert {r.step_indices[0] for r in telemetry.readings if is_head(r)} == set(eligible)
    meters = [r for r in telemetry.readings if not is_head(r)]
    spans = {
        (r.interval_start_s, r.interval_end_s, r.obs_time_s, r.is_partial, r.step_indices)
        for r in meters
        if r.quantity_kind == "active_energy_wh"
    }
    assert spans == {
        (0, 180, 180, False, (0, 1, 2)),
        (180, 240, 360, True, (3,)),
        (300, 360, 360, True, (5,)),
        (360, 420, 540, True, (6,)),
    }
    for r in meters:
        assert not {4, 7, 8, 9, 10, 11} & set(r.step_indices)
        assert r.interval_end_s <= 240 or r.interval_start_s >= 300  # never across (240, 300]
        assert r.covered_duration_s == r.interval_end_s - r.interval_start_s
    with pytest.raises(ValueError, match="no network state"):
        telemetry.causal_frame_at(4)
    with pytest.raises(ValueError, match="plans no step"):
        telemetry.causal_frame_at(12)
    strict = simulate(copy_, STUDY.with_updates(allow_partial_windows=False))
    assert {(r.interval_start_s, r.interval_end_s) for r in strict.readings if not is_head(r)} == {
        (0, 180)
    }


# --------------------------------------------------------------------------- causality


def test_arrival_gates_what_an_estimator_sees(dataset: Path) -> None:
    telemetry = simulate(dataset)
    readings = telemetry.readings
    for r in readings:
        assert r not in readings_available_at(readings, r.arrival_time_s - 1)
        assert r in readings_available_at(readings, r.arrival_time_s)
    shown = readings_available_at(readings, 10_000)
    assert shown == tuple(
        sorted(readings, key=lambda r: (r.arrival_time_s, r.obs_time_s, r.channel_id))
    )
    for step in telemetry.steps:
        frame = telemetry.causal_frame_at(step.step_idx)
        assert frame.query_time_s == step.elapsed_s
        assert frame.step_duration_s == 60
        assert frame.arrived_readings == readings_available_at(readings, step.elapsed_s)
        assert all(r.arrival_time_s <= step.elapsed_s for r in frame.arrived_readings)
    frame = telemetry.causal_frame_at(5)
    assert any(not is_head(r) for r in frame.arrived_readings)  # the first window has arrived
    future = next(r for r in readings if r.arrival_time_s > frame.query_time_s)
    with pytest.raises(ValueError, match="causality violation"):
        dataclasses.replace(frame, arrived_readings=(*frame.arrived_readings, future))


def test_lost_packets_are_absent_markers(dataset: Path) -> None:
    lossy = simulate(dataset, STUDY.with_updates(packet_drop_rate=0.3))
    lossier = simulate(dataset, STUDY.with_updates(packet_drop_rate=0.6))
    absent = [r for r in lossy.readings if not r.present]
    assert absent
    assert all(r.value == 0.0 and r.sigma > 0.0 for r in absent)
    everything = readings_available_at(lossy.readings, 10_000, include_absent=True)
    assert len(everything) == len(lossy.readings)
    assert not any(r in readings_available_at(lossy.readings, 10_000) for r in absent)
    assert all(
        r.present for s in lossy.steps for r in lossy.causal_frame_at(s.step_idx).arrived_readings
    )

    def lost(t: TrajectoryTelemetry) -> set[tuple[str, int]]:
        return {(r.channel_id, r.interval_end_s) for r in t.readings if not r.present}

    assert lost(lossy) < lost(lossier)  # a packet lost at a rate is lost at every larger one


LOSSY = {"packet_drop_rate": 0.2, "base": BASE.with_updates(noise={"sensor_dropout": 0.2})}
IMMEDIATE = {"scada_delay_s": 0, "scada_jitter_s": 0, "smart_meter_delay_s": 0}
IMMEDIATE |= {"smart_meter_jitter_s": 0}


@pytest.mark.parametrize("delivery", [{}, IMMEDIATE], ids=["delayed", "immediate"])
def test_a_future_change_never_reaches_the_past(
    dataset: Path, tmp_path: Path, delivery: dict[str, int]
) -> None:
    """Change every voltage and load after step k = 4 (t = 300 s) and fail step 5, which cuts
    window (180, 360] short: every reading delivered by 300 s and every causal frame up to step
    4 is bit-for-bit the same, even when readings arrive the moment they are made."""
    study = STUDY.with_updates(**LOSSY, **delivery)
    before = simulate(dataset, study)
    k, t_k = 4, 300
    later = {s.scenario_id for s in before.steps if s.step_idx > k}
    copy_ = tmp_path / "copy"
    shutil.copytree(dataset, copy_)

    def scale_voltage(row: dict[str, Any]) -> None:
        if row["scenario_id"] in later:
            row["v_re"], row["v_im"] = 1.02 * row["v_re"], 1.02 * row["v_im"]

    def scale_load(row: dict[str, Any]) -> None:
        if row["scenario_id"] in later:
            row["p_w"] = 1.1 * row["p_w"]

    rewrite(copy_, "scenarios/node_results", scale_voltage)
    rewrite(copy_, "scenarios/loads", scale_load)
    interrupt(copy_, {before.steps[k + 1].scenario_id: ("not_converged", "diverged")})
    after = simulate(copy_, study)

    def past(t: TrajectoryTelemetry) -> tuple[TemporalReading, ...]:
        return readings_available_at(t.readings, t_k, include_absent=True)

    assert past(before)
    assert any(not is_head(r) for r in past(before))
    assert any(not r.present for r in past(before))
    assert bits(past(after)) == bits(past(before))
    for j in range(k + 1):
        assert bits(after.causal_frame_at(j)) == bits(before.causal_frame_at(j))
    assert bits(after.readings) != bits(before.readings)  # the change is seen, later
    assert bits(after.causal_frame_at(8)) != bits(before.causal_frame_at(8))


def test_the_trajectory_length_never_reaches_the_past(dataset: Path, tmp_path: Path) -> None:
    """The same trajectories cut to ten outputs (600 s): the same states up to step 9, so every
    reading delivered by 600 s and every frame of trajectory 1 is bit-for-bit the same, though
    its scenario ids (``s = r * T + j``) differ; the window (540, 720] it never closes is never
    read, though its first step is converged."""
    study = STUDY.with_updates(**LOSSY)
    short_dataset = generate_dataset(tmp_path, steps=10)
    full, short = simulate(dataset, study, 1), simulate(short_dataset, study, 1)
    assert [s.scenario_id for s in short.steps] != [s.scenario_id for s in full.steps][:10]
    delivered = readings_available_at(full.readings, 600, include_absent=True)
    assert bits(readings_available_at(short.readings, 600, include_absent=True)) == bits(delivered)
    for j in range(10):
        assert bits(short.causal_frame_at(j)) == bits(full.causal_frame_at(j))
    assert short.steps[9].eligible
    assert max(r.interval_end_s for r in short.readings if not is_head(r)) == 540


# --------------------------------------------------------------------- refusals, splits


def test_refuses_snapshot_and_older_datasets(dataset: Path, tmp_path: Path) -> None:
    snapshot = generate_dataset(tmp_path / "snapshot", {"n_scenarios_per_variant": 2})
    with pytest.raises(ValueError, match="no temporal aggregation from shuffled snapshots"):
        TemporalMeasurementStreamer(DatasetReader(snapshot), STUDY)
    older = tmp_path / "older"
    shutil.copytree(dataset, older)
    manifest = json.loads((older / "manifest.json").read_text())
    manifest["schema_version"] = "2.4.0"
    (older / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"schema 2\.5\.0"):
        TemporalMeasurementStreamer(DatasetReader(older), STUDY)


@pytest.mark.parametrize(
    "updates",
    [
        {"scada_delay_s": -1},
        {"scada_jitter_s": -1},
        {"smart_meter_delay_s": -120},
        {"smart_meter_jitter_s": -1},
        {"smart_meter_window_s": 0},
        {"smart_meter_window_s": -900},
        {"packet_drop_rate": 1.5},
        {"smart_meter_emit_energy_wh": False, "smart_meter_emit_avg_w": False},
    ],
)
def test_rejects_invalid_configs(updates: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        STUDY.with_updates(**updates)


def test_public_digest_hides_the_seed() -> None:
    """The seed moves the private digest only; any other field moves both."""
    reseeded = STUDY.with_updates(base=BASE.with_updates(seed=BASE.seed + 1))
    assert reseeded.study_digest() != STUDY.study_digest()
    assert reseeded.public_study_digest() == STUDY.public_study_digest()
    delayed = STUDY.with_updates(scada_delay_s=STUDY.scada_delay_s + 1)
    assert delayed.public_study_digest() != STUDY.public_study_digest()


def test_without_smart_meters_any_window_will_do(dataset: Path) -> None:
    """A window that splits the steps is refused only where smart meters read it."""
    misaligned = STUDY.with_updates(smart_meter_window_s=90)
    with pytest.raises(ValueError, match="smart_meter_window_s must align"):
        simulate(dataset, misaligned)
    no_meters = misaligned.with_updates(base=BASE.with_updates(services={"share": 0.0}))
    telemetry = simulate(dataset, no_meters)
    assert telemetry.placement_service_ids == ()
    assert telemetry.readings
    assert all(is_head(r) for r in telemetry.readings)


def test_no_power_outputs_without_service_power() -> None:
    quiet = BASE.with_updates(services={"share": 1.0, "p_sigma_w": None, "q_sigma_var": None})
    off = {"smart_meter_emit_energy_wh": False, "smart_meter_emit_avg_w": False}
    assert STUDY.with_updates(base=quiet, **off).smart_meter_emit_avg_w is False


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        (
            {
                "reference": "synchronized",
                "head": {**BASE.head.model_dump(), "synchronized_phasor": True},
            },
            "synchronized",
        ),
        ({"services": {"share": 1.0, "synchronized_phasor": True}}, "synchronized"),
        ({"noise": {"outlier_rate": 0.1}}, "not simulated"),
    ],
)
def test_refuses_settings_it_does_not_simulate(
    dataset: Path, updates: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        TemporalMeasurementStreamer(
            DatasetReader(dataset), STUDY.with_updates(base=BASE.with_updates(**updates))
        )


def test_trajectories_by_temporal_split(dataset: Path) -> None:
    streamer = TemporalMeasurementStreamer(DatasetReader(dataset), STUDY)
    both = [(VARIANT, 0), (VARIANT, 1)]
    assert streamer.list_trajectories() == both
    # the two trajectories share source rows: one group, all train with both cutoffs at its end
    table, _ = make_temporal_splits(dataset, cutoffs_s=(960, 960), allow_empty=True)
    assert set(table["split"].to_pylist()) == {"train"}
    assert streamer.list_trajectories(splits=table, split="train") == both
    assert streamer.list_trajectories(splits=table) == both
    with pytest.raises(ValueError, match="temporal split table"):
        streamer.list_trajectories(split="train")
    sids = table["scenario_id"].to_numpy()
    meta = DatasetReader(dataset).meta
    path_of = dict(
        zip(meta["scenario_id"].to_pylist(), meta["trajectory_id"].to_pylist(), strict=True)
    )

    def moved(where: Callable[[int], bool], to: str) -> pa.Table:
        names = [to if where(int(s)) else "train" for s in sids]
        at = table.schema.get_field_index("split")
        return table.set_column(at, table.schema.field(at), pa.array(names))

    whole = moved(lambda s: path_of[s] == 1, "test")  # trajectory 1 in test, whole
    assert streamer.list_trajectories(splits=whole, split="train") == [(VARIANT, 0)]
    assert streamer.list_trajectories(splits=whole, split="test") == [(VARIANT, 1)]
    with pytest.raises(ValueError, match="pass split"):
        streamer.list_trajectories(splits=whole)
    cut = moved(lambda s: s == int(pc.min(table["scenario_id"]).as_py()), "val")  # one step out
    with pytest.raises(ValueError, match="several splits"):
        streamer.list_trajectories(splits=cut, split="train")
    with pytest.raises(ValueError, match="no trajectory 7"):
        streamer.simulate_trajectory(VARIANT, 7)
