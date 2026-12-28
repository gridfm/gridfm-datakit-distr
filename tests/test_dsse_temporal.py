"""Causal trajectory estimators on a four-wire feeder: snapshot WLS of zero-delay readings
against the rolling estimator of delayed SCADA, smart-meter windows and its last estimate.

The trajectory is synthetic, no OpenDSS: each unit's power follows its own slow sinusoid, and a
step's voltages are the Z-bus power flow at it, held for the step. SCADA reads the head at every
step and arrives ``SCADA_DELAY_S`` later; the smart meters average each 900 s window (RMS for
the voltage) and report ``AMI_DELAY_S`` after its end. A frame at ``t`` holds every reading
arrived by ``t``. Eleven free variables against nine head channels: the head alone never makes
the feeder observable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.operators import compile_operators
from gridfm_datakit_distr.measurements.temporal_types import (
    TEMPORAL_QUANTITY_UNITS,
    CausalStepFrame,
    QuantityKind,
    TemporalKey,
    TemporalReading,
)
from gridfm_datakit_distr.measurements.types import (
    CHANNEL_UNITS,
    MeasurementLayout,
    NetworkMeasurementData,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel, Element
from gridfm_datakit_distr.model.pairs import pair_nominal_v, pair_voltages, phase_neutral_pairs
from gridfm_datakit_distr.state_estimation.constraints import linear_constraints
from gridfm_datakit_distr.state_estimation.priors import (
    PseudoMeasurementModel,
    fit_service_priors_from_samples,
)
from gridfm_datakit_distr.state_estimation.temporal import (
    CausalRollingEstimator,
    CausalSnapshotEstimator,
    RollingEstimatorConfig,
    RollingMemory,
    TemporalSolverKind,
    TemporalStepEstimate,
    build_rolling_observation,
    build_snapshot_observation,
)
from tests.test_dsse_wls import feeder_layout
from tests.test_measurement_operators import series_yprim
from tests.test_measurement_placement import Z_CABLE, bus_nodes, four_wire_feeder, solve, unit

STEP_S = 300
WINDOW_S = 900
SCADA_DELAY_S = 60
AMI_DELAY_S = 120
N_STEPS = 10
FIRST_AMI_S = WINDOW_S + AMI_DELAY_S
SIGMA = {"V": 0.5, "A": 0.5, "W": 30.0, "var": 30.0}
INSTANT: dict[str, QuantityKind] = {
    "v_mag": "instantaneous_v",
    "i_mag": "instantaneous_i",
    "p_terminal": "instantaneous_w",
    "q_terminal": "instantaneous_var",
    "p_service": "instantaneous_w",
    "q_service": "instantaneous_var",
}
WINDOWED: dict[str, QuantityKind] = {
    "v_mag": "interval_v_rms",
    "p_service": "interval_avg_w",
    "q_service": "interval_avg_var",
}
KEY = TemporalKey("feeder", 0, 0, 0, "study", 0, 0)
DENSE = RollingEstimatorConfig(solver="dense")
"""Where the backend is not the point: the sparse solver crawls along the weakly read source
angles of phases b and c for tens of iterations."""
METER = "service_meter@svc:b1.2->b1.4"
METERS = ("service_meter@svc:b1.1->b1.4", METER, "service_meter@svc:b1.3->b1.4")


@dataclass(frozen=True)
class Trajectory:
    """A model, its full layout, and per step the true voltages and clean channel readings."""

    model: ElectricalModel
    layout: MeasurementLayout
    network: NetworkMeasurementData
    truth: NDArray[np.complex128]
    clean: NDArray[np.float64]

    def index(self, channel_id: str) -> int:
        return self.layout.channel_ids.index(channel_id)


def trajectory(phase: float = 0.0, extended: bool = False) -> Trajectory:
    model, drawn = extended_feeder() if extended else four_wire_feeder()
    truth = np.stack(
        [
            solve(model, {u: s * (1 + 0.15 * math.sin(2 * math.pi * (k / N_STEPS + u / 7) + phase))
                          for u, s in drawn.items()})
            for k in range(N_STEPS)
        ]
    )  # fmt: skip
    layout = feeder_layout(model)
    clean = np.stack([compile_operators(model, layout).evaluate(v) for v in truth])
    return Trajectory(model, layout, NetworkMeasurementData.from_model(model), truth, clean)


def extended_feeder() -> tuple[ElectricalModel, dict[int, complex]]:
    """The four-wire feeder with a second cable on to a bus b2, where phase a's house moves:
    twelve nodes instead of eight, the same network."""
    model, drawn = four_wire_feeder()
    elements = list(model.elements)
    elements[2] = unit(2, "Load.h1", [8, 11])
    elements.append(
        Element(8, "Line.l2", "line", True, [[4, 5, 6, 7], [8, 9, 10, 11]], series_yprim(Z_CABLE))
    )
    nodes = list(model.nodes) + bus_nodes(8, "b2", "1234")
    return ElectricalModel("feeder", "feeder/v0001", nodes, elements), drawn


def reading(
    layout: MeasurementLayout,
    channel_id: str,
    quantity: QuantityKind,
    value: float,
    *,
    start: int,
    end: int,
    arrival: int,
    sigma: float | None = None,
    covered: int | None = None,
    present: bool = True,
) -> TemporalReading:
    """A reading of ``channel_id`` over ``[start, end]``, observed at ``end``."""
    channel = layout.channels[layout.channel_ids.index(channel_id)]
    covered = end - start if covered is None else covered
    return TemporalReading(
        network_id=KEY.network_id,
        variant_id=layout.variant_id,
        variant_idx=KEY.variant_idx,
        trajectory_id=KEY.trajectory_id,
        sensor_id=channel.sensor_id,
        channel_id=channel_id,
        channel_kind=channel.kind,
        quantity_kind=quantity,
        unit=TEMPORAL_QUANTITY_UNITS[quantity],
        interval_start_s=start,
        interval_end_s=end,
        covered_duration_s=covered,
        is_partial=covered < end - start,
        obs_time_s=end,
        arrival_time_s=arrival,
        step_indices=(start // STEP_S,),
        value=float(value) if present else 0.0,
        sigma=SIGMA[CHANNEL_UNITS[channel.kind]] if sigma is None else sigma,
        present=present,
    )


def instants(
    traj: Trajectory,
    times: Sequence[int],
    *,
    delay: int,
    sensors: tuple[str, ...] = ("head_scada",),
    rng: np.random.Generator | None = None,
    step: int | None = None,
) -> list[TemporalReading]:
    """Instantaneous readings of the sensors' channels at ``times`` (of their step, or of
    ``step``), arriving ``delay`` later, with noise of :data:`SIGMA` when ``rng`` is given."""
    out = []
    for t in times:
        for i, c in enumerate(traj.layout.channels):
            if not c.sensor_id.startswith(sensors):
                continue
            noise = 0.0 if rng is None else SIGMA[c.unit] * rng.standard_normal()
            value = traj.clean[t // STEP_S if step is None else step, i] + noise
            out.append(reading(traj.layout, c.channel_id, INSTANT[c.kind], value,
                               start=t, end=t, arrival=t + delay))  # fmt: skip
    return out


def scada(traj: Trajectory, delay: int = SCADA_DELAY_S) -> list[TemporalReading]:
    return instants(traj, range(0, N_STEPS * STEP_S, STEP_S), delay=delay)


def ami(traj: Trajectory, meters: tuple[str, ...] = METERS) -> list[TemporalReading]:
    """Each meter's window averages, of the steps each window holds."""
    out, per = [], WINDOW_S // STEP_S
    for w in range(N_STEPS // per):
        start, end = w * WINDOW_S, (w + 1) * WINDOW_S
        for i, c in enumerate(traj.layout.channels):
            if c.sensor_id not in meters:
                continue
            x = traj.clean[w * per : (w + 1) * per, i]
            value = np.sqrt(np.mean(x**2)) if c.kind == "v_mag" else np.mean(x)
            out.append(reading(traj.layout, c.channel_id, WINDOWED[c.kind], float(value),
                               start=start, end=end, arrival=end + AMI_DELAY_S))  # fmt: skip
    return out


def frame(
    traj: Trajectory, k: int, readings: Sequence[TemporalReading], t: int | None = None
) -> CausalStepFrame:
    """Step ``k`` at ``t`` (default ``k * STEP_S``), holding every reading arrived by then."""
    t = k * STEP_S if t is None else t
    arrived = tuple(r for r in readings if r.arrival_time_s <= t)
    return CausalStepFrame(replace(KEY, step_idx=k), t, STEP_S, traj.network, traj.layout,
                           traj.layout.reference, arrived)  # fmt: skip


def stream_frames(traj: Trajectory, steps: Sequence[int] = range(N_STEPS)) -> list[CausalStepFrame]:
    readings = scada(traj) + ami(traj)
    return [frame(traj, k, readings) for k in steps]


def magnitude_error(
    model: ElectricalModel, v: NDArray[np.complex128], truth: NDArray[np.complex128]
) -> float:
    """Largest phase-to-neutral magnitude error, per unit of nominal."""
    pairs = phase_neutral_pairs(model)
    u, u_true = (np.abs(pair_voltages(x, pairs)) for x in (v, truth))
    return float((np.abs(u - u_true) / pair_nominal_v(model, pairs)).max())


def flat_error(traj: Trajectory, k: int) -> float:
    constraints = linear_constraints(traj.model, "source_phase_a")
    flat = constraints.to_complex(np.zeros(constraints.n_free_vars))
    return magnitude_error(traj.model, flat, traj.truth[k])


def voltages(estimate: TemporalStepEstimate) -> NDArray[np.complex128]:
    assert estimate.status == "ok", (estimate.query_time_s, estimate.failure_reason)
    assert estimate.v_est is not None
    return estimate.v_est


def training_priors() -> PseudoMeasurementModel:
    other = trajectory(phase=1.0)
    return fit_service_priors_from_samples((KEY.network_id, other.model, v) for v in other.truth)


def assert_identical(a: TemporalStepEstimate, b: TemporalStepEstimate) -> None:
    """Every field but the wall time, voltages bit for bit."""
    fields = ("key", "query_time_s", "status", "n_used_readings", "used_warm_start",
              "used_temporal_priors", "failure_reason")  # fmt: skip
    assert [getattr(a, f) for f in fields] == [getattr(b, f) for f in fields]
    np.testing.assert_array_equal(
        [a.max_reading_age_s, a.mean_reading_age_s], [b.max_reading_age_s, b.mean_reading_age_s]
    )
    assert (a.v_est is None) == (b.v_est is None)
    if a.v_est is not None and b.v_est is not None:
        assert a.v_est.tobytes() == b.v_est.tobytes()


@pytest.fixture(scope="module")
def traj() -> Trajectory:
    return trajectory()


# ---------------------------------------------------------------- assimilation


def test_energy_reads_as_its_window_average_and_never_beside_a_direct_average(
    traj: Trajectory,
) -> None:
    p_id, q_id = f"{METER}/p_service", f"{METER}/q_service"
    window = {"start": 0, "end": WINDOW_S, "arrival": WINDOW_S}
    wh = reading(traj.layout, p_id, "active_energy_wh", 250.0, sigma=2.5, **window)
    varh = reading(traj.layout, q_id, "reactive_energy_varh", 100.0, sigma=1.0, **window)
    cfg = RollingEstimatorConfig()
    _, obs, info = build_rolling_observation(frame(traj, 3, [wh, varh]), config=cfg)
    p, q = traj.index(p_id), traj.index(q_id)
    assert (obs.z[p], obs.z[q]) == (1000.0, 400.0)  # 250 Wh and 100 varh over 900 s
    age = WINDOW_S / 2  # an average stands for its window's midpoint
    assert obs.sigma[p] == pytest.approx(math.hypot(10.0, cfg.p_drift_w_per_s * age))
    assert obs.sigma[q] == pytest.approx(math.hypot(4.0, cfg.q_drift_var_per_s * age))
    assert (info.n_energy_converted, info.n_interval_readings, info.max_age_s) == (2, 0, age)
    direct = reading(traj.layout, p_id, "interval_avg_w", 990.0, **window)
    for readings in ([wh, direct], [direct, wh]):
        _, obs, info = build_rolling_observation(frame(traj, 3, readings), config=cfg)
        assert obs.z[p] == 990.0
        assert (info.n_energy_converted, info.n_interval_readings, info.n_readings) == (0, 1, 1)


def test_a_partial_window_averages_over_its_covered_time_with_a_scaled_sigma(
    traj: Trajectory,
) -> None:
    p_id = f"{METER}/p_service"
    partial = reading(traj.layout, p_id, "active_energy_wh", 100.0, sigma=1.0, start=0,
                      end=WINDOW_S, arrival=WINDOW_S, covered=600)  # fmt: skip
    assert partial.is_partial
    cfg = RollingEstimatorConfig(p_drift_w_per_s=0.0)
    _, obs, _ = build_rolling_observation(frame(traj, 3, [partial]), config=cfg)
    p = traj.index(p_id)
    assert obs.z[p] == 600.0
    assert obs.sigma[p] == pytest.approx(6.0 * cfg.partial_window_sigma_scale)


def test_a_delayed_reading_is_inflated_by_its_age_and_dropped_past_the_staleness_limit(
    traj: Trajectory,
) -> None:
    v_id, i_id = (traj.layout.channel_ids[k] for k in (0, 3))
    kept = reading(traj.layout, v_id, "instantaneous_v", 230.0, start=300, end=300, arrival=400)
    stale = reading(traj.layout, i_id, "instantaneous_i", 10.0, start=299, end=299, arrival=400)
    cfg = RollingEstimatorConfig(max_staleness_s=600)
    _, obs, info = build_rolling_observation(frame(traj, 3, [kept, stale]), config=cfg)
    assert obs.present.tolist() == [k == 0 for k in range(len(traj.layout.channels))]
    assert obs.sigma[0] == pytest.approx(math.hypot(0.5, cfg.v_drift_v_per_s * 600))
    assert (info.n_delayed_instantaneous, info.n_fresh_instantaneous, info.max_age_s) == (1, 0, 600)


def test_the_most_recent_reading_of_a_channel_wins(traj: Trajectory) -> None:
    v_id = traj.layout.channel_ids[0]
    older, newer = (
        reading(traj.layout, v_id, "instantaneous_v", value, start=t, end=t, arrival=t + 60)
        for value, t in ((231.0, 600), (229.0, 780))
    )
    late = replace(older, arrival_time_s=900)  # arrived last, observed first
    for readings in ([older, newer], [newer, late]):
        _, obs, _ = build_rolling_observation(
            frame(traj, 3, readings), config=RollingEstimatorConfig()
        )
        assert obs.z[0] == 229.0


def test_a_snapshot_reads_only_present_instantaneous_readings_of_the_query_time(
    traj: Trajectory,
) -> None:
    ids = traj.layout.channel_ids
    t = 900
    readings = [
        reading(traj.layout, ids[0], "instantaneous_v", 230.0, start=t, end=t, arrival=t),
        reading(traj.layout, ids[1], "instantaneous_v", 231.0, start=840, end=840, arrival=t),
        reading(traj.layout, f"{METER}/p_service", "interval_avg_w", 900.0, start=0, end=t,
                arrival=t),
        reading(traj.layout, ids[2], "instantaneous_v", 0.0, start=t, end=t, arrival=t,
                present=False),
    ]  # fmt: skip
    layout, obs, n_used = build_snapshot_observation(frame(traj, 3, readings))
    assert layout is traj.layout
    assert n_used == 1
    assert obs.present.tolist() == [k == 0 for k in range(len(ids))]
    assert (obs.z[0], obs.sigma[0]) == (230.0, 0.5)
    _, _, info = build_rolling_observation(
        frame(traj, 3, readings), config=RollingEstimatorConfig()
    )
    counts = (info.n_fresh_instantaneous, info.n_delayed_instantaneous, info.n_interval_readings)
    assert counts == (1, 1, 1)


def test_temporal_priors_carry_the_last_estimate_where_no_reading_does(traj: Trajectory) -> None:
    """The head alone at 1200 s, the truth of 900 s as memory: each service's P, Q and |U| of
    the memory, by the service meter's own operator, with a random-walk sigma over 300 s."""
    cfg = RollingEstimatorConfig()
    head = instants(traj, [1140], delay=0, step=4)
    memory = RollingMemory(900, traj.truth[3], traj.network)
    layout, obs, info = build_rolling_observation(
        frame(traj, 4, head), config=cfg, prev_state=memory
    )
    assert (info.n_temporal_priors, info.n_delayed_instantaneous) == (9, 9)
    assert info.used_warm_start
    priors = {c.channel_id: k for k, c in enumerate(layout.channels) if c.is_prior}
    assert len(priors) == 9
    sigma = {"p_service": math.hypot(300.0, 300.0), "q_service": math.hypot(150.0, 150.0),
             "v_mag": math.hypot(2.0, 1.5)}  # fmt: skip
    for c in traj.layout.channels:
        if c.sensor_id not in METERS:
            continue
        kind = {"p_service": "p_pseudo", "q_service": "q_pseudo"}.get(c.kind, "v_mag")
        k = priors[f"temporal:{c.sensor_id.partition('@')[2]}/{kind}"]
        assert obs.z[k] == pytest.approx(traj.clean[3, traj.index(c.channel_id)], rel=1e-12)
        assert obs.sigma[k] == pytest.approx(sigma[c.kind])
    unused = RollingEstimatorConfig(use_temporal_priors=False, use_warm_start=False)
    layout, _, info = build_rolling_observation(frame(traj, 4, head), config=unused,
                                                prev_state=memory)  # fmt: skip
    assert (layout, info.n_temporal_priors, info.used_warm_start) == (traj.layout, 0, False)


# ---------------------------------------------------------------- estimators


def test_rolling_estimation_recovers_steps_a_snapshot_cannot_see(traj: Trajectory) -> None:
    frames = stream_frames(traj)
    snapshot = CausalSnapshotEstimator().estimate_trajectory(frames)
    assert {e.status for e in snapshot} == {"no_measurements"}
    assert {e.n_used_readings for e in snapshot} == {0}
    priors = training_priors()
    with_priors = CausalSnapshotEstimator().estimate_trajectory(frames, priors=priors)
    assert {e.status for e in with_priors} == {"rank_deficient"}  # 6 priors, 11 unknowns
    rolling = CausalRollingEstimator().estimate_trajectory(frames)
    for k, e in enumerate(rolling):
        if e.query_time_s < FIRST_AMI_S:  # the delayed head alone
            assert e.status in ("no_measurements", "rank_deficient")
            continue
        error = magnitude_error(traj.model, voltages(e), traj.truth[k])
        assert error < 0.02
        assert error < 0.25 * flat_error(traj, k)
        assert e.n_used_readings == 18
        assert e.used_warm_start == (rolling[k - 1].status == "ok")  # the last step's memory
    first = rolling[FIRST_AMI_S // STEP_S + 1]
    assert (first.max_reading_age_s, first.mean_reading_age_s) == (750.0, 525.0)


def test_a_late_packet_is_used_only_once_it_has_arrived(traj: Trajectory) -> None:
    """Noisy readings of one state at 900, 1080 and 1200 s; one service voltage is read only
    by a packet observed at 900 s that arrives at 1200 s."""
    late_id = f"{METER}/v_mag/b1.2-b1.4"
    times = (900, 1080, 1200)
    rng = np.random.default_rng(7)
    stream = [
        r for r in instants(traj, times, delay=0, sensors=("head", "service"), rng=rng, step=3)
        if r.channel_id != late_id
    ]  # fmt: skip
    late = reading(traj.layout, late_id, "instantaneous_v", traj.clean[3, traj.index(late_id)]
                   + 0.5 * rng.standard_normal(), start=900, end=900, arrival=1200)  # fmt: skip

    def run(readings: list[TemporalReading]) -> list[TemporalStepEstimate]:
        frames = [frame(traj, 3 + k, readings, t) for k, t in enumerate(times)]
        assert all(late not in f.arrived_readings for f in frames[:2])
        return CausalRollingEstimator(DENSE).estimate_trajectory(frames)

    without, with_late = run(stream), run([*stream, late])
    for a, b in zip(without[:2], with_late[:2], strict=True):
        assert_identical(a, b)
    assert (without[2].n_used_readings, with_late[2].n_used_readings) == (17, 18)
    assert (without[2].max_reading_age_s, with_late[2].max_reading_age_s) == (0.0, 300.0)
    assert not np.array_equal(voltages(without[2]), voltages(with_late[2]))


@pytest.mark.parametrize("solver", ["dense", "sparse"])
def test_changing_later_frames_leaves_every_earlier_estimate_bit_for_bit(
    traj: Trajectory, solver: TemporalSolverKind
) -> None:
    other = trajectory(phase=2.0)
    steps = range(4, 10)
    frames = stream_frames(traj, steps)
    changed = frames[:4] + stream_frames(other, steps[4:])
    estimator = CausalRollingEstimator(RollingEstimatorConfig(solver=solver))
    first = estimator.estimate_trajectory(frames)
    second = estimator.estimate_trajectory(changed)
    for a, b in zip(first[:4], second[:4], strict=True):
        assert a.status == "ok"
        assert_identical(a, b)
    for a, b in zip(first[4:], second[4:], strict=True):
        assert not np.array_equal(voltages(a), voltages(b))


def test_a_failed_step_leaves_no_trace_on_the_next(traj: Trajectory) -> None:
    """An outage at 1800 s (no reading arrives) fails that step and keeps the 1500 s memory,
    so 2100 s is estimated exactly as if 1800 s had never been asked."""
    frames = stream_frames(traj, [4, 5, 7])
    outage = replace(stream_frames(traj, [6])[0], arrived_readings=())
    estimator = CausalRollingEstimator(DENSE)
    failed = estimator.estimate_trajectory([*frames[:2], outage])[2]
    assert failed.status == "rank_deficient"  # nine temporal priors, eleven unknowns
    assert failed.used_temporal_priors
    assert failed.v_est is None
    assert estimator.memory is not None
    assert estimator.memory.time_s == 1500
    after = estimator.estimate_step(frames[2])
    skipped = CausalRollingEstimator(DENSE).estimate_trajectory(frames)
    assert_identical(after, skipped[2])
    assert after.used_warm_start  # the 1500 s memory, 600 s old


def test_a_topology_change_drops_the_memory_without_breaking_either_step(
    traj: Trajectory,
) -> None:
    wide = trajectory(extended=True)
    assert wide.model.n_nodes == 12 != traj.model.n_nodes
    fresh = instants(wide, [1500], delay=0, sensors=("head", "service"), step=5)
    frames = stream_frames(traj, [4, 5, 6])
    frames[1] = frame(wide, 5, fresh)
    estimates = CausalRollingEstimator(DENSE).estimate_trajectory(frames)
    for (k, e), model in zip(enumerate(estimates), (traj, wide, traj), strict=True):
        assert magnitude_error(model.model, voltages(e), model.truth[4 + k]) < 0.02
    assert [(e.used_warm_start, e.used_temporal_priors) for e in estimates[1:]] == [
        (False, False)
    ] * 2


def test_old_memory_and_stale_readings_are_dropped(traj: Trajectory) -> None:
    frames = stream_frames(traj, [4, 5])
    young = CausalRollingEstimator(replace(DENSE, max_memory_age_s=300))
    old = CausalRollingEstimator(replace(DENSE, max_memory_age_s=299))
    assert young.estimate_trajectory(frames)[1].used_warm_start
    assert not old.estimate_trajectory(frames)[1].used_warm_start
    strict = CausalRollingEstimator(replace(DENSE, max_staleness_s=200))
    estimates = strict.estimate_trajectory(frames)  # SCADA 300 s old, AMI observed 300 s ago
    assert [(e.status, e.n_used_readings) for e in estimates] == [("no_measurements", 0)] * 2


def test_training_priors_fill_only_what_temporal_priors_leave(traj: Trajectory) -> None:
    """One meter goes dark after its first window: the temporal priors of its P, Q and |U|
    stand in for it, and the training priors are not stacked on them; without temporal priors,
    the training priors are."""
    readings = scada(traj) + ami(traj, METERS[:1] + METERS[2:]) + ami(traj, (METER,))[:3]
    frames = [frame(traj, k, readings) for k in (4, 7)]
    priors = training_priors()
    cfg = replace(DENSE, max_staleness_s=900)  # the dark window is stale by 2100 s
    plain = CausalRollingEstimator(cfg).estimate_trajectory(frames)
    with_priors = CausalRollingEstimator(cfg).estimate_trajectory(frames, priors=priors)
    assert plain[1].used_temporal_priors
    assert_identical(plain[1], with_priors[1])
    assert magnitude_error(traj.model, voltages(plain[1]), traj.truth[7]) < 0.02
    no_memory = replace(cfg, use_temporal_priors=False)
    alone = CausalRollingEstimator(no_memory).estimate_trajectory(frames)
    trained = CausalRollingEstimator(no_memory).estimate_trajectory(frames, priors=priors)
    assert not alone[1].used_temporal_priors
    assert not trained[1].used_temporal_priors
    assert not np.array_equal(voltages(alone[1]), voltages(trained[1]))


def test_dense_and_sparse_rolling_estimates_agree(traj: Trajectory) -> None:
    frames = stream_frames(traj, range(4, 10))
    dense, sparse = (
        CausalRollingEstimator(RollingEstimatorConfig(solver=s)).estimate_trajectory(frames)
        for s in ("dense", "sparse")
    )  # fmt: skip
    for k, (a, b) in enumerate(zip(dense, sparse, strict=True), start=4):
        assert magnitude_error(traj.model, voltages(a), voltages(b)) < 1e-5
        assert np.abs(voltages(a) - voltages(b)).max() < 0.1  # V: the weakly read angles
        assert magnitude_error(traj.model, voltages(a), traj.truth[k]) < 0.02


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("solver", "lsq"),
        ("max_staleness_s", -1),
        ("max_memory_age_s", -1),
        ("p_drift_w_per_s", -1.0),
        ("v_drift_v_per_s", math.inf),
        ("temporal_prior_q_sigma_var", 0.0),
        ("partial_window_sigma_scale", 0.5),
    ],
)
def test_an_invalid_config_is_refused(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        RollingEstimatorConfig(**{name: value})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="solver"):
        CausalSnapshotEstimator(solver="lsq")  # type: ignore[arg-type]


def test_frames_out_of_order_or_of_two_trajectories_are_refused(traj: Trajectory) -> None:
    a, b = stream_frames(traj, [4, 5])
    other = replace(b, key=replace(b.key, replicate=1))
    for estimator in (CausalSnapshotEstimator(), CausalRollingEstimator()):
        with pytest.raises(ValueError, match="increase"):
            estimator.estimate_trajectory([b, a])
        with pytest.raises(ValueError, match="two trajectories"):
            estimator.estimate_trajectory([a, other])
    rolling = CausalRollingEstimator()
    rolling.estimate_step(b)
    with pytest.raises(ValueError, match="not after"):
        rolling.estimate_step(a)
    rolling.estimate_step(replace(a, key=other.key))  # another trajectory starts afresh
    memory = RollingMemory(b.query_time_s, traj.truth[5], traj.network)
    with pytest.raises(ValueError, match="causality"):
        build_rolling_observation(b, config=RollingEstimatorConfig(), prev_state=memory)


def test_a_reading_foreign_to_the_layout_is_refused(traj: Trajectory) -> None:
    v_id = traj.layout.channel_ids[0]
    good = reading(traj.layout, v_id, "instantaneous_v", 230.0, start=0, end=0, arrival=0)
    for bad, match in (
        (replace(good, channel_id="nowhere/v_mag"), "not in the frame's layout"),
        (replace(good, quantity_kind="instantaneous_i", unit="A"), "cannot be read"),
        (replace(good, trajectory_id=1), "another trajectory"),
    ):
        broken = frame(traj, 0, [bad])
        with pytest.raises(ValueError, match=match):
            build_snapshot_observation(broken)
        with pytest.raises(ValueError, match=match):
            build_rolling_observation(broken, config=RollingEstimatorConfig())
