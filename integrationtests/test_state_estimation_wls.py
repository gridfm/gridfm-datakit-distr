"""The dense WLS estimator on a four-wire feeder solved by OpenDSS: a load and an exporting PV
unit on one service. Clean redundant readings give back the engine's voltages and currents; a
lost service meter leaves the state unobservable until priors or a redundant meter stand in;
the solver's iteration limit and an outage of every channel are reported, never estimated."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.operators import compile_operators
from gridfm_datakit_distr.measurements.placement import (
    build_measurement_layout,
    enumerate_service_points,
    select_feeder_heads,
)
from gridfm_datakit_distr.measurements.types import (
    MeasurementLayout,
    NetworkMeasurementData,
    ObservationSet,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.state_estimation.constraints import (
    constraint_residual,
    linear_constraints,
)
from gridfm_datakit_distr.state_estimation.priors import (
    augment_with_priors,
    fit_service_priors_from_samples,
)
from gridfm_datakit_distr.state_estimation.wls import WLSConfig, solve_wls_dense
from tests.circuits import write_circuit
from tests.test_measurement_dataset import every_terminal_current

NETWORK = "t/se_wls"
PV_KW = 6.0
"""The PV unit's output at the estimated state: 4 kW net export at its service."""
PV_FEEDER = {
    "master.dss": f"""\
Clear
New Circuit.se basekv=0.4 pu=1.0 phases=3 bus1=src.1.2.3 angle=0 MVAsc3=100 MVAsc1=100
New Reactor.grounding phases=1 bus1=src.4 bus2=src.0 R=0.5 X=0.2
New Linecode.lc4 nphases=4 units=km
~ rmatrix=(0.5 | 0.1 0.5 | 0.1 0.1 0.5 | 0.1 0.1 0.1 0.6)
~ xmatrix=(0.3 | 0.1 0.3 | 0.1 0.1 0.3 | 0.1 0.1 0.1 0.35)
~ cmatrix=(0 | 0 0 | 0 0 0 | 0 0 0 0)
New Line.l1 bus1=src.1.2.3.4 bus2=b1.1.2.3.4 phases=4 linecode=lc4 length=0.2 units=km
New Line.l2 bus1=b1.1.2.3.4 bus2=b2.1.2.3.4 phases=4 linecode=lc4 length=0.2 units=km
New Load.h1 bus1=b1.1.4 phases=1 kV=0.23 kW=3 kvar=1 model=1
New Load.h2 bus1=b2.2.4 phases=1 kV=0.23 kW=2 kvar=0.5 model=1
New Load.h3 bus1=b2.3.4 phases=1 kV=0.23 kW=1.5 kvar=0.3 model=1
New Generator.pv_h2 bus1=b2.2.4 phases=1 kV=0.23 kW={PV_KW} kvar=0 model=1 vminpu=0.6 vmaxpu=1.5
Set VoltageBases=[0.4]
CalcVoltageBases
"""
}
"""0.4 kV source, its neutral grounded through 0.5 + j0.2 ohm, two four-wire sections; a house
at b1, a house exporting through its PV unit and a third house at b2."""
SIGMA = {"V": 0.5, "A": 0.5, "W": 30.0, "var": 30.0}
LOST = "svc:b2.2->b2.4"
"""The service whose meter drops out: the exporting one."""


@dataclass(frozen=True)
class Solved:
    model: ElectricalModel
    v: NDArray[np.complex128]
    """The engine's node voltages (V), turned so the phase-a source terminal sits at angle 0,
    as an unsynchronized estimate references them."""
    currents: dict[str, NDArray[np.complex128]]
    """Per line, ``CktElement.Currents()`` turned the same way (A)."""
    train: list[NDArray[np.complex128]]
    """Node voltages (V) at other PV outputs, to fit the priors on."""


@pytest.fixture(scope="module")
def feeder(tmp_path_factory: pytest.TempPathFactory) -> Solved:
    from gridfm_datakit_distr.engine.context import complex_from_interleaved
    from gridfm_datakit_distr.networks.prepare import prepare_network

    root: Path = tmp_path_factory.mktemp("se_wls")
    write_circuit(root / "src", PV_FEEDER)
    prepared = prepare_network(Network(id=NETWORK, source="src", master="master.dss"), root=root)
    ctx, model = prepared.ctx, prepared.model
    positions = ctx.ynode_positions(n.opendss_node for n in model.nodes)
    (ref,) = [n.idx for n in model.nodes if n.is_source and n.conductor == "a"]

    def solved(pv_kw: float) -> tuple[NDArray[np.complex128], complex]:
        ctx.command(f"Edit Generator.pv_h2 kW={pv_kw}")
        assert ctx.solve().converged
        v = ctx.ynode_voltages()[positions]
        turn = complex(abs(v[ref]) / v[ref])
        return np.asarray(v * turn), turn

    train = [solved(kw)[0] for kw in (3.0, 5.0, 9.0)]
    v, turn = solved(PV_KW)
    currents = {}
    for e in model.pd_elements():
        if e.element_class == "line":
            ctx.activate_element(e.name)
            currents[e.name] = complex_from_interleaved(ctx.api.CktElement.Currents()) * turn
    return Solved(model, v, currents, train)


def layout_of(model: ElectricalModel, head_channels: tuple[str, ...]) -> MeasurementLayout:
    heads, _ = select_feeder_heads(model)
    services, _ = enumerate_service_points(model)
    return build_measurement_layout(
        model, heads=heads, services=services, head_channels=head_channels
    )


def observe(
    model: ElectricalModel,
    layout: MeasurementLayout,
    v: NDArray[np.complex128],
    keep: NDArray[np.bool_] | None = None,
) -> ObservationSet:
    """The clean readings of ``layout`` at ``v``, the channels of ``keep`` present."""
    z = compile_operators(model, layout).evaluate(v)
    sigma = np.array([SIGMA[c.unit] for c in layout.channels])
    present = np.ones(z.size, dtype=np.bool_) if keep is None else keep
    zeroed = np.where(present, z, 0.0)
    return ObservationSet(layout.digest(), layout.channel_ids, zeroed, sigma, present, present)


FULL_HEAD = ("v_mag", "i_mag", "p_terminal", "q_terminal")


def test_clean_redundant_readings_give_back_the_engine_state(feeder: Solved) -> None:
    model = feeder.model
    layout = layout_of(model, FULL_HEAD)
    obs = observe(model, layout, feeder.v)
    assert obs.z[layout.channel_ids.index(f"service_meter@{LOST}/p_service")] < -3000.0  # export
    result = solve_wls_dense(model, layout, obs)
    assert result.status == "ok", result.failure_reason
    assert result.v_est is not None
    report = result.observability_solution
    assert report is not None
    assert len(layout.channels) > report.rank == report.n_free_vars  # redundant
    np.testing.assert_array_less(np.abs(result.v_est - feeder.v) / model.base_v(), 1e-6)
    currents = every_terminal_current(model)
    h = compile_operators(model, currents).evaluate(result.v_est)
    estimated = h[0::2] + 1j * h[1::2]
    start = 0
    for sensor in currents.sensors:  # the lines: no transformer on this feeder
        engine = feeder.currents[sensor.location_id]
        np.testing.assert_allclose(estimated[start : start + engine.size], engine, atol=1e-6)
        start += engine.size
    assert start == estimated.size
    assert result.weighted_residual_norm < 1e-6
    # the constraint residual, apart from the voltage error: the estimate is feasible
    constraints = linear_constraints(model, "source_phase_a")
    assert constraint_residual(constraints, result.v_est).max_current_residual_a < 1e-10
    assert result.max_constraint_residual_a < 1e-10
    # and the estimator-safe input gives the same estimate
    safe = solve_wls_dense(NetworkMeasurementData.from_model(model), layout, obs)
    assert safe.v_est is not None
    np.testing.assert_array_equal(safe.v_est, result.v_est)


def test_a_lost_service_meter_and_what_restores_the_state(feeder: Solved) -> None:
    """A head reading voltages only: without the exporting service's meter, 9 readings for 11
    free variables. Its priors, fitted on other PV outputs, or a head that also reads its
    currents and power restore full rank."""
    model = feeder.model
    bare = layout_of(model, ("v_mag",))
    lost = np.array([c.sensor_id == f"service_meter@{LOST}" for c in bare.channels])
    assert lost.sum() == 3
    complete = solve_wls_dense(model, bare, observe(model, bare, feeder.v))
    assert complete.status == "ok", complete.failure_reason
    obs = observe(model, bare, feeder.v, keep=~lost)
    physical = solve_wls_dense(model, bare, obs)
    assert physical.status == "rank_deficient"
    assert physical.v_est is None
    start = physical.observability_start
    assert start is not None
    assert start.rank == start.n_present_total == 9 < start.n_free_vars == 11

    priors = fit_service_priors_from_samples([(model.network_id, model, v) for v in feeder.train])
    services, _ = enumerate_service_points(model)
    augmented = augment_with_priors(bare, obs, services, priors, network_id=model.network_id)
    assert augmented.n_added_services == 1
    with_priors = solve_wls_dense(model, augmented.layout, augmented.observation)
    assert with_priors.status == "ok", with_priors.failure_reason
    report = with_priors.observability_solution
    assert report is not None
    assert report.rank_physical == 9 < report.rank_with_priors == report.n_free_vars

    head = layout_of(model, FULL_HEAD)
    keep = np.array([c.sensor_id != f"service_meter@{LOST}" for c in head.channels])
    redundant = solve_wls_dense(model, head, observe(model, head, feeder.v, keep=keep))
    assert redundant.status == "ok", redundant.failure_reason
    assert redundant.v_est is not None
    np.testing.assert_array_less(np.abs(redundant.v_est - feeder.v) / model.base_v(), 1e-6)


def test_an_iteration_limit_and_a_full_outage_are_reported(feeder: Solved) -> None:
    model = feeder.model
    layout = layout_of(model, FULL_HEAD)
    obs = observe(model, layout, feeder.v)
    limited = solve_wls_dense(model, layout, obs, config=WLSConfig(max_nfev=2))
    assert limited.status == "not_converged"
    assert limited.v_est is None
    assert limited.nfev == 2
    none = np.zeros(len(layout.channels), dtype=np.bool_)
    outage = solve_wls_dense(model, layout, observe(model, layout, feeder.v, keep=none))
    assert outage.status == "no_measurements"
    assert outage.v_est is None
