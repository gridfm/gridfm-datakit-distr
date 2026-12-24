"""Volt-var (``pv.reactive.mode: volt_var``) and volt-watt (``pv.volt_watt``) of the PV units."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import (
    PV,
    GenerationConfig,
    PowerFactorReactive,
    VoltVarReactive,
    VoltWatt,
)
from gridfm_datakit_distr.config.value_spec import Fixed
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.scenarios import der
from gridfm_datakit_distr.scenarios.der import (
    DROOP_TOL,
    InverterControl,
    PVDraw,
    PVOutputs,
    PVUnit,
)
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner
from gridfm_datakit_distr.validate.closed_loop import closed_loop, droop_check, stored_pv
from tests.circuits import OPF_DEVICES, OPF_FEEDER, write_circuit
from tests.test_pv_trip import catalog, config, runner

VV = {"mode": "volt_var"}
S_RATED = 11e3
Q_MAX = 0.44 * S_RATED


def controlled(pv: dict[str, Any], **sections: Any) -> GenerationConfig:
    """Three 30 kWp units on the four-wire feeder (test_pv_trip's), clear sky, no trip."""
    return config(pv={"trip": None, "kwp": 30.0, "cloudiness": 0.0, **pv}, **sections)


def sunny(o: ScenarioOutcome) -> bool:
    """Every unit (33 kVA) well above the reactive threshold (5 %)."""
    return o.pv_p_avail_w is not None and float(o.pv_p_avail_w.min()) > 3.3e3


def start(o: ScenarioOutcome, r: VariantRunner) -> PVDraw:
    """The uncontrolled start of a scenario's units (volt-var: q = 0)."""
    assert o.pv_p_avail_w is not None
    assert r.pv is not None
    p = np.minimum(o.pv_p_avail_w, r.pv.rated)
    return PVDraw(o.pv_p_avail_w, p, np.zeros(p.size))


def label(o: ScenarioOutcome) -> PVDraw:
    assert o.pv_p_avail_w is not None
    assert o.pv_p_w is not None
    assert o.pv_q_var is not None
    return PVDraw(o.pv_p_avail_w, o.pv_p_w, o.pv_q_var)


# ------------------------------------------------------------------------------ config


def test_volt_var_defaults_are_ieee_1547_category_b() -> None:
    pv = PV.model_validate({"reactive": VV})
    assert isinstance(pv.reactive, VoltVarReactive)
    assert (pv.reactive.v1_pu, pv.reactive.v2_pu, pv.reactive.v3_pu, pv.reactive.v4_pu) == (
        0.92, 0.98, 1.02, 1.08,
    )  # fmt: skip
    assert pv.power_factor == Fixed(1.0)  # q is the curve's, no power factor drawn
    assert pv.voltage_control
    assert PV.model_validate(pv.model_dump(mode="json")) == pv
    assert PV.model_validate({"reactive": {**VV, "v2_pu": 1.0, "v3_pu": 1.0}})  # no deadband


@pytest.mark.parametrize(
    ("curve", "match"),
    [
        ({"v1_pu": 0.98}, r"need v1_pu < v2_pu <= v3_pu < v4_pu"),
        ({"v3_pu": 0.97}, r"need v1_pu < v2_pu <= v3_pu < v4_pu"),
        ({"v4_pu": 1.02}, r"need v1_pu < v2_pu <= v3_pu < v4_pu"),
        ({"v1_pu": 0.0}, "greater than 0"),
        ({"power_factor": 0.9}, "Extra inputs are not permitted"),
    ],
)
def test_volt_var_breakpoints_are_ordered(curve: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        PV.model_validate({"reactive": {**VV, **curve}})


def test_volt_watt_is_off_when_null_and_on_with_defaults_when_given() -> None:
    off = PV()
    assert off.volt_watt is None
    assert isinstance(off.reactive, PowerFactorReactive)
    assert not off.voltage_control
    assert off.model_dump(mode="json")["volt_watt"] is None
    on = PV.model_validate({"volt_watt": {}})
    assert on.volt_watt == VoltWatt(v1_pu=1.06, v2_pu=1.10, p_min_pu=0.0)
    assert on.voltage_control
    assert PV.model_validate(on.model_dump(mode="json")) == on


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"v1_pu": 1.10}, "v1_pu must be below v2_pu, got 1.1 and 1.1"),
        ({"p_min_pu": 1.0}, "less than 1"),
        ({"p_min_pu": -0.1}, "greater than or equal to 0"),
        ({"mode": "volt_watt"}, "Extra inputs are not permitted"),
    ],
)
def test_volt_watt_settings_are_checked(settings: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        VoltWatt.model_validate(settings)


@pytest.mark.parametrize(
    ("pv", "match"),
    [
        ({"reactive": VV}, r"pv\.reactive\.mode volt_var and opf cannot both be set"),
        ({"volt_watt": {}}, r"pv\.volt_watt and opf cannot both be set"),
    ],
)
def test_voltage_controls_and_opf_labels_are_refused_together(
    pv: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        controlled(pv, opf={})
    assert controlled({"reactive": {"mode": "uniform"}}, opf={}).opf is not None


# ------------------------------------------------------------------------------ curves


@pytest.fixture(scope="module")
def feeder(tmp_path_factory: pytest.TempPathFactory) -> ElectricalModel:
    """OPF_FEEDER: PV units pv_h2 (phase b) and pv_h3 (phase c), each to the neutral."""
    root = tmp_path_factory.mktemp("feeder")
    write_circuit(root / "src" / "f", OPF_FEEDER)
    return prepare_network(Network(id="f", source="src", master="f/master.dss"), root=root).model


def control(
    model: ElectricalModel, spec: PV, names: tuple[str, ...] = ("h2", "h3")
) -> InverterControl:
    pf = spec.power_factor
    assert isinstance(pf, Fixed)
    units = [
        PVUnit(f"Generator.pv_{h}", f"Load.{h}", 10.0, S_RATED, pf.value, 0.44, 0.05) for h in names
    ]
    return InverterControl(model, PVOutputs(units, spec))


ANGLE = {"a": 0.0, "b": -2 * np.pi / 3, "c": 2 * np.pi / 3}


def at(model: ElectricalModel, x: float | dict[str, float]) -> NDArray[np.complex128]:
    """Node voltages with each phase ``x`` pu of its nominal to a neutral at 0 V (``x`` per
    phase conductor if a mapping)."""
    pu = x if isinstance(x, dict) else dict.fromkeys(ANGLE, x)
    phases = [(n.conductor, n.nominal_v_ln) for n in model.nodes]
    return np.array([0.0 if c == "n" else pu[c] * ln * np.exp(1j * ANGLE[c]) for c, ln in phases])


def first(
    c: InverterControl, model: ElectricalModel, x: float, p_avail: float
) -> tuple[float, float]:
    """``(p, q)`` of the curves of the first unit at ``x`` pu and available power ``p_avail``."""
    n = len(c.outputs.units)
    p, q = c.targets(at(model, x), PVDraw(np.full(n, p_avail), np.zeros(n), np.zeros(n)))
    return float(p[0]), float(q[0])


def test_volt_var_deadband_slopes_and_saturation(feeder: ElectricalModel) -> None:
    c = control(feeder, PV.model_validate({"reactive": VV}))
    assert c.measured_pu(at(feeder, 1.037)) == pytest.approx([1.037, 1.037], abs=1e-12)
    half = S_RATED / 2  # well inside the circle: q is the curve's
    expected = {0.85: Q_MAX, 0.92: Q_MAX, 0.95: Q_MAX / 2, 0.98: 0.0, 1.0: 0.0, 1.02: 0.0,
                1.035: -Q_MAX / 4, 1.05: -Q_MAX / 2, 1.08: -Q_MAX, 1.2: -Q_MAX}  # fmt: skip
    for x, q in expected.items():
        assert first(c, feeder, x, half) == pytest.approx((half, q), abs=1e-6), x


def test_volt_var_keeps_active_power_and_clips_to_the_circle(feeder: ElectricalModel) -> None:
    """Active power priority: q never exceeds sqrt(s² - p²), p is never cut for q."""
    c = control(feeder, PV.model_validate({"reactive": VV}))
    p_high = 0.95 * S_RATED
    room = math.sqrt(S_RATED**2 - p_high**2)  # 0.31 s < q_max
    assert first(c, feeder, 1.10, p_high) == pytest.approx((p_high, -room))
    assert first(c, feeder, 0.90, p_high) == pytest.approx((p_high, room))
    assert first(c, feeder, 1.05, p_high) == pytest.approx((p_high, -Q_MAX / 2))  # inside
    assert first(c, feeder, 1.10, 1.2 * S_RATED) == pytest.approx((S_RATED, 0.0))  # clipped


def test_no_reactive_power_below_the_threshold_nor_at_night(feeder: ElectricalModel) -> None:
    c = control(feeder, PV.model_validate({"reactive": VV}))
    below, at_threshold = 0.04 * S_RATED, 0.05 * S_RATED
    assert first(c, feeder, 1.10, below) == (pytest.approx(below), 0.0)
    assert first(c, feeder, 1.10, at_threshold) == pytest.approx((at_threshold, -Q_MAX))
    assert first(c, feeder, 0.90, 0.0) == (0.0, 0.0)


def test_volt_watt_caps_active_power_at_a_falling_ceiling(feeder: ElectricalModel) -> None:
    """``p = min(p_avail, s_rated · (1 - (1 - p_min) · clip((v - v1) / (v2 - v1), 0, 1)))``; the
    reactive mode's q follows the curtailed p."""
    spec = PV.model_validate({"volt_watt": {"p_min_pu": 0.2}})
    c = control(feeder, spec)
    assert first(c, feeder, 1.05, 9e3) == pytest.approx((9e3, 0.0))
    assert first(c, feeder, 1.06, 9e3) == pytest.approx((9e3, 0.0))
    assert first(c, feeder, 1.08, 9e3) == pytest.approx((0.6 * S_RATED, 0.0))
    assert first(c, feeder, 1.08, 5e3) == pytest.approx((5e3, 0.0))  # below the ceiling
    assert first(c, feeder, 1.15, 9e3) == pytest.approx((0.2 * S_RATED, 0.0))
    pf = control(feeder, PV.model_validate({"volt_watt": {"p_min_pu": 0.2},
                                            "reactive": {"power_factor": 0.9}}))  # fmt: skip
    p = 0.6 * S_RATED
    assert first(pf, feeder, 1.08, 9e3) == pytest.approx((p, -p * math.tan(math.acos(0.9))))


def test_curtailment_frees_the_circle_for_volt_var(feeder: ElectricalModel) -> None:
    """At full output the circle leaves no q; volt-watt's cut gives volt-var its q_max back."""
    vv = control(feeder, PV.model_validate({"reactive": VV}))
    both = control(feeder, PV.model_validate({"reactive": VV, "volt_watt": {}}))
    assert first(vv, feeder, 1.09, S_RATED) == pytest.approx((S_RATED, 0.0))
    assert first(both, feeder, 1.09, S_RATED) == pytest.approx((0.25 * S_RATED, -Q_MAX))


def test_a_ramp_ceiling_composes_with_the_curves_in_order(feeder: ElectricalModel) -> None:
    """QSTS command order: available power, rating, volt-watt's ceiling, the return ramp, then
    the reactive mode at that active power, then the trip; ``active`` names the bound that set
    ``p`` (the first of equal ones)."""
    both = control(feeder, PV.model_validate({"reactive": VV, "volt_watt": {}}))
    n = 2
    drawn = PVDraw(np.full(n, 0.9 * S_RATED), np.zeros(n), np.zeros(n))
    v = at(feeder, 1.09)  # volt-watt ceiling 0.25 s, volt-var at -q_max
    ramp = np.array([0.1 * S_RATED, np.inf])
    p, q = both.targets(v, drawn, None, ramp)
    assert p == pytest.approx([0.1 * S_RATED, 0.25 * S_RATED])
    assert q == pytest.approx([-Q_MAX, -Q_MAX])
    _, limit = both.active(both.measured_pu(v), drawn, ramp)
    assert [der.LIMITS[i] for i in limit] == ["ramp", "volt_watt"]
    _, limit = both.active(both.measured_pu(at(feeder, 1.0)), drawn, None)
    assert [der.LIMITS[i] for i in limit] == ["available", "available"]
    full = PVDraw(np.full(n, 2 * S_RATED), np.zeros(n), np.zeros(n))
    _, limit = both.active(both.measured_pu(at(feeder, 1.0)), full, np.full(n, S_RATED))
    assert [der.LIMITS[i] for i in limit] == ["rating", "rating"]  # tie: the rating first
    pf = control(feeder, PV.model_validate({"reactive": {"power_factor": 0.9}}))
    p, q = pf.targets(at(feeder, 1.0), drawn, np.array([False, True]), ramp)
    assert p == pytest.approx([0.1 * S_RATED, 0.0])
    assert q == pytest.approx([-0.1 * S_RATED * math.tan(math.acos(0.9)), 0.0])  # q follows p


def test_a_unit_measures_the_mean_of_its_terminal_branches(tmp_path: Path) -> None:
    """Wye: each phase to the neutral (not phase to phase, unlike the trip); delta: phase to
    phase per unit of √3 times the line-to-neutral nominal."""
    write_circuit(tmp_path / "src" / "d", OPF_DEVICES)
    model = prepare_network(
        Network(id="d", source="src", master="d/master.dss"), root=tmp_path
    ).model
    c = control(model, PV.model_validate({"reactive": VV}), ("wye3", "delta3", "house"))
    pu = {"a": 1.0, "b": 1.1, "c": 1.25}
    v = at(model, pu)
    va, vb, vc = (pu[k] * np.exp(1j * ANGLE[k]) for k in "abc")
    delta = (abs(va - vb) + abs(vb - vc) + abs(vc - va)) / (3 * math.sqrt(3))
    assert c.measured_pu(v) == pytest.approx([(1.0 + 1.1 + 1.25) / 3, delta, 1.25], abs=1e-12)


# --------------------------------------------------------------------- the power flow


def test_overvoltage_absorbs_reactive_power_and_curtails(tmp_path: Path) -> None:
    """Same draws with and without the controls: every label is on its curves, absorbs above
    the deadband, curtails above v1 of volt-watt and keeps the available power; the highest
    voltage falls."""
    scenarios = {"source_voltage_pu": 1.04, "n_scenarios_per_variant": 16}
    off = runner(tmp_path / "off", controlled({}, scenarios=scenarios))
    on = runner(tmp_path / "on", controlled({"reactive": VV, "volt_watt": {}}, scenarios=scenarios))
    assert off.control is None
    assert on.control is not None
    assert on.pv is not None
    n_sunny = curtailed = 0
    for s in range(16):
        a, b = off.run(s), on.run(s)
        assert a.pf_status == b.pf_status == "converged", b.message
        assert a.v is not None
        assert b.v is not None
        assert np.array_equal(a.pv_p_avail_w, b.pv_p_avail_w)  # type: ignore[arg-type]
        assert on.control.residual(b.v, label(b), start(b, on)).max() <= DROOP_TOL
        assert b.pv_p_avail_w is not None
        if not b.pv_p_avail_w.any():
            assert b.droop_iterations == 0  # night: nothing to control
        if not sunny(b):
            continue
        n_sunny += 1
        v_off, v_on = on.control.measured_pu(a.v), on.control.measured_pu(b.v)
        assert v_on.max() < v_off.max() - 0.01
        assert b.pv_q_var is not None
        assert b.pv_p_w is not None
        assert np.all(b.pv_q_var[v_on > 1.021] < 0)  # absorbing above the deadband
        assert np.all(b.pv_p_w <= a.pv_p_w)  # type: ignore[operator]
        assert np.all(b.pv_p_w**2 + b.pv_q_var**2 <= on.pv.rated**2 * (1 + 1e-12))
        curtailed += int(np.sum(b.pv_p_w < a.pv_p_w - 1.0))  # type: ignore[operator]
    assert n_sunny >= 4
    assert curtailed > 0


def test_undervoltage_injects_reactive_power(tmp_path: Path) -> None:
    scenarios = {"source_voltage_pu": 0.92, "n_scenarios_per_variant": 16}
    off = runner(tmp_path / "off", controlled({}, scenarios=scenarios))
    on = runner(tmp_path / "on", controlled({"reactive": VV}, scenarios=scenarios))
    assert on.control is not None
    injected = 0
    for s in range(16):
        a, b = off.run(s), on.run(s)
        assert b.pf_status == "converged", b.message
        assert a.v is not None
        assert b.v is not None
        assert b.pv_q_var is not None
        assert on.control.residual(b.v, label(b), start(b, on)).max() <= DROOP_TOL
        v_on = on.control.measured_pu(b.v)
        assert np.all(b.pv_q_var[v_on < 0.979] >= 0)
        if sunny(b):
            assert np.all(b.pv_q_var[v_on < 0.979] > 0)
            assert on.control.measured_pu(b.v).min() > on.control.measured_pu(a.v).min()
            injected += 1
    assert injected >= 4


def test_trip_and_controls_together(tmp_path: Path) -> None:
    """A unit beyond OV at the settled controls trips, stays at zero, and the others settle
    again: every label has its units in service on their curves and within the thresholds."""
    pv = {"reactive": VV, "volt_watt": {}, "trip": {"ov_pu": 1.075, "uv_pu": 0.7}}
    r = runner(tmp_path, controlled(pv, scenarios={"source_voltage_pu": 1.04,
                                                   "n_scenarios_per_variant": 16}))  # fmt: skip
    assert r.trip is not None
    assert r.control is not None
    partial = 0
    for s in range(16):
        o = r.run(s)
        assert o.pf_status == "converged", o.message
        assert o.v is not None
        assert o.pv_tripped is not None
        assert o.pv_p_w is not None
        assert o.pv_q_var is not None
        assert np.all(o.pv_p_w[o.pv_tripped] == 0)
        assert np.all(o.pv_q_var[o.pv_tripped] == 0)
        assert not (r.trip.beyond(o.v) & ~o.pv_tripped).any()
        assert r.control.residual(o.v, label(o), start(o, r), o.pv_tripped).max() <= DROOP_TOL
        partial += int(0 < o.pv_tripped.sum() < o.pv_tripped.size)
    assert partial >= 2


def test_steep_curves_need_and_get_damping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Undamped (ω held at 1) the loop oscillates and is reported ``not_converged``; damped it
    settles. Volt-watt's ramp over 0.005 pu is 8 times the default's slope."""
    pv = {"volt_watt": {"v1_pu": 1.06, "v2_pu": 1.065}}
    r = runner(tmp_path, controlled(pv, scenarios={"source_voltage_pu": 1.04}))
    assert r.control is not None
    damped = [r.run(s) for s in range(8)]
    stiff = [s for s, o in enumerate(damped) if o.droop_iterations > 1]
    assert stiff
    for o in damped:
        assert o.pf_status == "converged", o.message
        assert o.v is not None
        assert r.control.residual(o.v, label(o), start(o, r)).max() <= DROOP_TOL
    step = der.DroopLoop.step

    def undamped(self: der.DroopLoop, *args: Any) -> PVDraw | None:
        self._last = None  # no residual to compare with: ω stays 1
        return step(self, *args)

    monkeypatch.setattr(der.DroopLoop, "step", undamped)
    monkeypatch.setattr(der, "MAX_DROOP_ITER", 60)
    for s in stiff:
        u = r.run(s)
        assert u.pf_status == "not_converged"
        assert u.message is not None
        assert "not settled in 60 steps" in u.message


def test_a_loop_that_does_not_settle_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past MAX_DROOP_ITER: not_converged with the reason, no voltages, the state kept."""
    monkeypatch.setattr(der, "MAX_DROOP_ITER", 1)
    r = runner(tmp_path, controlled({"volt_watt": {}}, scenarios={"source_voltage_pu": 1.04}))
    failed = [o for o in (r.run(s) for s in range(8)) if o.pf_status != "converged"]
    assert failed
    for o in failed:
        assert o.pf_status == "not_converged"
        assert o.message is not None
        assert o.message.startswith("volt-var/volt-watt not settled in 1 steps")
        assert o.v is None
        assert o.state_id is not None
        assert o.droop_iterations == 1


def test_unreachable_curves_change_nothing(tmp_path: Path) -> None:
    """Enabled but never off their flat parts: every outcome bit-equal to the run without."""
    scenarios = {"source_voltage_pu": 1.04}
    off = runner(tmp_path / "off", controlled({}, scenarios=scenarios))
    wide = {"reactive": {**VV, "v1_pu": 0.1, "v2_pu": 0.2, "v3_pu": 5.0, "v4_pu": 6.0},
            "volt_watt": {"v1_pu": 5.0, "v2_pu": 6.0}}  # fmt: skip
    on = runner(tmp_path / "on", controlled(wide, scenarios=scenarios))
    for s in range(8):
        a, b = off.run(s), on.run(s)
        assert a.pf_status == b.pf_status == "converged"
        assert b.droop_iterations == 0
        for field in ("v", "pv_p_w", "pv_q_var", "pv_p_avail_w"):
            assert np.array_equal(getattr(a, field), getattr(b, field)), field


def test_the_controls_are_deterministic_and_order_free(tmp_path: Path) -> None:
    cfg = controlled({"reactive": VV, "volt_watt": {}}, scenarios={"source_voltage_pu": 1.04})
    a = [runner(tmp_path / "a", cfg).run(s) for s in range(8)]
    rb = runner(tmp_path / "b", cfg)
    b = {s: rb.run(s) for s in reversed(range(8))}
    assert any(o.droop_iterations > 0 for o in a)
    for s, o in enumerate(a):
        for field in ("v", "pv_p_w", "pv_q_var"):
            assert np.array_equal(getattr(o, field), getattr(b[s], field)), field


# ----------------------------------------------------------------- engine-free, stored


@pytest.mark.parametrize(
    "pv",
    [
        {"reactive": VV, "volt_watt": {}},
        {"reactive": {"mode": "uniform"}, "volt_watt": {"p_min_pu": 0.1}},
        {"reactive": VV, "volt_watt": {}, "trip": {"ov_pu": 1.075, "uv_pu": 0.7}},
    ],
    ids=["volt_var+volt_watt", "uniform+volt_watt", "with_trip"],
)
def test_the_stored_labels_are_on_their_curves_engine_free(
    tmp_path: Path, pv: dict[str, Any]
) -> None:
    """From the tables alone: the power flow reproduces the stored voltages, the stored setpoints
    are on their curves at them, and solving the controls again from the uncontrolled start
    lands on the stored setpoints."""
    cfg = controlled(
        pv,
        networks={"include": ["t/lv"]},
        scenarios={"n_scenarios_per_variant": 24,
                   "source_voltage_pu": {"distribution": "uniform", "low": 1.0, "high": 1.06}},
        settings={"seed": 3, "num_processes": 1},
    )  # fmt: skip
    out = tmp_path / "ds"
    generate(cfg, out, catalog=catalog(tmp_path / "cat"), root=tmp_path / "cat")
    reader = DatasetReader(out)
    ids = [r["scenario_id"] for r in reader.meta.to_pylist()]
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    checked = 0
    for sc in reader.scenarios(ids):
        assert closed_loop(sc).max_dv_pu < 1e-6
        d = droop_check(reader, sc)
        assert d.residual < 1e-5
        assert d.max_dv_pu < 1e-6
        assert d.max_dpq < 1e-5
        checked += d.steps > 0
    assert checked >= 5  # of 24: the rest at night or within the flat parts
    rows = pq.read_table(out / "scenarios" / "der").to_pydict()
    p, avail, rated = (np.array(rows[c]) for c in ("p_w", "p_avail_w", "s_rated_va"))
    assert np.all(p <= np.minimum(avail, rated) * (1 + 1e-6))
    assert np.any(p < np.minimum(avail, rated) * (1 - 1e-3))  # curtailed, available kept
    if "trip" in pv:
        assert any(rows["tripped"])


def test_a_dataset_without_controls_has_no_curves(tmp_path: Path) -> None:
    cfg = controlled({}, networks={"include": ["t/lv"]},
                     settings={"seed": 3, "num_processes": 1})  # fmt: skip
    out = tmp_path / "ds"
    generate(cfg, out, catalog=catalog(tmp_path / "cat"), root=tmp_path / "cat")
    reader = DatasetReader(out)
    sc = next(reader.scenarios([reader.meta.to_pylist()[0]["scenario_id"]]))
    with pytest.raises(ValueError, match="neither volt-var nor volt-watt"):
        stored_pv(reader, sc)


# --------------------------------------------------------------------------- Bug 3 regression


def test_droop_loop_min_omega_terminates() -> None:
    """Bug 3: an oscillating residual drives omega below MIN_OMEGA and raises
    DroopNotConverged instead of spinning on no-op solves."""
    from gridfm_datakit_distr.scenarios.der import MIN_OMEGA, DroopLoop, DroopNotConverged

    class _OscillatingControl:
        """Targets that alternate sign each call: the setpoints can never catch up, the
        residual turns against the last one every step, and omega halves without bound."""

        outputs = type("O", (), {"rated": np.array([1e3])})()

        def __init__(self) -> None:
            self.calls = 0

        def targets(self, v, drawn, tripped=None, p_ceiling_w=None):
            self.calls += 1
            sign = 1.0 if self.calls % 2 == 0 else -1.0
            return sign * 1e3 * np.ones(1), np.zeros(1)

    drawn = PVDraw(p_avail_w=np.array([1e3]), p_w=np.array([500.0]), q_var=np.array([0.0]))
    loop = DroopLoop(_OscillatingControl(), drawn)
    v = np.zeros(1, dtype=np.complex128)

    def run_steps() -> None:
        current = drawn
        for _ in range(200):
            moved = loop.step(v, current)
            if moved is None:
                return
            current = moved
        pytest.fail("loop did not terminate within 200 steps")

    with pytest.raises(DroopNotConverged, match="damping below"):
        run_steps()
    assert loop.omega < MIN_OMEGA


def test_droop_loop_carries_iterations_across_resets() -> None:
    """Bug 3: a new DroopLoop inherits the accumulated iteration count, so the global
    MAX_DROOP_ITER cap holds across trip-triggered resets."""
    from gridfm_datakit_distr.scenarios.der import (
        MAX_DROOP_ITER,
        DroopLoop,
        DroopNotConverged,
    )

    class _Control:
        outputs = type("O", (), {"rated": np.array([1e3])})()

        def targets(self, v, drawn, tripped=None, p_ceiling_w=None):
            return drawn.p_w, drawn.q_var

    drawn = PVDraw(p_avail_w=np.array([1e3]), p_w=np.array([500.0]), q_var=np.array([0.0]))
    loop = DroopLoop(_Control(), drawn, iterations=MAX_DROOP_ITER - 1)
    assert loop.iterations == MAX_DROOP_ITER - 1
    # At the cap, the next off-curve step raises
    loop.iterations = MAX_DROOP_ITER
    off_curve = PVDraw(p_avail_w=np.array([1e3]), p_w=np.array([0.0]), q_var=np.array([0.0]))
    with pytest.raises(DroopNotConverged, match="not settled"):
        loop.step(np.zeros(1, dtype=np.complex128), off_curve)
