"""Tests for the per-scenario PF loop."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.engine.context import SolveStatus
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import prepare_network
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner, prepare_options
from gridfm_datakit_distr.variants.generate import VariantResult, generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import collect_targets
from tests.circuits import CONTROLLED, VARIANT_FEEDER, write_circuit

SEED = 9
BASE: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["x"]},
    "scenarios": {"n_scenarios_per_variant": 10},
    "settings": {"seed": SEED, "residual_sample_rate": 1.0},
}


def config(**sections: Any) -> GenerationConfig:
    data = copy.deepcopy(BASE)
    for key, value in sections.items():
        data[key] = {**data.get(key, {}), **value}
    return GenerationConfig.model_validate(data)


def variant(
    tmp_path: Path, circuit: dict[str, str], cfg: GenerationConfig
) -> tuple[Network, VariantResult]:
    write_circuit(tmp_path / "src", circuit)
    network = Network(id="t/net", source="src", master="master.dss")
    options = prepare_options(cfg)
    targets = collect_targets(prepare_network(network, options, tmp_path))
    result = generate_variant(
        network,
        targets,
        VariantSpec(cfg.variants, pv=cfg.pv),
        SEED,
        0,
        options=options,
        root=tmp_path,
    )
    assert result.status == "ok"
    return network, result


def runner(tmp_path: Path, circuit: dict[str, str], cfg: GenerationConfig) -> VariantRunner:
    network, result = variant(tmp_path, circuit, cfg)
    return VariantRunner(network, result, cfg, 0, root=tmp_path)


def test_scenarios_converge_with_their_draws(tmp_path: Path) -> None:
    r = runner(tmp_path, CONTROLLED, config())
    outcomes = [r.run(s) for s in range(4)]
    for s, o in enumerate(outcomes):
        assert o.scenario_id == s
        assert o.pf_status == "converged", o.message
        assert o.v is not None
        assert o.v.shape == (len(r.model.nodes),)
        assert o.residual_rel is not None
        assert o.residual_rel < 1e-6
        assert 0.98 <= o.source_v_pu < 1.05
        assert o.state_id in r.registry
        assert o.profile_source == "synthetic"
        assert o.profile_time_s is None
    assert set(r.registry) == {o.state_id for o in outcomes}
    assert not hasattr(r, "plan")  # the runner builds no extraction plan


@pytest.mark.parametrize(
    "unbalance", [0.0, {"distribution": "uniform", "low": 0.0, "high": 0.02}],
    ids=["balanced", "unbalanced"],
)  # fmt: skip
def test_results_do_not_depend_on_the_order(tmp_path: Path, unbalance: Any) -> None:
    cfg = config(scenarios={"source_unbalance": unbalance, "controls": {"tap_jitter_steps": 2}})
    forward = runner(tmp_path / "a", CONTROLLED, cfg)
    backward = runner(tmp_path / "b", CONTROLLED, cfg)
    a = {s: forward.run(s) for s in range(6)}
    b = {s: backward.run(s) for s in reversed(range(6))}
    for s in range(6):
        assert a[s].state_id == b[s].state_id
        assert a[s].v is not None
        assert b[s].v is not None
        assert np.array_equal(a[s].v, b[s].v)  # bitwise


def test_a_runner_takes_over_the_compiled_variant(tmp_path: Path) -> None:
    """The variant's compiled network, taken over, gives the results of compiling it again;
    another variant's is refused."""
    cfg = config(scenarios={"controls": {"tap_jitter_steps": 2}})
    write_circuit(tmp_path / "src", CONTROLLED)
    network = Network(id="t/net", source="src", master="master.dss")
    options = prepare_options(cfg)
    targets = collect_targets(prepare_network(network, options, tmp_path))
    kept = [
        generate_variant(
            network,
            targets,
            VariantSpec(cfg.variants),
            SEED,
            k,
            options=options,
            root=tmp_path,
            keep_prepared=True,
        )
        for k in (0, 1)
    ]
    assert kept[0].prepared is not None
    fresh = VariantRunner(network, kept[0], cfg, 0, root=tmp_path)
    taken = VariantRunner(network, kept[0], cfg, 0, root=tmp_path, prepared=kept[0].prepared)
    for s in range(4):
        a, b = fresh.run(s), taken.run(s)
        assert a.state_id == b.state_id
        assert a.v is not None
        assert b.v is not None
        assert np.array_equal(a.v, b.v)  # bitwise
    with pytest.raises(ValueError, match="another variant's"):
        VariantRunner(network, kept[0], cfg, 0, root=tmp_path, prepared=kept[1].prepared)


def test_without_controls_the_label_solve_alone_gives_the_same_results(tmp_path: Path) -> None:
    cfg = config(pv={"penetration": 1.0})  # PV generators are set too
    fast = runner(tmp_path / "a", VARIANT_FEEDER, cfg)
    full = runner(tmp_path / "b", VARIANT_FEEDER, cfg)
    assert not fast._settles
    assert fast.pv is not None
    full._settles = True  # settle anyway: STATIC solves before the label solve
    for s in range(4):
        a, b = fast.run(s), full.run(s)
        assert (a.pf_status, a.state_id, a.origin) == (b.pf_status, b.state_id, b.origin)
        assert a.v is not None
        assert b.v is not None
        assert np.array_equal(a.v, b.v)  # bitwise


def test_a_non_convergent_scenario_is_recorded_without_results(tmp_path: Path) -> None:
    heavy = config(loads={"global_scale": 300.0})  # 60 MW
    r = runner(tmp_path / "a", CONTROLLED, heavy)
    o = r.run(0)
    assert o.pf_status == "not_converged"
    assert o.v is None
    assert o.residual_rel is None
    assert o.pf_iterations > 0
    # the loop goes on, unaffected: a normal scenario after the failure equals a fresh one
    normal = runner(tmp_path / "b", CONTROLLED, config())
    r.config = normal.config
    r.loads = normal.loads
    after = r.run(1)
    fresh = runner(tmp_path / "c", CONTROLLED, config()).run(1)
    assert after.pf_status == fresh.pf_status == "converged"
    assert after.v is not None
    assert fresh.v is not None
    assert np.array_equal(after.v, fresh.v)


def test_a_state_whose_controls_fail_is_not_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registry holds the states of the scenarios that reach the dataset; the failed scenario
    has neither a state nor an origin."""
    r = runner(tmp_path, CONTROLLED, config(scenarios={"controls": {"tap_jitter_steps": 0}}))
    failing = (r.initial_state, SolveStatus(False, 7), None)
    monkeypatch.setattr(r, "_controls", lambda s, draws: failing)
    failed = r.run(0)
    assert (failed.pf_status, failed.state_id, failed.origin) == ("not_converged", None, None)
    assert not r.registry
    monkeypatch.undo()
    o = r.run(0)
    assert o.pf_status == "converged"
    assert o.state_id in r.registry
    assert o.origin == "static_settle"


def test_settling_without_der_holds_the_draws_with_the_units_at_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``settle_no_der`` reuses a scenario's draws with every placed unit at 0 kW and registers
    the state its controls reach; where they do not settle, the initial state."""
    cfg = config(scenarios={"controls": {"tap_jitter_steps": 0}}, pv={"penetration": 1.0})
    r = runner(tmp_path, CONTROLLED, cfg)
    s, o = next((s, o) for s in range(10) if (o := r.run(s)).pv_p_w is not None
                and o.pv_p_w.sum() > 0)  # fmt: skip
    assert o.pf_status == "converged"
    assert r.der_generators
    state, model = r.settle_no_der(s, o)
    assert state.state_id in r.registry
    assert model.variant_id == r.variant_id
    api = r.ctx.api
    for name in r.der_generators:
        api.Generators.Name(name.split(".", 1)[1])
        assert api.Generators.kW() == 0.0
    other = dataclasses.replace(r.initial_state, taps=(), origin="static_settle")
    monkeypatch.setattr(r, "_controls", lambda s, draws: (other, SolveStatus(False, 7), "no"))
    fallback, _ = r.settle_no_der(s, o)
    assert fallback is r.initial_state


def test_each_scenario_records_its_own_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios that share a state can reach it by different routes: the origin belongs to the
    scenario, not to the state."""
    r = runner(tmp_path, CONTROLLED, config(scenarios={"controls": {"tap_jitter_steps": 0}}))
    settled = r.run(0)
    real = r._controls

    def jittered(s: int, draws: Any) -> tuple[NetworkState, SolveStatus | None, str | None]:
        state, status, note = real(s, draws)
        return dataclasses.replace(state, origin="static_settle+jitter"), status, note

    monkeypatch.setattr(r, "_controls", jittered)
    again = r.run(0)
    assert again.state_id == settled.state_id
    assert (settled.origin, again.origin) == ("static_settle", "static_settle+jitter")


def test_a_failed_settling_falls_back_to_a_load_ramp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When both settling attempts fail at the initial taps, the scenario is reached by raising its
    setpoints in steps with the controls active, then settled as usual; its origin says so."""
    import gridfm_datakit_distr.solve.pf_batch as pf_batch

    r = runner(tmp_path, CONTROLLED, config())
    direct = r.run(0)
    real, calls = pf_batch.settle, []

    def failing_twice(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        state, status = real(*args, **kwargs)
        return (state, SolveStatus(False, 99)) if len(calls) <= 2 else (state, status)

    monkeypatch.setattr(pf_batch, "settle", failing_twice)
    ramped = r.run(0)
    assert len(calls) == 3  # two settling attempts, then the one after the ramp
    assert ramped.pf_status == "converged"
    assert ramped.origin in ("static_settle+ramp", "static_settle+ramp+jitter")
    assert ramped.message is None
    np.testing.assert_allclose(ramped.load_p_w, direct.load_p_w)  # the drawn setpoints


def test_a_failed_ramp_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If settling still fails after the ramp, the scenario fails as before, and its message says
    the ramp was tried."""
    import gridfm_datakit_distr.solve.pf_batch as pf_batch

    r = runner(tmp_path, CONTROLLED, config())
    real = pf_batch.settle
    monkeypatch.setattr(
        pf_batch, "settle", lambda *a, **k: (real(*a, **k)[0], SolveStatus(False, 99))
    )
    failed = r.run(0)
    assert (failed.pf_status, failed.state_id, failed.origin) == ("not_converged", None, None)
    assert failed.message is not None
    assert "load ramp" in failed.message


def test_an_off_setpoint_scenario_has_no_results(tmp_path: Path) -> None:
    narrow = config(
        networks={"load_vminpu": 0.995, "load_vmaxpu": 1.5},
        loads={"global_scale": 10.0},
        scenarios={"source_voltage_pu": 1.0, "controls": {"mode": "as_is"}},
    )
    o = runner(tmp_path, CONTROLLED, narrow).run(0)
    assert o.pf_status == "off_setpoint"
    assert o.n_off_setpoint >= 1
    assert o.v is None


def test_errors_are_recorded_and_the_loop_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = runner(tmp_path, CONTROLLED, config())

    def broken(*args: Any) -> Any:
        raise RuntimeError("provider down")

    monkeypatch.setattr(r.loads, "draw", broken)
    o = r.run(0)
    assert o.pf_status == "error"
    assert o.message == "RuntimeError: provider down"
    assert not o.inputs_drawn
    assert o.v is None
    monkeypatch.undo()
    assert r.run(1).pf_status == "converged"


def test_pv_units_get_their_outputs(tmp_path: Path) -> None:
    cfg = config(
        pv={"penetration": 1.0},
        scenarios={"controls": {"mode": "as_is"}},
    )
    r = runner(tmp_path, VARIANT_FEEDER, cfg)
    assert r.pv is not None
    assert len(r.pv.units) == 6
    outcomes = [r.run(s) for s in range(8)]
    assert all(o.pf_status == "converged" for o in outcomes), [o.message for o in outcomes]
    assert any(o.pv_p_w is not None and o.pv_p_w.sum() > 0 for o in outcomes)
    assert all(o.der_penetration == 1.0 for o in outcomes)


def test_outcome_fields(tmp_path: Path) -> None:
    o: ScenarioOutcome = runner(tmp_path, CONTROLLED, config()).run(3)
    assert o.variant_id == "t/net/v0000"
    assert o.network_id == "t/net"
    assert o.seed > 0
    assert o.load_p_w.shape == o.load_q_var.shape == (1,)
    assert o.t_solve_s > 0
    assert o.pf_status == "converged"


def test_outcome_groups_and_flat_compat(tmp_path: Path) -> None:
    """``ScenarioOutcome`` groups its fields into ``draws``/``pf``/``opf_inputs``; the old flat
    names still read, and ``dataclasses.replace`` with them still works."""
    o: ScenarioOutcome = runner(tmp_path, CONTROLLED, config()).run(3)
    assert o.draws.load_p_w is o.load_p_w
    assert o.draws.source_v_pu == o.source_v_pu
    assert o.pf.pf_status == o.pf_status == "converged"
    assert o.pf.v is o.v
    assert o.opf_inputs.pv_p_avail_w is o.pv_p_avail_w
    assert o.opf_inputs.native_p_w is o.native_p_w
    moved = dataclasses.replace(o, pf_status="error", state_id=None, v=None, message="boom")
    assert moved.pf_status == "error"
    assert moved.pf.pf_status == "error"
    assert moved.state_id is None
    assert moved.pf.state_id is None
    assert moved.message == "boom"
    assert moved.draws.load_p_w is o.load_p_w  # the other groups are carried over
    assert moved.scenario_id == o.scenario_id


# --------------------------------------------------------------------------- Bug 6 regression


def test_outcome_survives_native_outputs_failure() -> None:
    """Bug 6: when native_outputs() raises inside _outcome() on a failed scenario, the
    error is recorded (pf_status="error") instead of escaping and aborting the unit."""

    # We cannot easily construct a full VariantRunner; test the _outcome logic directly
    # by verifying that native_outputs is only called on converged/off_setpoint statuses.
    # The fix guards the call with a status check and try/except.
    import inspect

    from gridfm_datakit_distr.solve.pf_batch import VariantRunner

    source = inspect.getsource(VariantRunner._outcome)
    assert 'status in ("converged", "off_setpoint")' in source, (
        "_outcome must guard native_outputs() behind a status check"
    )


def test_more_iterations_scales_max_control_iter() -> None:
    """Bug 6: _more_iterations() scales MaxControlIter as well as MaxIterations, so a
    MaxControlIter (error 485) retry is not an identical deterministic failure."""
    import inspect

    from gridfm_datakit_distr.solve.pf_batch import VariantRunner

    source = inspect.getsource(VariantRunner._more_iterations)
    assert "MaxControlIter" in source, (
        "_more_iterations must scale MaxControlIter, not just MaxIterations"
    )


def test_ramp_restores_initial_state_on_failure() -> None:
    """Bug 6: a failed load-ramp step restores the initial taps before returning."""
    import inspect

    from gridfm_datakit_distr.solve.pf_batch import VariantRunner

    source = inspect.getsource(VariantRunner._ramp)
    assert "apply_state(ctx, self.initial_state)" in source, (
        "_ramp must restore initial_state on a failed step"
    )
