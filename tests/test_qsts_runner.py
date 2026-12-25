"""Tests for the in-memory QSTS runner (B13 A07-A10).

``QstsRunner`` compiles one variant edit script into a live context (external fixed-step
clock, ``ControlMode=TIME``) and an isolated label context (controls OFF), runs each
trajectory and labels every observation frozen. The regulated fixture is a single-phase
12.47 kV lateral whose regulator band is [0.99306, 1.00694] pu at the regulated bus with a
tap step of 0.00625 pu; at 600 kW the voltage leaves the band below, at 200 kW both the
compiled tap and one step up hold it inside the band — so rising and falling histories that
end at the same 200 kW frame reach different taps (A10).
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.scenarios.feeder import MappedSeriesProvider, SeriesProvenance
from gridfm_datakit_distr.solve.frozen import FrozenLabel
from gridfm_datakit_distr.solve.pf_batch import prepare_options
from gridfm_datakit_distr.solve.qsts import (
    QstsPath,
    QstsRunner,
    check_context_equivalence,
)
from gridfm_datakit_distr.variants.generate import VariantResult, generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import collect_targets
from tests.circuits import write_circuit

SEED = 1

REGULATED = """\
Clear
New Circuit.q basekv=12.47 pu=1.0 phases=3 bus1=src
New Transformer.reg phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[1000 1000] XHL=4 %LoadLoss=1
New RegControl.reg transformer=reg winding=2 vreg=120 band=2 ptratio=60 delay={delay}
New Load.ld bus1=r.1 phases=1 kV=7.2 kW=100 kvar=20 model=1
Set VoltageBases=[12.47]
CalcVoltageBases
"""

# the same lateral without the RegControl: the tap never moves (A10 no-control case)
PLAIN = REGULATED.replace(
    "New RegControl.reg transformer=reg winding=2 vreg=120 band=2 ptratio=60 delay={delay}\n", ""
)

NATIVE_STORAGE = """\
Clear
New Circuit.q basekv=12.47 pu=1.0 phases=3 bus1=src
New Transformer.reg phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[1000 1000] XHL=4 %LoadLoss=1
New Load.ld bus1=r.1 phases=1 kV=7.2 kW=100 kvar=20 model=1
New Storage.st bus1=r.1 phases=1 kV=7.2 kWrated=50 kWhrated=200 %stored=50 State=IDLING
Set VoltageBases=[12.47]
CalcVoltageBases
"""

NATIVE_INVCONTROL = """\
Clear
New Circuit.q basekv=12.47 pu=1.0 phases=3 bus1=src
New Transformer.reg phases=1 windings=2 buses=[src.1 r.1] conns=[wye wye] kvs=[7.2 7.2]
~ kvas=[1000 1000] XHL=4 %LoadLoss=1
New Load.ld bus1=r.1 phases=1 kV=7.2 kW=100 kvar=20 model=1
New PVSystem.pv bus1=r.1 phases=1 kV=7.2 kVA=100 Pmpp=80 irradiance=1 pf=1
New XYCurve.c1 npts=4 Yarray=(1.0,0.0,0.0,-1.0) Xarray=(0.94,0.98,1.02,1.06)
New InvControl.inv PVSystemList=[pv] mode=VOLTVAR vvc_curve1=c1
Set VoltageBases=[12.47]
CalcVoltageBases
"""


def qsts_config(
    step_s: int = 10,
    *,
    steps: int = 3,
    warmup: int = 0,
    starts: tuple[int, ...] = (0,),
    input_step_s: int = 60,
    extra_scenarios: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A QSTS config over an identity variant (no edits) with a fixed 1.0 pu source."""
    scenarios: dict[str, Any] = {
        "mode": "qsts",
        "source_voltage_pu": 1.0,
        "source_unbalance": 0.0,
        "trajectories": {
            "start_indices": list(starts),
            "warmup_steps": warmup,
            "steps": steps,
            "input_step_s": input_step_s,
            "output_step_s": input_step_s,
        },
        "controls": {"mode": "time", "step_s": step_s, "adaptive": False},
    }
    scenarios.update(extra_scenarios or {})
    data: dict[str, Any] = {
        "dataset_name": "t",
        "networks": {"include": ["x"]},
        "variants": {
            "n_variants": 1,
            "line_length_scale": 1.0,
            "phase_reallocation_fraction": 0.0,
        },
        "loads": {"provider": "synthetic"},
        "scenarios": scenarios,
        "settings": {"seed": SEED, "chunk_size": 3, "residual_sample_rate": 1.0},
    }
    data.update(extra or {})
    return data


def build(
    tmp_path: Path,
    circuit: str,
    cfg_dict: dict[str, Any],
    rows_kw: list[float],
    *,
    name: str = "case",
    start_time_s: int = 0,
) -> tuple[QstsRunner, Network, VariantResult]:
    """Write the circuit, generate the identity variant and build a runner whose provider
    serves ``rows_kw`` (kW per row, q = 0.2 p) mapped to every customer."""
    root = tmp_path / name
    write_circuit(root / "src", {"master.dss": circuit})
    network = Network(id="t/net", source="src", master="master.dss")
    cfg = GenerationConfig.model_validate(copy.deepcopy(cfg_dict))
    options = prepare_options(cfg)
    targets = collect_targets(prepare_network(network, options, root))
    result = generate_variant(
        network, targets, VariantSpec(cfg.variants, pv=cfg.pv, wind=cfg.wind, storage=cfg.storage),
        SEED, 0, options=options, root=root,
    )  # fmt: skip
    assert result.status == "ok", result.failures
    customers = customers_of(prepare_network(network, options, root))
    p = np.array([[kw * 1e3 for kw in rows_kw]], dtype=np.float64)
    provider = MappedSeriesProvider(
        customers=customers,
        provenance=SeriesProvenance(
            source_id="test",
            checksum="x",
            unit="W",
            sign=1,
            scale=1.0,
            start_time_s=start_time_s,
            interval_s=cfg.scenarios.trajectories.input_step_s,
        ),
        p_w=p,
        q_var=0.2 * p,
        assignments={c.element: 0 for c in customers},
    )
    runner = QstsRunner(network, result, cfg, 0, root=root, provider=provider)
    return runner, network, result


def regulated(delay: int) -> str:
    return REGULATED.format(delay=delay)


def taps_of(path: QstsPath) -> list[float | None]:
    """The regulated winding's tap at each output (None when no state was reached)."""
    out: list[float | None] = []
    for o in path.outputs:
        if o.state is None:
            out.append(None)
        else:
            out.append(dict(o.state.taps)["reg"][1])
    return out


def assert_same_outputs(a: QstsPath, b: QstsPath) -> None:
    """Two paths produced the same observations: keys, statuses, states and voltages."""
    assert len(a.outputs) == len(b.outputs)
    for oa, ob in zip(a.outputs, b.outputs, strict=True):
        assert oa.point == ob.point
        assert oa.outcome.scenario_id == ob.outcome.scenario_id
        assert oa.outcome.pf_status == ob.outcome.pf_status
        assert oa.outcome.state_id == ob.outcome.state_id
        assert oa.outcome.origin == ob.outcome.origin
        if oa.outcome.v is None or ob.outcome.v is None:
            assert oa.outcome.v is None
            assert ob.outcome.v is None
        else:
            np.testing.assert_array_equal(oa.outcome.v, ob.outcome.v)
        if oa.live_v is None or ob.live_v is None:
            assert oa.live_v is None
            assert ob.live_v is None
        else:
            np.testing.assert_array_equal(oa.live_v, ob.live_v)


# ===================================================================== A07: the contexts


def test_live_and_label_contexts_match(tmp_path: Path) -> None:
    """A07: both contexts compile the same edit script; names, node mapping, compiled taps,
    source and voltage bases agree, and each context's indices are derived independently."""
    runner, _, _ = build(tmp_path, regulated(50), qsts_config(), [100, 150, 200])
    assert runner.live_wiring.source == runner.label_wiring.source
    np.testing.assert_array_equal(runner.live_wiring.to_model, runner.label_wiring.to_model)
    assert runner.live_wiring.load_idx == runner.label_wiring.load_idx
    live_nodes = [(n.opendss_node, n.kv_base_ln) for n in runner.live.model.nodes]
    label_nodes = [(n.opendss_node, n.kv_base_ln) for n in runner.label.model.nodes]
    assert live_nodes == label_nodes
    assert runner.live.ctx.ynode_order() == runner.label.ctx.ynode_order()
    assert runner.initial_state.taps == (("reg", (1.0, 1.0)),)


def test_context_equivalence_names_the_mismatch(tmp_path: Path) -> None:
    """A07: the equivalence check raises naming the difference (here: compiled taps)."""
    runner, _, _ = build(tmp_path, regulated(50), qsts_config(), [100, 150, 200])
    api = runner.label.ctx.api
    api.Transformers.Name("reg")
    api.Transformers.Wdg(2)
    api.Transformers.Tap(1.00625)
    with pytest.raises(ValueError, match="compiled taps differ"):
        check_context_equivalence(
            runner.live,
            runner.label,
            runner.variant_id,
            runner.load_elements,
            runner.live_wiring,
            runner.label_wiring,
        )


def test_same_runner_trajectory_order_independence(tmp_path: Path) -> None:
    """A07: running trajectory 0 then trajectory 1 in one runner gives exactly what running
    trajectory 1 fresh gives — the per-path reset leaves no device history behind."""
    rows = [600.0, 350.0, 200.0, 100.0, 150.0, 200.0]
    cfg = qsts_config(step_s=10, steps=3, starts=(0, 3))
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows, name="same")
    first = runner.run_path(0)
    second = runner.run_path(1)
    fresh, _, _ = build(tmp_path, regulated(50), cfg, rows, name="fresh")
    expected = fresh.run_path(1)
    assert first.failure is None
    assert second.failure is None
    assert taps_of(first) == [1.00625, 1.00625, 1.00625]  # path 0 boosts the tap
    # path 1 is the rising sequence: it must start from the compiled tap, not from path 0's
    # boosted one (at 100-200 kW both taps hold the band, so a leak would show)
    assert taps_of(second) == [1.0, 1.0, 1.0]
    assert_same_outputs(second, expected)


def test_each_in_memory_path_keeps_only_its_own_states(tmp_path: Path) -> None:
    """The states a runner keeps for the writer are those of the last path it ran in memory, so
    running many paths does not accumulate their models."""
    rows = [600.0, 350.0, 200.0, 100.0, 150.0, 200.0]
    cfg = qsts_config(step_s=10, steps=3, starts=(0, 3))
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows)
    first = runner.run_path(0)
    assert set(runner.new_states()) == {o.outcome.state_id for o in first.outputs}
    second = runner.run_path(1)
    mine = {o.outcome.state_id for o in second.outputs}
    assert mine.isdisjoint(o.outcome.state_id for o in first.outputs)  # other taps
    assert set(runner.new_states()) == mine


def test_reset_clears_a_diverged_paths_state(tmp_path: Path) -> None:
    """A07: after a path whose live solve diverged (NaN input), the next path on the same
    runner is bitwise what a fresh runner produces."""
    rows = [float("nan"), 100.0, 150.0, 200.0, 100.0, 150.0]
    cfg = qsts_config(step_s=10, steps=2, starts=(0, 3))
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows, name="poisoned")
    bad = runner.run_path(0)
    assert bad.failure is not None
    good = runner.run_path(1)
    fresh, _, _ = build(tmp_path, regulated(50), cfg, rows, name="clean")
    expected = fresh.run_path(1)
    assert good.failure is None
    assert_same_outputs(good, expected)


# ===================================================================== A08: fixed steps


def test_delay_expiring_exactly_on_the_boundary(tmp_path: Path) -> None:
    """A08: with d=60, h=10 the voltage leaves the band at the row's first tick (t=10), so a
    delay of 50 s comes due exactly at the end tick t=60; the end-tick solve processes it
    before the observation is emitted."""
    runner, _, _ = build(tmp_path, regulated(50), qsts_config(step_s=10, steps=2), [600, 600])
    path = runner.run_path(0)
    assert path.failure is None
    assert taps_of(path) == [1.00625, 1.00625]  # moved at the end tick of row 0
    assert path.outputs[0].clock == (0, 60)
    assert path.outputs[0].point.engine_time_s == 60


def test_delay_crossing_the_boundary_is_retained(tmp_path: Path) -> None:
    """A08: a delay of 60 s comes due at t=70 — the next row's first tick. The observation at
    the boundary (t=60) still shows the old tap; the queued action is retained across the
    input boundary and fires at t=70, visible at the next observation."""
    runner, _, _ = build(tmp_path, regulated(60), qsts_config(step_s=10, steps=2), [600, 600])
    path = runner.run_path(0)
    assert path.failure is None
    assert taps_of(path) == [1.0, 1.00625]
    assert path.outputs[0].clock == (0, 60)
    assert path.outputs[1].clock == (0, 120)


def test_fixed_steps_match_the_fine_step_reference(tmp_path: Path) -> None:
    """A08/A10: the tap trace at the observation times is independent of the tick (h=10 vs
    the h=1 fine-step reference) on both histories."""
    for rows in ([100, 150, 200], [600, 350, 200]):
        traces = []
        for h in (10, 1):
            runner, _, _ = build(
                tmp_path,
                regulated(50),
                qsts_config(step_s=h, steps=3),
                rows,
                name=f"h{h}_{rows[0]}",
            )
            path = runner.run_path(0)
            assert path.failure is None
            traces.append(taps_of(path))
        assert traces[0] == traces[1], rows


def test_snapshot_controls_are_prohibited(tmp_path: Path) -> None:
    """A08: static reset, load ramp and tap jitter are snapshot controls; the QSTS config
    branch admits only the TIME clock and the runner refuses a snapshot config."""
    data = qsts_config()
    data["scenarios"]["controls"] = {"mode": "static"}  # type: ignore[index]
    with pytest.raises(Exception, match="controls"):
        GenerationConfig.model_validate(data)
    _, network, result = build(tmp_path, regulated(50), qsts_config(), [100, 150, 200])
    snapshot = copy.deepcopy(qsts_config())
    snapshot["scenarios"] = {"n_scenarios_per_variant": 4}
    with pytest.raises(ValueError, match="mode: qsts"):
        QstsRunner(
            network, result, GenerationConfig.model_validate(snapshot), 0, root=tmp_path / "case"
        )


# ===================================================================== A09: frozen labels


def test_every_label_is_frozen_verified_and_qsts_origin(tmp_path: Path) -> None:
    """A09: each observation carries origin qsts, the reached state, setpoint-clean frozen
    voltages within the existing tolerance of the live ones, and a sampled KCL residual."""
    runner, _, _ = build(tmp_path, regulated(50), qsts_config(step_s=10, steps=3), [600, 350, 200])
    path = runner.run_path(0)
    assert path.failure is None
    assert not path.quarantined
    worst = 0.0
    for o in path.outputs:
        assert o.outcome.pf_status == "converged"
        assert o.outcome.origin == "qsts"
        assert o.outcome.state_id is not None
        assert o.outcome.n_off_setpoint == 0
        assert o.outcome.residual_rel is not None  # residual_sample_rate = 1.0
        assert o.outcome.residual_rel < 1e-6  # the snapshot runner's KCL bound
        assert o.outcome.v is not None
        assert o.live_v is not None
        assert o.frozen_gap_pu is not None
        worst = max(worst, o.frozen_gap_pu)
        assert o.frozen_gap_pu <= 1e-6  # the existing tolerance, never weakened
        assert not o.label_suppressed
    assert worst < 1e-9  # on this fixture the agreement is far tighter than the tolerance


def test_frozen_disagreement_is_an_error_and_suppresses_the_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A09: a frozen result outside the tolerance is an explicit verification error; the
    affected label is suppressed (no voltage presented as verified) and the path is flagged,
    while the reached state and the live voltages are kept."""
    runner, _, _ = build(tmp_path, regulated(50), qsts_config(step_s=10, steps=3), [600, 350, 200])
    real = runner.label_evaluator.evaluate

    calls = 0

    def shifted(frame: Any, state: Any, *, sample_residual: bool) -> FrozenLabel:
        nonlocal calls
        label = real(frame, state, sample_residual=sample_residual)
        calls += 1
        if calls == 2 and label.v is not None:
            return FrozenLabel(
                label.status,
                label.state,
                label.report,
                label.v * (1.0 + 1e-2),
                label.model,
                label.residual_rel,
            )
        return label

    monkeypatch.setattr(runner.label_evaluator, "evaluate", shifted)
    path = runner.run_path(0)
    assert path.quarantined
    bad = path.outputs[1]
    assert bad.outcome.pf_status == "error"
    assert "disagrees" in (bad.outcome.pf.message or "")
    assert bad.outcome.v is None  # suppressed
    assert bad.label_suppressed
    assert bad.state is not None
    assert bad.live_v is not None  # kept for diagnosis
    assert bad.frozen_gap_pu is not None
    assert bad.frozen_gap_pu > 1e-6
    # the live context is undisturbed: the other labels are verified as usual
    assert path.outputs[0].outcome.pf_status == "converged"
    assert path.outputs[2].outcome.pf_status == "converged"
    assert not path.outputs[0].label_suppressed
    assert not path.outputs[2].label_suppressed


def test_a_nan_voltage_gap_fails_the_verification() -> None:
    """A gap that is not a number is no agreement: the label is refused, before any native unit
    is compared."""
    from types import SimpleNamespace

    from gridfm_datakit_distr.solve.qsts_outputs import verification_note

    note = verification_note(SimpleNamespace(), float("nan"))  # type: ignore[arg-type]
    assert note is not None
    assert "voltage gap nan pu" in note


def test_isolated_label_failure_leaves_the_live_path_undisturbed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A09: an isolated label failure is recorded on that output only; the live context
    continues and later outputs are labelled exactly as without the failure."""
    rows = [600, 350, 200]
    cfg = qsts_config(step_s=10, steps=3)
    reference, _, _ = build(tmp_path, regulated(50), cfg, rows, name="ref")
    expected = reference.run_path(0)
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows, name="broken")
    real = runner.label_evaluator.evaluate

    calls = 0

    def broken(frame: Any, state: Any, *, sample_residual: bool) -> FrozenLabel:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected label failure")
        return real(frame, state, sample_residual=sample_residual)

    monkeypatch.setattr(runner.label_evaluator, "evaluate", broken)
    path = runner.run_path(0)
    assert path.failure is None
    assert not path.quarantined
    bad = path.outputs[1]
    assert bad.outcome.pf_status == "error"
    assert "label solve failed" in (bad.outcome.pf.message or "")
    assert bad.outcome.v is None
    assert bad.label_suppressed
    assert bad.state is not None  # the reached state is kept
    # the live trace and the other labels are bitwise the reference run's
    assert taps_of(path) == taps_of(expected)
    assert_same_outputs(
        QstsPath(0, (path.outputs[0], path.outputs[2])),
        QstsPath(0, (expected.outputs[0], expected.outputs[2])),
    )


def test_a_label_failure_whose_state_cannot_be_rebuilt_keeps_both_causes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A label failure at a new state whose model cannot be rebuilt either is recorded on that
    output with both causes and no stored state; the path goes on undisturbed."""
    rows = [600, 350, 200]
    cfg = qsts_config(step_s=10, steps=3)
    reference, _, _ = build(tmp_path, regulated(50), cfg, rows, name="ref")
    expected = reference.run_path(0)
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows, name="broken")
    evaluator = runner.label_evaluator
    real_evaluate, real_model_at = evaluator.evaluate, evaluator.model_at
    failing = [True]

    def broken(frame: Any, state: Any, *, sample_residual: bool) -> FrozenLabel:
        if failing[0]:
            raise RuntimeError("injected label failure")
        return real_evaluate(frame, state, sample_residual=sample_residual)

    def no_model(state: Any) -> Any:
        if failing[0]:
            failing[0] = False  # the first output's state only
            raise RuntimeError("injected rebuild failure")
        return real_model_at(state)

    monkeypatch.setattr(evaluator, "evaluate", broken)
    monkeypatch.setattr(evaluator, "model_at", no_model)
    path = runner.run_path(0)
    assert path.failure is None
    bad = path.outputs[0]
    assert bad.outcome.pf_status == "error"
    message = bad.outcome.pf.message or ""
    assert "label solve failed: RuntimeError: injected label failure" in message
    assert "injected rebuild failure" in message
    assert bad.outcome.state_id is None  # no state rows to point to
    assert bad.state is None
    assert bad.label_suppressed
    assert all(o.state is not None for o in path.outputs[1:])
    assert_same_outputs(QstsPath(0, path.outputs[1:]), QstsPath(0, expected.outputs[1:]))
    assert set(runner.new_states()) == {o.outcome.state_id for o in path.outputs[1:]}


def test_preflight_rejects_unsupported_combinations(tmp_path: Path) -> None:
    """A09: native dynamic elements and non-indexed inputs are refused at construction,
    naming the offending element."""
    with pytest.raises(ValueError, match="storage"):
        build(tmp_path, NATIVE_STORAGE, qsts_config(), [100, 150, 200], name="storage")
    # an InvControl circuit is refused at compile, the extractor naming the element
    with pytest.raises(Exception, match=r"InvControl\.inv"):
        build(tmp_path, NATIVE_INVCONTROL, qsts_config(), [100, 150, 200], name="inv")
    # a synthetic provider draws randomly: no indexed reads
    root = tmp_path / "synth"
    write_circuit(root / "src", {"master.dss": regulated(50)})
    network = Network(id="t/net", source="src", master="master.dss")
    cfg = GenerationConfig.model_validate(qsts_config())
    options = prepare_options(cfg)
    targets = collect_targets(prepare_network(network, options, root))
    result = generate_variant(
        network, targets, VariantSpec(cfg.variants, pv=cfg.pv), SEED, 0, options=options, root=root
    )
    with pytest.raises(ValueError, match="indexed input reads"):
        QstsRunner(network, result, cfg, 0, root=root)
    # D01: an explicit series one row short of the window (a missing hour) is refused
    short = _provider_for(root, network, cfg, [100, 150])
    with pytest.raises(ValueError, match=r"up to 3 .* only 2 rows"):
        QstsRunner(network, result, cfg, 0, root=root, provider=short)
    # placed storage units without their energy (scenarios.storage): refused, the kind named
    from gridfm_datakit_distr.config.schema import PV, Storage

    spec = VariantSpec(cfg.variants, pv=PV(penetration=1.0), storage=Storage(share=1.0))
    bess = generate_variant(network, targets, spec, SEED, 0, options=options, root=root)
    assert bess.status == "ok", bess.failures
    assert bess.perturbation is not None
    assert bess.perturbation.storage_kw
    with pytest.raises(ValueError, match=r"no placed bess units without scenarios\.storage"):
        QstsRunner(network, bess, cfg, 0, root=root,
                   provider=_provider_for(root, network, cfg, [100, 150, 200]))  # fmt: skip


def _provider_for(
    root: Path, network: Network, cfg: GenerationConfig, rows_kw: list[float]
) -> MappedSeriesProvider:
    customers = customers_of(prepare_network(network, prepare_options(cfg), root))
    p = np.array([[kw * 1e3 for kw in rows_kw]], dtype=np.float64)
    return MappedSeriesProvider(
        customers=customers,
        provenance=SeriesProvenance(
            source_id="test",
            checksum="x",
            unit="W",
            sign=1,
            scale=1.0,
            start_time_s=0,
            interval_s=60,
        ),
        p_w=p,
        q_var=0.2 * p,
        assignments={c.element: 0 for c in customers},
    )


# ===================================================================== A10: history matters


def test_rising_and_falling_histories_reach_different_taps(tmp_path: Path) -> None:
    """A10: rising and falling demand sequences ending at the identical 200 kW frame (inside
    the regulator deadband) reach two distinct end taps, each matching the fine-step
    reference; the full tap traces and the frozen end labels differ."""
    ends = {}
    for name, rows in (("rising", [100, 150, 200]), ("falling", [600, 350, 200])):
        traces = {}
        for h in (10, 1):
            runner, _, _ = build(
                tmp_path,
                regulated(50),
                qsts_config(step_s=h, steps=3),
                rows,
                name=f"{name}{h}",
            )
            path = runner.run_path(0)
            assert path.failure is None
            assert not path.quarantined
            traces[h] = path
        assert taps_of(traces[10]) == taps_of(traces[1])  # fine-step reference agrees
        ends[name] = traces[10]
    rising, falling = ends["rising"], ends["falling"]
    # identical final input frame
    np.testing.assert_array_equal(
        rising.outputs[-1].outcome.load_p_w, falling.outputs[-1].outcome.load_p_w
    )
    np.testing.assert_array_equal(
        rising.outputs[-1].outcome.load_q_var, falling.outputs[-1].outcome.load_q_var
    )
    assert rising.outputs[-1].point.source_row == falling.outputs[-1].point.source_row
    # two distinct end tap vectors, both holding the final voltage inside the deadband
    assert taps_of(rising) == [1.0, 1.0, 1.0]
    assert taps_of(falling) == [1.00625, 1.00625, 1.00625]
    assert rising.outputs[-1].outcome.state_id != falling.outputs[-1].outcome.state_id
    # the frozen end labels differ with the taps (far beyond round-off)
    v_r, v_f = rising.outputs[-1].outcome.v, falling.outputs[-1].outcome.v
    assert v_r is not None
    assert v_f is not None
    base = rising.outputs[-1].live_v
    assert base is not None
    gap = float(np.max(np.abs(v_r - v_f)) / np.min(np.abs(base)))
    assert gap > 1e-3
    # each end label is verified against its own live state
    for path in (rising, falling):
        assert path.outputs[-1].frozen_gap_pu is not None
        assert path.outputs[-1].frozen_gap_pu <= 1e-6


def test_no_control_reordering_recovers_the_labels(tmp_path: Path) -> None:
    """A10: without controls the state never moves, so reordering independent end frames
    recovers the corresponding labels: frame A labelled in path 0 equals frame A labelled in
    path 1."""
    rows = [100.0, 600.0, 100.0]  # path 0 reads [A, B]; path 1 reads [B, A]
    cfg = qsts_config(step_s=10, steps=2, starts=(0, 1))
    runner, _, _ = build(tmp_path, PLAIN.format(delay=50), cfg, rows)
    path0, path1 = runner.run_path(0), runner.run_path(1)
    assert path0.failure is None
    assert path1.failure is None
    a0, b0 = path0.outputs
    b1, a1 = path1.outputs
    assert all(o.state is not None and o.state.taps == () for o in path0.outputs + path1.outputs)
    # frame A (100 kW) labelled in both paths gives the same state and voltages
    assert a0.outcome.state_id == a1.outcome.state_id
    assert b0.outcome.state_id == b1.outcome.state_id
    assert a0.outcome.v is not None
    assert a1.outcome.v is not None
    np.testing.assert_array_equal(a0.outcome.v, a1.outcome.v)
    assert b0.outcome.v is not None
    assert b1.outcome.v is not None
    np.testing.assert_array_equal(b0.outcome.v, b1.outcome.v)
    # and the two frames give different labels (the inputs do matter)
    assert a0.outcome.state_id == b0.outcome.state_id  # same (compiled) state ...
    assert not np.array_equal(a0.outcome.v, b0.outcome.v)  # ... but different voltages


def test_first_interval_after_midnight(tmp_path: Path) -> None:
    """A10: with hourly input rows the engine clock rolls over at 3600 s; the first interval
    after midnight (row 1) is solved at hour 1 and observed at (2, 0)."""
    cfg = qsts_config(step_s=60, steps=2, input_step_s=3600)
    runner, _, _ = build(tmp_path, regulated(50), cfg, [100, 100], name="midnight")
    # the provider's interval must match input_step_s
    path = runner.run_path(0)
    assert path.failure is None
    assert path.outputs[0].point.engine_time_s == 3600
    assert path.outputs[0].clock == (1, 0)
    assert path.outputs[1].point.engine_time_s == 7200
    assert path.outputs[1].clock == (2, 0)
    assert all(o.outcome.pf_status == "converged" for o in path.outputs)


def test_first_interval_after_warmup_carries_its_history(tmp_path: Path) -> None:
    """A10: the warm-up rows move the tap; the first reported interval observes the state the
    warm-up reached, at engine time (W+1)*d — not the compiled state."""
    rows = [600, 600, 200, 200]
    cfg = qsts_config(step_s=10, steps=2, warmup=2)
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows, name="warm")
    path = runner.run_path(0)
    assert path.failure is None
    first = path.outputs[0]
    assert first.point.engine_time_s == (2 + 1) * 60  # (W + j + 1) * d
    assert first.point.elapsed_s == 60
    assert taps_of(path) == [1.00625, 1.00625]  # the warm-up boost carries into the outputs
    # without the warm-up the same output rows never leave the band
    cfg0 = qsts_config(step_s=10, steps=2, warmup=0)
    runner0, _, _ = build(tmp_path, regulated(50), cfg0, [200, 200], name="nowarm")
    path0 = runner0.run_path(0)
    assert taps_of(path0) == [1.0, 1.0]


# ===================================================================== A10: failure handling


def test_warmup_failure_makes_every_output_unreachable(tmp_path: Path) -> None:
    """A10: a warm-up divergence ends the path; every requested output is unreachable with no
    fabricated state, voltage or draw."""
    rows = [float("nan"), 100.0, 150.0, 200.0]
    cfg = qsts_config(step_s=10, steps=3, warmup=1)
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows)
    path = runner.run_path(0)
    assert path.failure is not None
    assert "warm-up" in path.failure
    assert len(path.outputs) == 3
    for o in path.outputs:
        assert o.outcome.pf_status == "error"
        assert (o.outcome.pf.message or "").startswith("unreachable:")
        assert o.outcome.state_id is None
        assert o.outcome.v is None
        assert o.outcome.origin is None
        assert o.state is None
        assert o.live_v is None
        assert o.clock is None
        assert not o.outcome.inputs_drawn
        assert o.outcome.source_v_pu == 0.0


def test_warmup_draw_failure_makes_every_output_unreachable(tmp_path: Path) -> None:
    """A10: a warm-up input draw past the end of the series fails the path the same way."""
    cfg = qsts_config(step_s=10, steps=2, warmup=1, starts=(5,))
    runner, _, _ = build(tmp_path, regulated(50), cfg, [100.0] * 8, name="short")
    # the constructor refuses a series shorter than the window (D01): shorten it afterwards
    provider = runner.provider
    assert isinstance(provider, MappedSeriesProvider)
    runner.provider = dataclasses.replace(
        provider, p_w=provider.p_w[:, :1], q_var=provider.q_var[:, :1]
    )
    path = runner.run_path(0)
    assert path.failure is not None
    assert "warm-up input draw failed" in path.failure
    assert all(o.outcome.pf_status == "error" for o in path.outputs)
    assert all((o.outcome.pf.message or "").startswith("unreachable:") for o in path.outputs)


def test_live_divergence_keeps_inputs_and_makes_the_rest_unreachable(tmp_path: Path) -> None:
    """A10: a live step divergence records the true status with the complete inputs, no state
    or voltage, and the remaining outputs are unreachable."""
    rows = [100.0, float("nan"), 150.0]
    cfg = qsts_config(step_s=10, steps=3)
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows)
    path = runner.run_path(0)
    assert path.failure is not None
    assert "diverged" in path.failure
    ok, bad, rest = path.outputs
    assert ok.outcome.pf_status == "converged"
    assert bad.outcome.pf_status == "not_converged"
    assert "diverged" in (bad.outcome.pf.message or "")
    assert bad.outcome.inputs_drawn  # the complete inputs are kept
    assert bad.outcome.load_p_w.size == 1
    assert bad.outcome.state_id is None
    assert bad.outcome.v is None
    assert bad.state is None
    assert bad.live_v is None
    assert rest.outcome.pf_status == "error"
    assert (rest.outcome.pf.message or "").startswith("unreachable:")
    assert not rest.outcome.inputs_drawn
    assert rest.state is None
    assert rest.live_v is None
