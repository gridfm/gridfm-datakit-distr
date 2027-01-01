"""Snapshot OPF labels of QSTS outputs.

The OPF labels each reported output right after its frozen label solve, on the isolated label
context: never at warm-up rows or internal ticks, never on the live context, never by settling a
state the live path did not reach. Forced OPF failures, a verification exception and a static
check that moves a tap leave the live path, the frozen PF labels and every stored PF table
identical to a run without OPF.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.model.seeds import trajectory_input_rng
from gridfm_datakit_distr.opf.verify import Verification
from gridfm_datakit_distr.solve import opf_labeller
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.frozen import FrozenLabelEvaluator
from gridfm_datakit_distr.solve.opf_labeller import OPFLabeller, OPFRow
from gridfm_datakit_distr.solve.qsts import PathLog, QstsOutput, QstsRunner
from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
from tests import test_qsts_dataset as qd
from tests.test_qsts_merge import sorted_tables
from tests.test_qsts_runner import assert_same_outputs, build, qsts_config, regulated

OPF_TABLES = {"opf/opf_meta", "opf/opf_der", "opf/opf_node_results"}
SAMPLED = {
    "preset": "sampled",
    "source_c1": {"distribution": "uniform", "low": 0.05, "high": 0.3},
    "source_c2": {"distribution": "uniform", "low": 1e-5, "high": 1e-4},
}


def with_opf(cfg: dict[str, Any], opf: dict[str, Any] | None = None) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out["opf"] = {} if opf is None else opf
    return out


def run(
    runner: QstsRunner, opf: QstsOPF | None, r: int = 0
) -> tuple[list[QstsOutput], list[OPFRow], PathLog, list[tuple[int, int] | None]]:
    """Stream path ``r``, labelling each output as ``write_trajectory`` does; also returns the
    live clock read straight from the live context after each output (the next live event)."""
    log = PathLog()
    outputs, rows, clocks = [], [], []
    for output in runner.iter_path(r, log):
        outputs.append(output)
        if opf is not None:
            rows.append(opf.label(output))
        clocks.append(runner.live.ctx.clock())
    return outputs, rows, log, clocks


def same_live_path(a: list[QstsOutput], b: list[QstsOutput]) -> None:
    from gridfm_datakit_distr.solve.qsts import QstsPath

    assert_same_outputs(QstsPath(0, tuple(a)), QstsPath(0, tuple(b)))
    for oa, ob in zip(a, b, strict=True):
        assert oa.clock == ob.clock
        assert oa.transition == ob.transition
        assert oa.frozen_gap_pu == ob.frozen_gap_pu
        assert oa.outcome.message == ob.outcome.message
        assert (oa.state is None) == (ob.state is None)
        if oa.state is not None and ob.state is not None:
            assert oa.state.taps == ob.state.taps
            assert oa.state.capacitors == ob.state.capacitors
        np.testing.assert_array_equal(oa.outcome.load_p_w, ob.outcome.load_p_w)
        assert oa.outcome.source_v_pu == ob.outcome.source_v_pu


# ===================================================================== when and where


def test_only_reported_outputs_are_labelled_on_the_label_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two warm-up rows and ten ticks per row: three OPF calls, one per output, each on the
    label context; the live context is never handed to the labeller."""
    cfg = with_opf(qsts_config(step_s=6, steps=3, warmup=2))
    runner, _, _ = build(tmp_path, regulated(15), cfg, [600, 500, 400, 300, 200])
    opf = QstsOPF(runner, runner.config)
    assert opf.labeller.runner.ctx is runner.label.ctx
    assert opf.labeller.runner.ctx is not runner.live.ctx
    calls: list[int] = []
    real = OPFLabeller.label

    def label(self: OPFLabeller, o: Any) -> OPFRow:
        calls.append(o.scenario_id)
        return real(self, o)

    monkeypatch.setattr(OPFLabeller, "label", label)
    outputs, rows, _, _ = run(runner, opf)
    assert calls == [o.outcome.scenario_id for o in outputs]
    assert len(rows) == 3


def test_classes_and_state_ids_are_written_explicitly(tmp_path: Path) -> None:
    """Class A is the frozen PF itself (``fixed_feasible``, verified, its static check stored);
    class B with nothing to move is ``no_free_variable``; ``opf_state_id`` is the live state's."""
    cfg = qsts_config(step_s=10, steps=3, extra={"networks": {
        "include": ["x"], "voltage_limits": {"vmin_pu": 0.99, "vmax_pu": 1.05}}})  # fmt: skip
    runner, _, _ = build(tmp_path, regulated(50), with_opf(cfg), [100, 900, 100])
    outputs, rows, _, _ = run(runner, QstsOPF(runner, runner.config))
    assert [r.opf_class for r in rows] == ["A", "B", "A"]
    assert [r.status for r in rows] == ["fixed_feasible", "no_free_variable", "fixed_feasible"]
    for o, r in zip(outputs, rows, strict=True):
        assert r.state_id == o.outcome.state_id is not None
    for r in (rows[0], rows[2]):
        assert r.verification is not None
        assert r.verification.verified
        assert isinstance(r.verification.controls_hold, bool)
        assert r.result is not None
        np.testing.assert_array_equal(r.result.v, outputs[rows.index(r)].outcome.v)
    tables = QstsOPF(runner, runner.config).tables(rows)
    meta = tables["opf/opf_meta"].to_pylist()
    assert [m["opf_state_id"] for m in meta] == [o.outcome.state_id for o in outputs]
    assert tables["opf/opf_node_results"].num_rows == 2 * runner.model.n_nodes


def test_placed_pv_gets_a_real_dispatch(tmp_path: Path) -> None:
    """With PV at noon the OPF of each output is a solved, verified NLP over the PV units' set-
    points (not ``fixed_feasible``): QSTS labels now exercise Ipopt on placed DER."""
    cfg = qsts_config(
        step_s=10,
        steps=3,
        extra={
            "networks": {"include": ["x"], "voltage_limits": {"vmin_pu": 0.99, "vmax_pu": 1.05}},
            "pv": {"penetration": 1.0, "kwp": 300.0},
        },
        extra_scenarios={"solar_day_of_year": 172},
    )
    runner, _, _ = build(tmp_path, regulated(50), with_opf(cfg), [100, 900, 100],
                         start_time_s=12 * 3600)  # fmt: skip
    outputs, rows, _, _ = run(runner, QstsOPF(runner, runner.config))
    for o, r in zip(outputs, rows, strict=True):
        assert o.outcome.pv_p_w is not None
        assert (o.outcome.pv_p_w > 0).all()
        assert r.status == "Solve_Succeeded", r.message
        assert r.verification is not None
        assert r.verification.verified
        assert r.result is not None
        assert r.curtailment_w is not None


def test_class_c_at_a_known_state_never_settles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frozen label off its set-points at a reached state is class C at that state; the
    snapshot fallback that settles controls without DER is never run."""
    real = FrozenLabelEvaluator.evaluate
    n = {"calls": 0}

    def evaluate(self: FrozenLabelEvaluator, *args: Any, **kwargs: Any) -> Any:
        label = real(self, *args, **kwargs)
        n["calls"] += 1
        if n["calls"] == 2:  # the second output's label is off its set-points
            from dataclasses import replace

            return replace(label, report=None, v=None)
        return label

    monkeypatch.setattr(FrozenLabelEvaluator, "evaluate", evaluate)
    runner, _, _ = build(tmp_path, regulated(50), with_opf(qsts_config(steps=3)), [100, 150, 200])
    outputs, rows, _, _ = run(runner, QstsOPF(runner, runner.config))
    assert outputs[1].outcome.pf_status == "off_setpoint"
    row = rows[1]
    assert (row.opf_class, row.status) == ("C", "no_free_variable")
    assert row.state_id == outputs[1].outcome.state_id is not None
    assert [r.status for r in (rows[0], rows[2])] == ["fixed_feasible"] * 2


@pytest.mark.parametrize(
    ("rows_kw", "warmup", "expected"),
    [
        ([100.0, float("nan"), 150.0], 0, ["fixed_feasible", "live state unknown: live solve "
                                           "diverged", "live state unknown: unreachable"]),
        ([float("nan"), 100.0, 150.0, 200.0], 1, ["live state unknown: unreachable"] * 3),
    ],
    ids=["live_divergence", "warmup_failure"],
)  # fmt: skip
def test_an_unknown_live_state_records_why_no_opf_was_attempted(
    tmp_path: Path, rows_kw: list[float], warmup: int, expected: list[str]
) -> None:
    cfg = with_opf(qsts_config(steps=3, warmup=warmup))
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows_kw)
    outputs, rows, log, _ = run(runner, QstsOPF(runner, runner.config))
    assert log.failure is not None
    for o, r, want in zip(outputs, rows, expected, strict=True):
        if want == "fixed_feasible":
            assert r.status == want
            continue
        assert o.state is None
        assert (r.status, r.opf_class, r.state_id, r.result) == ("no_pf_label", "C", None, None)
        assert r.message is not None
        assert r.message.startswith(want), r.message
        assert r.costs is not None


def test_an_unverified_dispatch_is_kept_but_never_a_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unverified(*args: Any) -> Verification:
        return Verification(False, "forced", True, 0.0, 0.0, None)

    monkeypatch.setattr(opf_labeller, "Verification", unverified)
    runner, _, _ = build(tmp_path, regulated(50), with_opf(qsts_config(steps=2)), [100, 150])
    opf = QstsOPF(runner, runner.config)
    _, rows, _, _ = run(runner, opf)
    tables = opf.tables(rows)
    meta = tables["opf/opf_meta"].to_pylist()
    assert [(m["opf_status"], m["verified"], m["verify_reason"]) for m in meta] == [
        ("fixed_feasible", False, "forced")
    ] * 2
    assert tables["opf/opf_der"].num_rows == 0
    assert tables["opf/opf_node_results"].num_rows == 0


def test_sampled_costs_follow_the_source_row_not_the_output_index(tmp_path: Path) -> None:
    """Costs come from the trajectory's per-source-row stream: shortening the paths leaves the
    second path's costs unchanged (``s = r * T + j`` would shift them)."""
    costs = {}
    for steps in (3, 2):
        cfg = with_opf(qsts_config(steps=steps, starts=(0, 3)), {"costs": SAMPLED})
        runner, _, _ = build(tmp_path, regulated(50), cfg, [100] * 6, name=f"T{steps}")
        opf = QstsOPF(runner, runner.config)
        sid = runner.plan.scenario_key(0, 0, 1, 0)  # path 1, first output: source row 3
        costs[steps] = opf.labeller.costs_of(sid)
        rng = trajectory_input_rng(runner.seed, runner.net, runner.k, 1, 3, "opf_costs")
        assert costs[steps].c1[0] == pytest.approx(
            SAMPLED["source_c1"]["low"] + 0.25 * rng.random()
        )
    assert costs[3].c1[0] == costs[2].c1[0]
    assert costs[3].c2[0] == costs[2].c2[0]


# ===================================================================== contamination


def sabotage(runner: QstsRunner) -> None:
    """What a failing OPF or verification can leave in the label context: other taps, other
    loads, a static control mode and a solved point far from the label."""
    ctx = runner.label.ctx
    ctx.command("Transformer.reg.Taps=[1.0 1.1]")
    ctx.command("Load.ld.kW=5000")
    ctx.command("Set ControlMode=STATIC")
    ctx.solve()


def test_forced_opf_failures_leave_the_live_path_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Output 0: the OPF fails after wrecking the label context; output 1: verification raises;
    output 2: the static check moves a tap inside the label context. The live path, its clock,
    taps, source, set-points, state ids, frozen voltages and statuses, and the next live event
    are those of the run without OPF."""
    rows_kw = [600, 400, 100, 600, 900, 200]
    cfg = qsts_config(step_s=10, steps=6)
    base, _, _ = build(tmp_path, regulated(15), cfg, rows_kw, name="off")
    off, _, off_log, off_clocks = run(base, None)
    runner, _, _ = build(tmp_path, regulated(15), with_opf(cfg), rows_kw, name="on")
    opf = QstsOPF(runner, runner.config)
    j = {"n": -1}
    real_fixed, real_hold = OPFLabeller._fixed, opf_labeller.controls_hold

    def fixed(self: OPFLabeller, *args: Any) -> Any:
        if j["n"] == 0:
            sabotage(runner)
            raise RuntimeError("Ipopt: Restoration_Failed")
        return real_fixed(self, *args)

    def hold(ctx: Any, variant_id: str) -> bool:
        if j["n"] == 1:
            sabotage(runner)
            raise RuntimeError("verification raised")
        if j["n"] == 2:  # a tap the static check must move back
            ctx.command("Transformer.reg.Taps=[1.0 0.9]")
        return real_hold(ctx, variant_id)

    monkeypatch.setattr(OPFLabeller, "_fixed", fixed)
    monkeypatch.setattr(opf_labeller, "controls_hold", hold)
    real_label = QstsOPF.label

    def label(self: QstsOPF, output: QstsOutput) -> OPFRow:
        j["n"] = output.point.j
        return real_label(self, output)

    monkeypatch.setattr(QstsOPF, "label", label)
    on, rows, on_log, on_clocks = run(runner, opf)
    same_live_path(off, on)
    assert off_clocks == on_clocks
    assert off_log.failure == on_log.failure
    assert off_log.digest.hexdigest() == on_log.digest.hexdigest()
    assert len({o.outcome.state_id for o in off}) > 1  # the taps did move along the path
    assert [r.status for r in rows[:2]] == ["error", "error"]
    assert "Restoration_Failed" in (rows[0].message or "")
    assert "verification raised" in (rows[1].message or "")
    assert rows[2].verification is not None
    assert rows[2].verification.controls_hold is False  # the static check moved the tap
    assert all(r.state_id == o.outcome.state_id for r, o in zip(rows, on, strict=True))


def test_failures_after_a_divergence_match_the_run_without_opf(tmp_path: Path) -> None:
    rows_kw = [600.0, 100.0, float("nan"), 150.0]
    cfg = qsts_config(step_s=10, steps=4)
    base, _, _ = build(tmp_path, regulated(15), cfg, rows_kw, name="off")
    off, _, off_log, _ = run(base, None)
    runner, _, _ = build(tmp_path, regulated(15), with_opf(cfg), rows_kw, name="on")
    on, rows, on_log, _ = run(runner, QstsOPF(runner, runner.config))
    same_live_path(off, on)
    assert off_log.failure == on_log.failure is not None
    assert [r.status for r in rows[2:]] == ["no_pf_label"] * 2


# ===================================================================== datasets


def generate_both(tmp_path: Path, opf: dict[str, Any]) -> tuple[Path, Path]:
    out = {}
    for name, section in (("off", None), ("on", opf)):
        data = copy.deepcopy(qd.CONFIG)
        data["opf"] = section
        out[name] = tmp_path / name
        generate(GenerationConfig.model_validate(data), out[name], catalog=qd.catalog(tmp_path),
                 root=tmp_path)  # fmt: skip
    return out["off"], out["on"]


def test_a_qsts_opf_dataset_keeps_every_pf_table_and_reads_back(tmp_path: Path) -> None:
    off, on = generate_both(tmp_path, {})
    a, b = sorted_tables(off), sorted_tables(on)
    assert set(b) - set(a) == OPF_TABLES
    for name in a:
        assert a[name].equals(b[name]), name
    meta = read_table(on / "scenarios" / "scenario_meta")
    opf_meta = read_table(on / "opf" / "opf_meta")
    assert sorted(opf_meta["scenario_id"].to_pylist()) == sorted(meta["scenario_id"].to_pylist())
    state = dict(zip(meta["scenario_id"].to_pylist(), meta["state_id"].to_pylist(), strict=True))
    for row in opf_meta.to_pylist():
        assert row["opf_state_id"] == state[row["scenario_id"]]
    reader = DatasetReader(on)
    sid = opf_meta["scenario_id"][0].as_py()
    assert reader.rows("opf/opf_meta", [sid]).num_rows == 1


def test_opf_off_qsts_never_imports_casadi(tmp_path: Path) -> None:
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from gridfm_datakit_distr.config.schema import GenerationConfig\n"
        "from gridfm_datakit_distr.solve.executor import generate\n"
        "from tests.test_qsts_dataset import catalog\n"
        "root = Path(sys.argv[1])\n"
        "config = GenerationConfig.model_validate(json.loads(sys.argv[2]))\n"
        "generate(config, root / 'out', catalog=catalog(root), root=root)\n"
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'casadi', 'juliacall'}))\n"
    )
    for opf, expected in ((None, "[]"), ({}, "['casadi']")):
        data = copy.deepcopy(qd.CONFIG)
        data["opf"] = opf
        root = tmp_path / str(opf is None)
        root.mkdir()
        done = subprocess.run(
            [sys.executable, "-c", script, str(root), json.dumps(data)],
            capture_output=True, text=True, check=False, cwd=Path(__file__).parents[1],
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip().splitlines()[-1] == expected


def test_trips_and_voltage_controls_stay_refused_with_opf() -> None:
    for pv in ({"trip": {}}, {"volt_watt": {}}):
        data = copy.deepcopy(qd.CONFIG)
        data["opf"] = {}
        data["pv"] = {**data["pv"], **pv}
        with pytest.raises(ValueError, match="cannot both be set"):
            GenerationConfig.model_validate(data)
