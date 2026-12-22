"""The QSTS in-memory runner on catalog networks (B13 A07-A10).

The complete indexing fixture of the B13 plan on the IEEE European LV feeder:
``start_indices=[540, 560], W=2, T=8, d=60, h=1`` — 2 paths, 20 consumed input rows, 1,200
fixed ticks, 16 reported outputs in 6 parts of lengths 3,3,2,3,3,2. The minute-566 output
(``s=11``) is compared against the on-peak reference of
``test_profiles_catalog.py::test_european_lv_on_peak`` under matching source and load
settings.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig, LoadshapeLoads
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.prepare import customers_of, prepare_network
from gridfm_datakit_distr.scenarios.profiles import make_provider
from gridfm_datakit_distr.solve.pf_batch import prepare_options
from gridfm_datakit_distr.solve.qsts import QstsRunner
from gridfm_datakit_distr.variants.generate import generate_variant
from gridfm_datakit_distr.variants.perturbation import VariantSpec
from gridfm_datakit_distr.variants.targets import collect_targets

pytestmark = [pytest.mark.network_data]

ON_PEAK_S = 566 * 60
"""Minute 566 (09:26), the on-peak snapshot of test_european_lv_on_peak."""


def fixture_config(source_pu: float) -> dict[str, Any]:
    """The complete indexing fixture of the B13 plan (identity variant, fixed source).

    ``source_pu`` is the circuit's compiled source voltage: the comparison against
    test_european_lv_on_peak must run under matching source settings, and that test never
    touches the source (the ieee_eulv master sets ``pu=1.05``).
    """
    return {
        "dataset_name": "b13_clock",
        "networks": {"include": ["ieee_eulv"]},
        "variants": {
            "n_variants": 1,
            "line_length_scale": 1.0,
            "phase_reallocation_fraction": 0.0,
        },
        "loads": {"provider": "network_loadshapes", "same_timestamp": True},
        "pv": {"penetration": 0.0},
        "scenarios": {
            "mode": "qsts",
            "source_voltage_pu": source_pu,
            "source_unbalance": 0.0,
            "trajectories": {
                "start_indices": [540, 560],
                "warmup_steps": 2,
                "steps": 8,
                "input_step_s": 60,
                "output_step_s": 60,
            },
            "controls": {"mode": "time", "step_s": 1, "adaptive": False},
        },
        "opf": None,
        "settings": {"seed": 1, "chunk_size": 3, "residual_sample_rate": 1.0},
    }


def test_european_lv_indexing_fixture(network_master: Callable[[str], Path]) -> None:
    network_master("ieee_eulv")
    network = load_catalog().network("ieee_eulv")
    options = prepare_options(GenerationConfig.model_validate(fixture_config(1.0)))
    compiled = prepare_network(network, options)
    compiled.ctx.api.Vsources.First()
    source_pu = float(compiled.ctx.api.Vsources.PU())
    cfg = GenerationConfig.model_validate(fixture_config(source_pu))
    targets = collect_targets(compiled)
    result = generate_variant(
        network, targets, VariantSpec(cfg.variants, pv=cfg.pv), 1, 0, options=options
    )
    assert result.status == "ok", result.failures
    assert not result.script  # the identity variant edits nothing

    runner = QstsRunner(network, result, cfg, 0)
    plan = runner.plan
    assert plan.n_paths == 2
    assert plan.n_outputs == 16
    assert plan.consumed_input_rows == 20
    assert plan.fixed_ticks == 1200
    assert plan.part_lengths() == (3, 3, 2, 3, 3, 2)

    paths = runner.run()
    assert len(paths) == 2
    worst_gap = worst_kcl = 0.0
    for path in paths:
        assert path.failure is None
        assert not path.quarantined
        assert len(path.outputs) == 8
        for o in path.outputs:
            assert o.outcome.pf_status == "converged", o.outcome.pf.message
            assert o.outcome.origin == "qsts"
            assert o.outcome.v is not None
            assert o.frozen_gap_pu is not None
            worst_gap = max(worst_gap, o.frozen_gap_pu)
            assert o.outcome.n_off_setpoint == 0
            assert o.outcome.residual_rel is not None  # residual_sample_rate = 1.0
            worst_kcl = max(worst_kcl, o.outcome.residual_rel)
    assert worst_gap <= 1e-6  # the existing tolerance
    assert worst_kcl < 1e-6  # the snapshot runner's KCL bound
    print(f"\nmax frozen-vs-live gap over 16 outputs: {worst_gap:.3e} pu")
    print(f"max KCL residual (rel) over 16 outputs:  {worst_kcl:.3e}")

    # the minute-566 output: s = 11 -> r = 1, j = 3, source row 565
    out = paths[1].outputs[3]
    assert out.point.s == 11
    assert out.point.r == 1
    assert out.point.j == 3
    assert out.point.source_row == 565
    assert out.point.profile_time_s == ON_PEAK_S
    assert out.point.engine_time_s == (2 + 3 + 1) * 60
    assert out.point.chunk == 4
    assert out.point.offset == 0
    assert out.outcome.scenario_id == plan.scenario_key(0, 0, 1, 3)

    # the reference of test_european_lv_on_peak under matching source/load settings: the
    # provider's row 565 applied to a freshly prepared snapshot (source 1.0 pu, compiled
    # state — this feeder has no controls)
    prepared = prepare_network(network, options)
    assert float(prepared.ctx.api.Vsources.PU()) == pytest.approx(source_pu)
    customers = customers_of(prepared)
    provider = make_provider(
        LoadshapeLoads.model_validate({"provider": "network_loadshapes", "same_timestamp": True}),
        customers,
        network,
    )
    draw = provider.read_index(565)
    np.testing.assert_array_equal(out.outcome.load_p_w, draw.p_w)
    np.testing.assert_array_equal(out.outcome.load_q_var, draw.q_var)
    api = prepared.ctx.api
    for c, p, q in zip(customers, draw.p_w, draw.q_var, strict=True):
        api.Loads.Name(c.element.split(".", 1)[1])
        api.Loads.kW(float(p) / 1e3)
        api.Loads.kvar(float(q) / 1e3)
    # the source is left as compiled (source_pu), matching the QSTS run and the yearly sim
    assert prepared.ctx.solve().converged
    positions = prepared.ctx.ynode_positions(n.opendss_node for n in runner.model.nodes)
    v_ref = prepared.ctx.ynode_voltages()[positions]
    base = runner.model.base_v()
    assert out.outcome.v is not None
    gap_snapshot = float(np.abs(out.outcome.v - v_ref).max() / base.min())
    print(f"minute-566 frozen label vs on-peak snapshot reference: {gap_snapshot:.3e} pu")
    assert gap_snapshot < 1e-8  # the reference test's own tolerance

    # … and against the yearly simulation that test pins the snapshot to
    yearly = prepare_network(network, options)
    yearly.ctx.command("Set mode=yearly stepsize=1m number=1")
    yearly.ctx.command("Set time=(9,1500)")  # 09:25: the step solves at 09:26
    yearly.ctx.command("Solve")
    assert abs(yearly.ctx.api.Solution.DblHour() * 60 - 566) < 1e-9
    v_year = yearly.ctx.ynode_voltages()[positions]
    gap_yearly = float(np.abs(out.outcome.v - v_year).max() / base.min())
    print(f"minute-566 frozen label vs yearly simulation:          {gap_yearly:.3e} pu")
    assert gap_yearly < 1e-8


def test_european_lv_indexing_fixture_through_generate(
    network_master: Callable[[str], Path], tmp_path: Path
) -> None:
    """The same fixture as a dataset: 2 paths, 16 observations, 6 parts at ``chunk_size=3``,
    every planned output once with its keys and times (``s=11`` in part 4 at offset 0, not part
    ``11 // 3 = 3``), one ``trajectories/paths`` row per path, and the same files with one and
    with two workers."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from gridfm_datakit_distr.io.manifest import Manifest
    from gridfm_datakit_distr.io.reader import DatasetReader, read_table
    from gridfm_datakit_distr.model.ids import scenario_id
    from gridfm_datakit_distr.solve.executor import generate

    network_master("ieee_eulv")
    network = load_catalog().network("ieee_eulv")
    compiled = prepare_network(network, prepare_options(GenerationConfig.model_validate(
        fixture_config(1.0))))  # fmt: skip
    compiled.ctx.api.Vsources.First()
    data = fixture_config(float(compiled.ctx.api.Vsources.PU()))
    outs = []
    for processes in (1, 2):
        data["settings"]["num_processes"] = processes
        out = tmp_path / f"p{processes}"
        generate(GenerationConfig.model_validate(data), out)
        outs.append(out)
    one, two = outs
    manifest = Manifest.load(one)
    units = sorted(manifest.units.values(), key=lambda u: u.key)
    ranges = [(0, 0, 3), (1, 3, 6), (2, 6, 8), (3, 8, 11), (4, 11, 14), (5, 14, 16)]
    assert [(u.chunk, u.first, u.stop) for u in units] == ranges
    assert {u.status for u in manifest.units.values()} == {"done"}
    meta = read_table(one / "scenarios" / "scenario_meta")
    assert sorted(meta["scenario_id"].to_pylist()) == [scenario_id(0, 0, s) for s in range(16)]
    assert set(meta["pf_status"].to_pylist()) == {"converged"}
    assert set(meta["transition_status"].to_pylist()) == {"ok"}
    part4 = pq.read_table(one / "scenarios" / "scenario_meta" / "part-00000-0000-00004.parquet")
    first = part4.to_pylist()[0]
    assert first["scenario_id"] == scenario_id(0, 0, 11)
    assert (first["trajectory_id"], first["step_idx"]) == (1, 3)
    assert first["profile_time_s"] == ON_PEAK_S
    assert first["elapsed_s"] == 240
    paths = read_table(one / "trajectories" / "paths").to_pylist()
    assert sorted((p["trajectory_id"], p["start_index"], p["n_converged"]) for p in paths) == [
        (0, 540, 8), (1, 560, 8)]  # fmt: skip
    nodes = read_table(one / "scenarios" / "node_results")
    assert len(pc.unique(nodes["scenario_id"])) == 16
    assert DatasetReader(one).meta.num_rows == 16
    timings = {"t_solve_s", "t_extract_s"}
    files_one = sorted(p.relative_to(one) for p in one.rglob("*.parquet"))
    assert files_one == sorted(p.relative_to(two) for p in two.rglob("*.parquet"))
    for rel in files_one:
        a, b = pq.read_table(one / rel), pq.read_table(two / rel)
        drop = [c for c in a.column_names if c in timings]
        assert a.drop_columns(drop).equals(b.drop_columns(drop)), rel
