"""The exit gate of restartable QSTS datasets on the IEEE European LV indexing fixture
(``scripts/config/qsts_sample.yaml``: ``start_indices=[540, 560], W=2, T=8, C=3``, 16 outputs in
6 parts of lengths 3,3,2,3,3,2).

Sorted electrical values and keys agree for one and two workers, ``chunk_size`` 1, 3 and 8, and a
run interrupted mid-trajectory then resumed; every planned output has a unique key and a
traceable status; direct lookups of ``s=11`` (chunk 4, offset 0) and both partial tails (``s=7``
and ``s=15``), iteration, the factor graph, the Kron and positive-sequence views, statistics,
Croissant metadata, the dataset card and a temporal split all read the dataset.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.config.load import load_config
from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.io.sequences import path_outputs, sequence_windows
from gridfm_datakit_distr.io.temporal_splits import make_temporal_splits
from gridfm_datakit_distr.model.ids import scenario_id
from gridfm_datakit_distr.networks.cache import is_fetched
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.solve.qsts import QstsRunner
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset, kcl_residual
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve
from gridfm_datakit_distr.views.posseq_export import export_posseq
from tests.test_qsts_merge import sorted_tables

pytestmark = [pytest.mark.network_data]

SAMPLE = Path(__file__).parents[1] / "scripts" / "config" / "qsts_sample.yaml"
IDS = [scenario_id(0, 0, s) for s in range(16)]


def sample(**settings: Any) -> GenerationConfig:
    data = load_config(SAMPLE).model_dump(mode="json")
    data["scenarios"].pop("n_scenarios_per_variant")
    data["settings"].update(settings)
    return GenerationConfig.model_validate(data)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    catalog = load_catalog()  # network_master's check, for a module-scoped fixture
    if not is_fetched(catalog.source(catalog.network("ieee_eulv").source)):
        missing = "network data missing: run `gridfm_datakit_distr fetch epri_ieee`"
        if os.environ.get("DISTR_REQUIRE_NETWORK_DATA", "").lower() in {"1", "true", "yes"}:
            pytest.fail(missing)
        pytest.skip(missing)
    root = tmp_path_factory.mktemp("qsts_exit")
    out = {}
    for name, settings in {
        "c3": {"chunk_size": 3, "num_processes": 1},
        "c1": {"chunk_size": 1, "num_processes": 1},
        "c8": {"chunk_size": 8, "num_processes": 1},
        "c3_two_workers": {"chunk_size": 3, "num_processes": 2},
    }.items():
        generate(sample(**settings), root / name)
        out[name] = root / name
    # interrupted on path 1 at its fifth output (part 4 published as staged, part 5 not reached)
    real = QstsRunner.iter_path

    def iter_path(self: QstsRunner, r: int, log: Any) -> Any:
        for n, output in enumerate(real(self, r, log)):
            if r == 1 and n == 4:
                raise KeyboardInterrupt
            yield output

    resumed = root / "resumed"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(QstsRunner, "iter_path", iter_path)
        with pytest.raises(KeyboardInterrupt):
            generate(sample(chunk_size=3, num_processes=1), resumed)
    statuses = sorted((k, u.status) for k, u in Manifest.load(resumed).units.items())
    assert [s for _, s in statuses] == ["done"] * 3 + ["pending"] * 3
    generate(sample(chunk_size=3, num_processes=1), resumed)
    out["resumed"] = resumed
    return out


def test_every_run_holds_the_same_sorted_values_and_keys(runs: dict[str, Path]) -> None:
    reference = sorted_tables(runs["c3"])
    for name, root in runs.items():
        tables = sorted_tables(root)
        assert sorted(tables) == sorted(reference), name
        for table, data in tables.items():
            assert data.equals(reference[table]), (name, table)
    parts = {name: len(Manifest.load(root).units) for name, root in runs.items()}
    assert parts == {"c3": 6, "c1": 16, "c8": 2, "c3_two_workers": 6, "resumed": 6}


def test_every_planned_output_has_a_unique_key_and_status(runs: dict[str, Path]) -> None:
    meta = read_table(runs["c3"] / "scenarios" / "scenario_meta")
    assert sorted(meta["scenario_id"].to_pylist()) == IDS
    assert set(meta["pf_status"].to_pylist()) == {"converged"}
    assert set(meta["transition_status"].to_pylist()) == {"ok"}
    paths = read_table(runs["c3"] / "trajectories" / "paths").to_pylist()
    assert sorted((p["trajectory_id"], p["n_converged"]) for p in paths) == [(0, 8), (1, 8)]


@pytest.mark.parametrize("name", ["c3", "c1", "c8", "resumed"])
def test_lookups_iteration_and_views(runs: dict[str, Path], name: str, tmp_path: Path) -> None:
    root = runs[name]
    reader = DatasetReader(root)
    for s in (11, 7, 15):  # s=11: chunk 4 offset 0 at C=3; the tails of both paths
        sid = scenario_id(0, 0, s)
        meta = reader.rows("scenarios/scenario_meta", [sid])
        assert (meta["trajectory_id"][0].as_py(), meta["step_idx"][0].as_py()) == divmod(s, 8)
        assert reader.rows("scenarios/loads", [sid]).num_rows > 0
        assert reader.rows("scenarios/node_results", [sid]).num_rows > 0
    picked = [scenario_id(0, 0, s) for s in (11, 7, 15)]
    on_peak = None
    for sc in reader.scenarios(picked):
        solved = kron_solve(kron_reduce(sc))
        assert solved.max_dv_pu is not None
        if sc.scenario_id == picked[0]:
            on_peak = sc
    assert on_peak is not None
    for g in FactorGraphDataset(root, scenario_ids=picked):
        assert kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu).backward() <= 1e-6
    exported = export_posseq(root, tmp_path / "posseq")
    assert sum(sum(e.statuses.values()) for e in exported) == 16


def test_statistics_metadata_card_windows_and_temporal_split(runs: dict[str, Path]) -> None:
    root = runs["c3"]
    cli = CliRunner()
    for command in (["stats", str(root)], ["croissant", str(root)]):
        result = cli.invoke(app, command)
        assert result.exit_code == 0, result.output
    card = (root / "README.md").read_text(encoding="utf-8")
    assert "## Trajectories" in card
    assert "| `ieee_eulv` | 2 of 2 | 16 of 16 | 0 | 0 |" in card
    meta = read_table(root / "scenarios" / "scenario_meta")
    path = path_outputs(meta, "ieee_eulv/v0000", 1)
    assert path["step_idx"].to_pylist() == list(range(8))
    assert path["profile_time_s"].to_pylist()[3] == 566 * 60
    windows = sequence_windows(meta, 4)
    assert len(windows) == 2 * (8 - 4 + 1)
    assert all(np.diff(w).tolist() == [1, 1, 1] for w in windows)
    # paths [540, 550) and [560, 570) in minutes: two groups, cut between them
    table, report = make_temporal_splits(root, cutoffs_s=(555 * 60, 555 * 60))
    assert (report.n_paths, report.n_groups, report.crossing_paths) == (2, 2, 0)
    by_split: dict[str, list[int]] = {}
    for row in table.to_pylist():
        by_split.setdefault(row["split"], []).append(row["s"])
    assert by_split == {"train": list(range(8)), "test": list(range(8, 16))}


# ===================================================================== OPF labels of trajectories


def sample_opf(**trajectories: Any) -> GenerationConfig:
    data = sample(chunk_size=3, num_processes=1).model_dump(mode="json")
    data["opf"] = {}
    data["scenarios"].pop("n_scenarios_per_variant")
    data["scenarios"]["trajectories"].update(trajectories)
    return GenerationConfig.model_validate(data)


@pytest.fixture(scope="module")
def opf_run(runs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("qsts_exit_opf") / "on"
    generate(sample_opf(), root)
    return root


def test_opf_labels_leave_every_pf_table_unchanged(runs: dict[str, Path], opf_run: Path) -> None:
    """OPF off vs on: every stored PF, state, variant and trajectory table is identical; the OPF
    adds its three tables with one row per planned output, each at that output's state."""
    off, on = sorted_tables(runs["c3"]), sorted_tables(opf_run)
    assert set(on) - set(off) == {"opf/opf_meta", "opf/opf_der", "opf/opf_node_results"}
    for name in off:
        assert on[name].equals(off[name]), name
    meta = read_table(opf_run / "scenarios" / "scenario_meta")
    state = dict(zip(meta["scenario_id"].to_pylist(), meta["state_id"].to_pylist(), strict=True))
    rows = read_table(opf_run / "opf" / "opf_meta").to_pylist()
    assert sorted(r["scenario_id"] for r in rows) == IDS
    assert all(r["opf_state_id"] == state[r["scenario_id"]] for r in rows)
    statuses = {(r["opf_status"], r["opf_class"], r["verified"]) for r in rows}
    assert statuses <= {("fixed_feasible", "A", True), ("no_free_variable", "B", None)}
    labels = sum(r["opf_status"] == "fixed_feasible" for r in rows)
    nodes = read_table(opf_run / "opf" / "opf_node_results")
    assert nodes.num_rows == labels * read_table(opf_run / "variants" / "nodes").num_rows


def test_opf_dataset_reads_summarises_and_merges(opf_run: Path, tmp_path: Path) -> None:
    from gridfm_datakit_distr.io.merge import merge
    from gridfm_datakit_distr.stats.compute import summary
    from tests.test_qsts_merge import same_as_fresh

    s = summary(opf_run).opf["ieee_eulv"]
    assert sum(s.statuses.values()) == 16
    assert s.verified_false == 0
    reader = DatasetReader(opf_run)
    for sid in (IDS[7], IDS[11], IDS[15]):
        assert reader.rows("opf/opf_meta", [sid]).num_rows == 1
    first = tmp_path / "first"
    generate(sample_opf(start_indices=[540]), first)
    merge([first, opf_run], tmp_path / "merged")
    same_as_fresh(tmp_path / "merged", opf_run)


def test_qsts_labels_match_the_snapshot_nlp_on_the_same_frozen_inputs() -> None:
    """Every ``fixed_feasible`` QSTS label against the existing snapshot NLP built at the same
    state and solved from the same frozen inputs: the same voltages, objective and verification."""
    from gridfm_datakit_distr.networks.prepare import load_network
    from gridfm_datakit_distr.opf.verify import verify
    from gridfm_datakit_distr.solve.pf_batch import prepare_options
    from gridfm_datakit_distr.solve.qsts import PathLog
    from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
    from gridfm_datakit_distr.variants.generate import generate_variant
    from gridfm_datakit_distr.variants.perturbation import VariantSpec
    from gridfm_datakit_distr.variants.targets import collect_targets

    cfg = sample_opf()
    network, options = load_catalog().network("ieee_eulv"), prepare_options(cfg)
    targets = collect_targets(load_network(network, options))
    spec = VariantSpec(cfg.variants, pv=cfg.pv)
    variant = generate_variant(network, targets, spec, cfg.settings.seed, 0, options=options,
                               keep_prepared=False)  # fmt: skip
    runner = QstsRunner(network, variant, cfg, 0)
    opf = QstsOPF(runner, cfg)
    z = np.zeros(0)
    base = runner.model.base_v()
    compared = 0
    for r in range(runner.plan.n_paths):
        for output in runner.iter_path(r, PathLog()):
            row, o = opf.label(output), output.outcome
            if row.status != "fixed_feasible":
                continue
            assert row.result is not None
            assert row.costs is not None
            assert o.state_id is not None
            problem = opf.labeller._problem(o.state_id, row.costs.export_split)
            own_p = o.native_p_w if o.native_p_w is not None else z
            own_q = o.native_q_var if o.native_q_var is not None else z
            nlp = problem.solve(
                source_v_pu=o.source_v_pu, load_p_w=o.load_p_w, load_q_var=o.load_q_var,
                pv_p_avail_w=z, pv_s_rated_va=z, costs=row.costs, pv_q_max_var=z, bess_p_w=z,
                dg_p_max_w=z, source_u2=o.source_u2, source_u2_angle_rad=o.source_u2_angle_rad,
                wind_p_avail_w=z, wind_s_rated_va=z, wind_q_max_var=z, dg_s_rated_va=z,
                dg_q_max_var=z, bess_q_max_var=z, bess_s_rated_va=z, p_fixed_w=own_p,
                q_fixed_var=own_q,
            )  # fmt: skip
            assert nlp.status == "Solve_Succeeded"
            check = verify(runner.label.ctx, opf.labeller.runner.state_model(o.state_id),
                           problem.bounds, nlp)  # fmt: skip
            assert check.verified
            assert float(np.max(np.abs(nlp.v - row.result.v) / base)) < 1e-8
            assert nlp.objective == pytest.approx(row.result.objective, rel=1e-8)
            compared += 1
    assert compared > 0
