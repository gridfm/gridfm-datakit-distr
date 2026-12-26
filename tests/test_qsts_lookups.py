"""Every lookup of a QSTS dataset uses the trajectory plan's part layout, not ``s // chunk_size``.

The fixture is the regulated feeder of :mod:`tests.test_qsts_dataset` with ``R=2, T=7, C=3``:
``ceil(R*T/C) = 5`` but each path is cut on its own into parts ``3, 3, 1`` (6 parts), so the
snapshot arithmetic misplaces every output of path 1 (``s=7`` lies in chunk 3, not 2).
"""

from __future__ import annotations

import copy
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.layout import PartLayout
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import UNIT_TABLES, DatasetReader
from gridfm_datakit_distr.model.ids import scenario_id
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views.factor_graph import FactorGraphDataset, kcl_residual
from gridfm_datakit_distr.views.kron import kron_reduce, kron_solve
from gridfm_datakit_distr.views.posseq_export import export_posseq
from tests.test_qsts_dataset import CONFIG, _diverge, catalog

T, C = 7, 3


def config_t7(**settings: object) -> GenerationConfig:
    data = copy.deepcopy(CONFIG)
    data["scenarios"]["trajectories"]["steps"] = T
    data["settings"].update(settings)
    return GenerationConfig.model_validate(data)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("qsts_t7")
    generate(config_t7(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def test_the_layout_is_the_plans() -> None:
    layout = PartLayout.of(config_t7().model_dump(mode="json"))
    assert layout.n_chunks == 6  # not ceil(14 / 3) = 5
    assert [layout.chunk(s) for s in range(14)] == [0, 0, 0, 1, 1, 1, 2, 3, 3, 3, 4, 4, 4, 5]
    assert layout.path_chunks() == (0, 3)
    snapshot = {"scenarios": {"n_scenarios_per_variant": 14}, "settings": {"chunk_size": 3}}
    assert PartLayout.of(snapshot).n_chunks == 5
    assert [PartLayout.of(snapshot).chunk(s) for s in (6, 7, 13)] == [2, 2, 4]


def test_direct_lookup_of_every_output_and_both_tails(dataset: Path) -> None:
    reader = DatasetReader(dataset)
    names = sorted(p.name for p in (dataset / "scenarios" / "scenario_meta").glob("*.parquet"))
    assert names == [f"part-00000-0000-{c:05d}.parquet" for c in range(6)]
    for s in (6, 7, 13, 2, 0, 10):  # tails of both paths, then the rest out of order
        sid = scenario_id(0, 0, s)
        meta = reader.rows("scenarios/scenario_meta", [sid])
        assert meta["scenario_id"].to_pylist() == [sid]
        assert (meta["trajectory_id"][0].as_py(), meta["step_idx"][0].as_py()) == divmod(s, T)
        nodes = reader.rows("scenarios/node_results", [sid])
        assert set(nodes["scenario_id"].to_pylist()) == {sid}
        for table in UNIT_TABLES:
            if (dataset / table).is_dir():
                rows = reader.rows(table, [sid])
                assert set(rows["scenario_id"].to_pylist()) <= {sid}
    ids = [scenario_id(0, 0, s) for s in (13, 0, 7, 6)]  # non-monotone, across parts
    got = reader.rows("scenarios/scenario_meta", ids)
    assert sorted(got["scenario_id"].to_pylist()) == sorted(ids)


def test_iteration_views_and_export_on_the_tails(dataset: Path, tmp_path: Path) -> None:
    reader = DatasetReader(dataset)
    tails = [scenario_id(0, 0, s) for s in (6, 13, 7)]
    seen = []
    for sc in reader.scenarios(tails):
        seen.append(sc.scenario_id)
        assert sc.v is not None
        reduced = kron_reduce(sc)
        solved = kron_solve(reduced)
        assert solved.max_dv_pu is not None
        assert solved.max_dv_pu < 0.05
    assert seen == tails
    graphs = FactorGraphDataset(dataset, scenario_ids=tails)
    assert len(graphs) == 3
    for g in graphs:
        assert kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu).backward() <= 1e-6
        assert g.trajectory_id is not None
        assert g.step_idx is not None
        assert g.elapsed_s == (g.step_idx + 1) * 60
        assert g.duration_s == 60
    # Split-aware sequence windows stay inside each split and refuse split= alone on QSTS
    from gridfm_datakit_distr.evaluation import SPLIT_SCHEMA, make_temporal_splits
    from gridfm_datakit_distr.io.sequences import dataset_windows

    with pytest.raises(ValueError, match="make_temporal_splits"):
        dataset_windows(dataset, 3, split="train")
    with pytest.raises(ValueError, match="make_temporal_splits"):
        FactorGraphDataset(dataset, split="train")

    # With T=7 and start_indices=[0, 6], W=1, paths [0, 8) and [6, 14) overlap into one group
    splits_all, report = make_temporal_splits(dataset, cutoffs_s=(900, 900), allow_empty=True)
    assert report.n_groups == 1
    assert len(dataset_windows(dataset, 3, stride=2, splits=splits_all, split="train")) == 6

    # An explicit per-path split table isolates windows per split cleanly
    per_path = pa.table(
        {
            "network_id": ["t/q"] * (2 * T),
            "variant_idx": pa.array([0] * (2 * T), pa.int32()),
            "s": pa.array(list(range(2 * T)), pa.int32()),
            "scenario_id": pa.array([scenario_id(0, 0, s) for s in range(2 * T)], pa.int64()),
            "split": ["train"] * T + ["test"] * T,
        },
        schema=SPLIT_SCHEMA,
    )
    train_wins = dataset_windows(dataset, 3, stride=2, splits=per_path, split="train")
    test_wins = dataset_windows(dataset, 3, stride=2, splits=per_path, split="test")
    assert len(train_wins) == 3  # path 0 steps 0..6: [0,1,2], [2,3,4], [4,5,6]
    assert len(test_wins) == 3  # path 1 steps 0..6
    assert {int(x) for w in train_wins for x in w}.isdisjoint(
        {int(x) for w in test_wins for x in w}
    )
    loaded = FactorGraphDataset(dataset, splits=per_path, split="train")
    assert [g.step_idx for g in loaded.load(train_wins[0].tolist())] == [0, 1, 2]
    assert all(g.trajectory_id == 0 for g in loaded.load(train_wins[0].tolist()))

    exported = export_posseq(dataset, tmp_path / "posseq")
    assert (
        sum(e.scenarios for e in exported)
        + sum(n for e in exported for k, n in e.statuses.items() if k != "converged")
        == 2 * T
    )


def test_a_dropped_unit_row_is_refused_and_unreachable_outputs_are_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 1 diverges at its second output: its later outputs are unreachable (null source, no
    unit rows) and read cleanly; a load row dropped from a drawn output is refused."""
    _diverge(monkeypatch, {1: 180})
    out = tmp_path / "out"
    generate(config_t7(), out, catalog=catalog(tmp_path), root=tmp_path)
    monkeypatch.undo()
    reader = DatasetReader(out)
    meta = reader.rows("scenarios/scenario_meta", [scenario_id(0, 0, s) for s in range(7, 14)])
    steps, transitions = meta["step_idx"].to_pylist(), meta["transition_status"].to_pylist()
    status = dict(zip(steps, transitions, strict=True))
    assert status == {0: "ok", 1: "diverged", **dict.fromkeys(range(2, 7), "unreachable")}
    unreachable = [scenario_id(0, 0, s) for s in range(9, 14)]
    assert reader.rows("scenarios/loads", unreachable).num_rows == 0
    drawn = scenario_id(0, 0, 8)  # diverged: inputs kept, source_v_pu present
    assert reader.rows("scenarios/loads", [drawn]).num_rows == 3
    part = out / "scenarios" / "loads" / "part-00000-0000-00003.parquet"
    rows = pq.read_table(part)
    keep = pc.invert(
        pc.and_(pc.equal(rows["scenario_id"], drawn), pc.equal(rows["element_idx"],
                rows.filter(pc.equal(rows["scenario_id"], drawn))["element_idx"][0]))
    )  # fmt: skip
    pq.write_table(rows.filter(keep), part)
    with pytest.raises(ValueError, match="has no scenarios/loads row"):
        DatasetReader(out).rows("scenarios/loads", [drawn])


def test_unit_and_manifest_chunks_agree(dataset: Path) -> None:
    manifest = Manifest.load(dataset)
    layout = PartLayout.of(manifest.config)
    for unit in manifest.units.values():
        assert {layout.chunk(s) for s in range(unit.first, unit.stop)} == {unit.chunk}
    assert schema.TRAJECTORY_PATHS.names[0] == "network_id"
    paths = pa.concat_tables(
        pq.read_table(p) for p in sorted((dataset / "trajectories" / "paths").glob("*.parquet"))
    )
    assert paths["trajectory_id"].to_pylist() == [0, 1]
