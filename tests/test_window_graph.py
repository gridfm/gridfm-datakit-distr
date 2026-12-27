"""Engine-free sequence and multi-period planned-window views (``views/window_graph.py``)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import SPLIT_SCHEMA, make_temporal_splits
from gridfm_datakit_distr.model.ids import scenario_id
from gridfm_datakit_distr.scenarios.storage import J_PER_KWH
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views.factor_graph import kcl_residual
from gridfm_datakit_distr.views.window_graph import SequenceGraphDataset, WindowGraphDataset
from tests.test_qsts_plans_generate import DEFAULT_PLANS, plan_config
from tests.test_qsts_storage_dataset import catalog


@pytest.fixture(scope="module")
def planned_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("casadi")
    root = tmp_path_factory.mktemp("window_graph")
    cat = catalog(root)
    # Non-overlapping trajectories: [40, 46) and [50, 56) (W=2, T=4, d=900 s)
    cfg = GenerationConfig.model_validate(
        plan_config(start_indices=[40, 50], steps=4, plans=DEFAULT_PLANS)
    )
    out = root / "out"
    generate(cfg, out, catalog=cat, root=root)
    return out


def copied(dataset: Path, tmp_path: Path) -> Path:
    root = tmp_path / "copy"
    shutil.copytree(dataset, root)
    return root


def first_part(root: Path, table: str) -> Path:
    """The ``plans/<table>`` part of trajectory 0."""
    return next((root / "plans" / table).glob("*-r00000-*.parquet"))


def test_sequence_graph_dataset_respects_temporal_splits(planned_dataset: Path) -> None:
    splits, report = make_temporal_splits(planned_dataset, cutoffs_s=(47 * 900, 49 * 900))
    assert report.n_groups == 2

    train_seq = SequenceGraphDataset(
        planned_dataset, length=2, stride=2, splits=splits, split="train"
    )
    test_seq = SequenceGraphDataset(
        planned_dataset, length=2, stride=2, splits=splits, split="test"
    )
    assert len(train_seq) == 2  # steps [0,1] and [2,3] of trajectory 0
    assert len(test_seq) == 2  # steps [0,1] and [2,3] of trajectory 1

    first = train_seq[0]
    assert len(first) == 2
    assert [g.trajectory_id for g in first] == [0, 0]
    assert [g.step_idx for g in first] == [0, 1]
    assert [g.duration_s for g in first] == [900, 900]
    for g in first:
        assert g.v_pf_pu is not None
        assert kcl_residual(g, g.v_pf_pu, g.p0_pu, g.q0_pu).backward() <= 1e-6

    # OPF task works too
    opf_seq = SequenceGraphDataset(
        planned_dataset, length=2, task="opf", splits=splits, split="train"
    )
    assert len(opf_seq) == 3  # steps [0,1], [1,2], [2,3]
    assert all(g.opf is not None for g in opf_seq[0])


def test_window_graph_dataset_aligns_plans_with_factor_graphs_and_splits(
    planned_dataset: Path,
) -> None:
    ds = WindowGraphDataset(planned_dataset)
    assert len(ds) == 2
    w0 = ds[0]
    assert w0.run_id == "arb"
    assert w0.trajectory_id == 0
    assert w0.horizon == 4
    assert w0.plan_verified is True
    assert w0.replay_status == "ok"
    assert len(w0.graphs) == 4
    assert [g.step_idx for g in w0.graphs] == [0, 1, 2, 3]
    assert w0.dt_s.tolist() == [900.0] * 4
    assert w0.p_pu.shape == (4, w0.unit_device.size)
    assert w0.q_pu.shape == (4, w0.unit_device.size)
    assert w0.e_planned_j.shape == (5, w0.storage_device.size)
    # Cyclic storage starting at 5 kWh
    assert w0.e_planned_j[0, 0] == pytest.approx(5.0 * J_PER_KWH)
    assert w0.e_planned_j[-1, 0] == pytest.approx(w0.e_planned_j[0, 0], abs=1e-4 * J_PER_KWH)

    # Split filtering keeps only windows whose H periods are all in the split
    splits, _ = make_temporal_splits(planned_dataset, cutoffs_s=(47 * 900, 49 * 900))
    train_w = WindowGraphDataset(planned_dataset, splits=splits, split="train")
    test_w = WindowGraphDataset(planned_dataset, splits=splits, split="test")
    assert [w.trajectory_id for w in train_w] == [0]
    assert [w.trajectory_id for w in test_w] == [1]

    # A partial split missing one period excludes that window (no partial-window leakage)
    partial = pa.table(
        {
            "network_id": ["t/q"] * 3,
            "variant_idx": pa.array([0, 0, 0], pa.int32()),
            "s": pa.array([0, 1, 2], pa.int32()),
            "scenario_id": pa.array([scenario_id(0, 0, s) for s in range(3)], pa.int64()),
            "split": ["train", "train", "train"],
        },
        schema=SPLIT_SCHEMA,
    )
    assert len(WindowGraphDataset(planned_dataset, splits=partial, split="train")) == 0
    assert len(WindowGraphDataset(planned_dataset, run_id="other")) == 0


@pytest.mark.parametrize("view", ["sequence", "window"])
def test_a_table_of_several_splits_needs_a_named_split(planned_dataset: Path, view: str) -> None:
    """Pooling a table's train and test rows would let one item hold steps of both: refused; a
    table of one split, or a named split, is accepted."""
    table, _ = make_temporal_splits(planned_dataset, cutoffs_s=(47 * 900, 49 * 900))

    def build(**kw: Any) -> SequenceGraphDataset | WindowGraphDataset:
        if view == "sequence":
            return SequenceGraphDataset(planned_dataset, 2, **kw)
        return WindowGraphDataset(planned_dataset, **kw)

    with pytest.raises(ValueError, match=r"pass split="):
        build(splits=table)
    train = table.filter(pc.equal(table["split"], pa.scalar("train")))
    assert len(build(splits=train)) == len(build(splits=table, split="train")) > 0


@pytest.mark.parametrize("table", ["window_steps", "window_actions", "window_energy"])
def test_a_missing_plan_row_is_refused_not_read_as_zero(
    planned_dataset: Path, tmp_path: Path, table: str
) -> None:
    """One row less in the verified first window (its first period, the first unit's action in
    it, the first storage unit's initial energy): ``ValueError`` at construction."""
    root = copied(planned_dataset, tmp_path)
    part = first_part(root, table)
    pq.write_table(pq.read_table(part).slice(1), part)
    with pytest.raises(ValueError, match=table):
        WindowGraphDataset(root)


def test_a_verified_window_without_its_energy_rows_is_refused(
    planned_dataset: Path, tmp_path: Path
) -> None:
    root = copied(planned_dataset, tmp_path)
    part = first_part(root, "window_energy")
    pq.write_table(pq.read_table(part).slice(0, 0), part)
    with pytest.raises(ValueError, match="coupled storage elements"):
        WindowGraphDataset(root)
