"""Temporal splits: overlap groups formed on all trajectories before any output is masked, cut
whole at chronological cutoffs, siblings sharing source rows kept out of training.

A synthetic dataset (only the tables the split reads), ``d = 60 s``, ``W = 1``, ``T = 4``: a
trajectory starting at row ``a`` covers rows ``[a, a + 5)``. Networks ``n/a`` and ``n/b`` share a
series (one catalog group), ``n/c`` has its own.

- ``n/a`` (variants 0 and 1): starts 0, 3, 6 (one group by transitivity: 0-3 and 3-6 overlap,
  0 and 6 do not), 20, 40, 44 (one group);
- ``n/b``: starts 9 (joins the ``n/a`` group [0, 14) across networks) and 30;
- ``n/c``: starts 0, 10, 15, 21, all apart.

Path 3 of ``n/a`` variant 0 has no converged output: it still bridges 0 and 6.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.splits import REGIMES, SPLIT_SCHEMA, make_splits
from gridfm_datakit_distr.io.temporal_splits import (
    TEMPORAL_REGIMES,
    make_temporal_splits,
    overlap_groups,
)
from gridfm_datakit_distr.model.ids import scenario_id

T, W, D = 4, 1, 60
STARTS = {
    ("n/a", 0): [0, 3, 6, 20, 40, 44],
    ("n/a", 1): [0, 3, 6, 20, 40, 44],
    ("n/b", 0): [9, 30],
    ("n/c", 0): [0, 10, 15, 21],
}
INDEX = {"n/a": 0, "n/b": 1, "n/c": 2}
GROUPS = {"n/a": "g", "n/b": "g"}
FAILED = ("n/a", 0, 1)  # the path starting at 3


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("temporal")
    paths, meta = [], []
    for (n, k), starts in STARTS.items():
        variant = f"{n}/v{k:04d}"
        for r, a in enumerate(starts):
            ids = {"network_id": n, "variant_id": variant, "trajectory_id": r}
            paths.append({**ids, "start_index": a, "warmup_steps": W, "steps": T,
                          "input_step_s": D, "output_step_s": D})  # fmt: skip
            for j in range(T):
                status = "error" if (n, k, r) == FAILED else "converged"
                meta.append({"scenario_id": scenario_id(INDEX[n], k, r * T + j), "network_id": n,
                             "variant_id": variant, "trajectory_id": r, "pf_status": status,
                             "der_penetration": 0.0})  # fmt: skip
    for table, rows in (("trajectories/paths", paths), ("scenarios/scenario_meta", meta)):
        (root / table).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), root / table / "part-00000-0000-00000.parquet")
    Manifest.create(root, config={}, versions={})  # not a QSTS config: publication not checked
    return root


def starts_of(table: pa.Table, split: str) -> dict[tuple[str, int], list[int]]:
    """The start rows of the trajectories with an output in ``split``."""
    found: dict[tuple[str, int], set[int]] = {}
    for row in table.to_pylist():
        if row["split"] == split:
            r = row["s"] // T
            key = (row["network_id"], row["variant_idx"])
            found.setdefault(key, set()).add(STARTS[key][r])
    return {key: sorted(v) for key, v in sorted(found.items())}


def test_overlap_groups_are_transitive_per_series() -> None:
    intervals = {("x", "v", r): ("s", a, a + 5) for r, a in enumerate([0, 3, 6, 20, 25])}
    intervals[("y", "v", 0)] = ("t", 0, 5)  # another series: never with x
    group = overlap_groups(intervals)
    assert group[("x", "v", 0)] == group[("x", "v", 1)] == group[("x", "v", 2)]
    assert len({group[("x", "v", 3)], group[("x", "v", 4)], group[("x", "v", 0)]}) == 3  # touching
    assert group[("y", "v", 0)] not in {group[("x", "v", r)] for r in range(5)}


def test_a_path_reporting_every_m_rows_covers_w_plus_m_t_rows() -> None:
    """Reporting every ``M`` input rows, a path covers ``W + M*T`` source rows."""
    from gridfm_datakit_distr.io.temporal_splits import _intervals

    path = {"network_id": "n/a", "variant_id": "n/a/v0000", "trajectory_id": 0,
            "start_index": 10, "warmup_steps": W, "steps": T, "input_step_s": D,
            "output_step_s": 3 * D}  # fmt: skip
    (interval,) = _intervals([path], {}).values()
    assert interval == ("n/a", 10 * D, (10 + W + 3 * T) * D)


def test_temporal_split_cuts_whole_groups(dataset: Path) -> None:
    table, report = make_temporal_splits(dataset, cutoffs_s=(17 * D, 38 * D), groups=GROUPS)
    assert table.schema == SPLIT_SCHEMA
    # the a/b group [0, 14) ends before t1, the failed path's outputs alone dropped
    assert starts_of(table, "train") == {("n/a", 0): [0, 6], ("n/a", 1): [0, 3, 6],
                                         ("n/b", 0): [9], ("n/c", 0): [0, 10]}  # fmt: skip
    assert starts_of(table, "val") == {("n/a", 0): [20], ("n/a", 1): [20], ("n/b", 0): [30],
                                       ("n/c", 0): [21]}  # fmt: skip
    assert starts_of(table, "test") == {("n/a", 0): [40, 44], ("n/a", 1): [40, 44]}
    assert report.n_paths == 18
    # a/b: [0,14) [20,25) [30,35) [40,49); c: four apart
    assert report.n_groups == 8
    assert (report.crossing_paths, report.crossing_outputs) == (1, T)  # c starting at 15
    assert report.unlabelled_outputs == T
    assert report.conflicting == ()


def test_groups_are_formed_before_failures_are_masked(dataset: Path) -> None:
    """A cutoff at 5.5 rows: the group [0, 14) crosses it and goes whole, the 0-start paths
    included, though without the failed bridge path [3, 8) they would end at row 5, before it."""
    table, report = make_temporal_splits(dataset, cutoffs_s=(330, 38 * D), groups=GROUPS)
    assert ("n/a", 0) not in starts_of(table, "train")
    assert starts_of(table, "train") == {("n/c", 0): [0]}
    assert report.crossing_paths == 7  # a: 0, 3, 6 in both variants and b: 9
    assert report.unlabelled_outputs == 0  # the failed path went with its group


def test_held_out_feeders_exclude_siblings_sharing_source_rows(dataset: Path) -> None:
    table, report = make_temporal_splits(
        dataset, "temporal_held_out_feeders", cutoffs_s=(17 * D, 17 * D),
        test_networks=["n/b"], groups=GROUPS,
    )  # fmt: skip
    assert starts_of(table, "test") == {("n/b", 0): [9, 30]}
    assert sorted(report.conflicting) == sorted(
        ("n/a", f"n/a/v{k:04d}", r) for k in (0, 1) for r in (0, 1, 2)
    )
    assert report.conflicting_outputs == 6 * T
    assert starts_of(table, "train") == {("n/c", 0): [0, 10]}
    assert starts_of(table, "val")[("n/a", 0)] == [20, 40, 44]
    # without the catalog group, n/a and n/b are separate series: no conflict
    _, alone = make_temporal_splits(
        dataset, "temporal_held_out_feeders", cutoffs_s=(17 * D, 17 * D), test_networks=["n/b"]
    )
    assert alone.conflicting == ()


def test_empty_parts_are_refused_unless_allowed(dataset: Path) -> None:
    with pytest.raises(ValueError, match="empty train split"):
        make_temporal_splits(dataset, cutoffs_s=(0, 0))
    table, _ = make_temporal_splits(dataset, cutoffs_s=(0, 0), allow_empty=True)
    assert set(table["split"].to_pylist()) == {"test"}
    with pytest.raises(ValueError, match="test_networks"):
        make_temporal_splits(dataset, "temporal_held_out_feeders")
    with pytest.raises(ValueError, match="t1 <= t2"):
        make_temporal_splits(dataset, cutoffs_s=(10, 0))


def test_default_cutoffs_follow_the_fractions(dataset: Path) -> None:
    _, report = make_temporal_splits(dataset, groups=GROUPS, allow_empty=True)
    span = 49 * D  # rows 0 to 49
    assert report.cutoffs_s == (round(0.70 * span), round(0.85 * span))


def test_the_snapshot_regimes_are_unchanged(dataset: Path) -> None:
    assert not set(TEMPORAL_REGIMES) & set(REGIMES)
    assert len(REGIMES) == 6
    with pytest.warns(UserWarning, match="make_temporal_splits"):
        table = make_splits(dataset, "in_distribution", allow_empty=True)  # key-local hash
    assert table.num_rows == 18 * T - T


def test_temporal_splits_exported_from_evaluation_and_guard_default_select(
    tmp_path: Path, dataset: Path
) -> None:
    import gridfm_datakit_distr.evaluation as evaluation
    from gridfm_datakit_distr.io.splits import select_scenarios

    assert evaluation.make_temporal_splits is not None
    assert evaluation.TEMPORAL_REGIMES == TEMPORAL_REGIMES
    assert hasattr(evaluation, "TemporalSplitReport")

    class _StubReader:
        root = dataset

    with pytest.raises(ValueError, match="make_temporal_splits"):
        select_scenarios(_StubReader(), "pf", splits=None, split="train")  # type: ignore[arg-type]


def test_cli_splits_supports_temporal_regimes(tmp_path: Path, dataset: Path) -> None:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app
    from gridfm_datakit_distr.io.manifest import Manifest
    from gridfm_datakit_distr.io.splits import read_splits

    root = tmp_path / "ds"
    for rel in ("trajectories/paths", "scenarios/scenario_meta"):
        (root / rel).mkdir(parents=True)
        for src in (dataset / rel).glob("*.parquet"):
            (root / rel / src.name).write_bytes(src.read_bytes())
    (root / "catalog").mkdir()
    pq.write_table(
        pa.Table.from_pylist([{"network_id": n, "source": "local"} for n in INDEX]),
        root / "catalog" / "networks.parquet",
    )
    Manifest.create(root, config={}, versions={})
    runner = CliRunner()
    out = tmp_path / "temporal.parquet"
    res = runner.invoke(
        app,
        [
            "splits",
            str(root),
            "--regime",
            "temporal",
            "--cutoffs",
            str(17 * D),
            str(38 * D),
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "temporal (pf):" in res.output
    assert "overlap group" in res.output
    assert read_splits(out).num_rows > 0

    res_ho = runner.invoke(
        app,
        [
            "splits",
            str(root),
            "--regime",
            "temporal_held_out_feeders",
            "--cutoffs",
            str(17 * D),
            str(17 * D),
            "--test-network",
            "n/b",
        ],
    )
    assert res_ho.exit_code == 0, res_ho.output
    assert "temporal_held_out_feeders (pf):" in res_ho.output

    bad = runner.invoke(app, ["splits", str(root), "--regime", "temporal", "--grouped"])
    assert bad.exit_code == 2
    bad2 = runner.invoke(
        app, ["splits", str(root), "--regime", "in_distribution", "--cutoffs", "0", "10"]
    )
    assert bad2.exit_code == 2
