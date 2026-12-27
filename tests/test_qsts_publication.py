"""One publication check for every consumer of a planned QSTS dataset.

``DatasetReader``, ``merge`` (its inputs and its output) and ``make_temporal_splits`` refuse what
the reader refuses: a unit pending, a ``plans/*`` part missing.

``merge`` compares two inputs' copies of one plan on everything but the wall-clock timings of
``plans/windows``.

A temporal split counts the unlabelled outputs of the trajectories it keeps, and only those.

Datasets of :mod:`tests.test_qsts_plans_generate`: trajectories of ``W = 2``, ``T = 4`` rows of
``d = 900 s``, starting at rows 40 (``[40 d, 46 d)``) and 50 (``[50 d, 56 d)``).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io import merge as merge_module
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.merge import WALL_CLOCK, merge
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.io.temporal_splits import make_temporal_splits
from gridfm_datakit_distr.io.windows import read_windows
from gridfm_datakit_distr.solve.executor import generate
from tests.test_qsts_plans_generate import DEFAULT_PLANS, catalog, plan_config

D = 900
CUTOFFS = (42 * D, 49 * D)
"""The path at row 40 crosses ``t1``, the one at row 50 is ``test``."""


def planned(root: Path, starts: list[int]) -> Path:
    pytest.importorskip("casadi")
    raw = plan_config(start_indices=starts, plans=DEFAULT_PLANS)
    out = root / "out"
    manifest = generate(GenerationConfig.model_validate(raw), out, catalog=catalog(root), root=root)
    assert {u.status for u in manifest.units.values()} == {"done"}
    return out


@pytest.fixture(scope="module")
def long(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return planned(tmp_path_factory.mktemp("long"), [40, 50])


@pytest.fixture(scope="module")
def short(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return planned(tmp_path_factory.mktemp("short"), [40])


def copy(dataset: Path, tmp_path: Path) -> Path:
    shutil.copytree(dataset, tmp_path / "copy")
    return tmp_path / "copy"


def test_merge_of_an_extension_ignores_wall_clock_alone(
    short: Path, long: Path, tmp_path: Path
) -> None:
    a, b = (read_windows(root)["plans/windows"].slice(0, 1) for root in (short, long))
    differ = {c for c in a.column_names if not a[c].equals(b[c])}
    assert differ  # the two runs of path 0 timed differently
    assert differ <= set(WALL_CLOCK)
    merge([short, long], tmp_path / "merged")
    assert read_windows(tmp_path / "merged")["plans/windows"].num_rows == 2
    assert DatasetReader(tmp_path / "merged").meta.num_rows == 8


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("plans/windows", "cost_eur"),
        ("plans/windows", "plan_verified"),
        ("plans/window_actions", "p_w"),
    ],
)
def test_merge_refuses_another_plan_of_one_run_and_path(
    short: Path, long: Path, tmp_path: Path, table: str, column: str
) -> None:
    other = copy(short, tmp_path)
    part = next((other / table).glob("part-*-r00000-*.parquet"))
    rows = pq.read_table(part)
    i = rows.schema.get_field_index(column)
    changed = pc.invert(rows[column]) if column == "plan_verified" else pc.add(rows[column], 1.0)
    assert not changed.equals(rows[column])
    pq.write_table(rows.set_column(i, rows.schema.field(i), changed), part)
    with pytest.raises(ValueError, match="different plans"):
        merge([other, long], tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


def test_reader_and_merge_refuse_a_missing_plans_part(
    short: Path, long: Path, tmp_path: Path
) -> None:
    broken = copy(long, tmp_path)
    next((broken / "plans" / "window_actions").glob("part-*.parquet")).unlink()
    refused = "incomplete publication of plans/window_actions"
    with pytest.raises(ValueError, match=refused):
        DatasetReader(broken)
    with pytest.raises(ValueError, match=refused):
        merge([short, broken], tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


def test_merge_checks_its_output_before_publishing_it(
    short: Path, long: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plans of the source input not copied: the output lacks those of path 1."""
    kept = [t for t in merge_module.COPIED if not t.startswith("plans/")]
    monkeypatch.setattr(merge_module, "COPIED", kept)
    with pytest.raises(ValueError, match="incomplete publication of plans/windows"):
        merge([short, long], tmp_path / "merged")
    assert not any(tmp_path.glob("*merged*"))


def test_temporal_split_refuses_a_pending_unit(long: Path, tmp_path: Path) -> None:
    root = copy(long, tmp_path)
    manifest = Manifest.load(root)
    for unit in manifest.units.values():
        if unit.first >= 4:  # path 1, its files published
            unit.status = "pending"
    manifest.save()
    with pytest.raises(ValueError, match="incomplete publication"):
        DatasetReader(root)
    with pytest.raises(ValueError, match="incomplete publication"):
        make_temporal_splits(root, cutoffs_s=CUTOFFS)


def test_temporal_opf_split_counts_unlabelled_kept_outputs_alone(
    long: Path, tmp_path: Path
) -> None:
    rows, report = make_temporal_splits(long, cutoffs_s=CUTOFFS, task="opf", allow_empty=True)
    assert (report.crossing_outputs, rows.num_rows, report.unlabelled_outputs) == (4, 4, 0)
    root = copy(long, tmp_path)  # the first output of each path loses its label
    meta = read_table(root / "scenarios" / "scenario_meta")
    path = meta["trajectory_id"]
    firsts = [pc.min(meta.filter(pc.equal(path, r))["scenario_id"]) for r in (0, 1)]
    for part in (root / "opf" / "opf_meta").glob("part-*.parquet"):
        opf = pq.read_table(part)
        i = opf.schema.get_field_index("verified")
        hit = pc.is_in(opf["scenario_id"], pa.array([s.as_py() for s in firsts], pa.int64()))
        unverified = pc.if_else(hit, pa.scalar(False), opf["verified"])
        pq.write_table(opf.set_column(i, opf.schema.field(i), unverified), part)
    rows, report = make_temporal_splits(root, cutoffs_s=CUTOFFS, task="opf", allow_empty=True)
    assert (report.crossing_outputs, rows.num_rows, report.unlabelled_outputs) == (4, 3, 1)
    assert firsts[1].as_py() not in rows["scenario_id"].to_pylist()
