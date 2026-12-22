"""A QSTS dataset resumes from a kill at every point of a trajectory's life to the same data.

The fixture of :mod:`tests.test_qsts_dataset` (two paths of parts ``3, 1``). A kill is an
interrupt raised inside the run (cleanup handlers run) or, for a hard kill, the files such a death
leaves built by hand (no handler ran). Every resume must equal a clean run, rerun an interrupted
path whole from the variant's compiled state and its warm-up, and leave the other paths' files and
the variant's shared tables in place.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.writer import VARIANT_PART_TABLES
from gridfm_datakit_distr.solve import executor
from gridfm_datakit_distr.solve.executor import GenerationError, generate
from gridfm_datakit_distr.solve.qsts import QstsRunner
from tests.test_qsts_dataset import catalog, config, same_data

PATH0 = ("00000-0000-00000", "00000-0000-00001")
PATH1 = ("00000-0000-00002", "00000-0000-00003")


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("qsts_clean")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def _run(out: Path, root: Path) -> Manifest:
    return generate(config(), out, catalog=catalog(root), root=root)


def _statuses(out: Path) -> dict[str, str]:
    return {k: u.status for k, u in Manifest.load(out).units.items()}


def _files_of(out: Path, keys: tuple[str, ...]) -> dict[Path, int]:
    """The published chunk parts of ``keys`` with their modification times (state parts aside:
    finalisation merges them into the variant's)."""
    return {
        p: p.stat().st_mtime_ns
        for key in keys
        for p in out.rglob(f"part-{key}.parquet")
        if p.parent.parent.name != "states"
    }


def _hidden(out: Path) -> list[Path]:
    return [p for p in out.rglob(".*") if p.is_file() and p.name != ".manifest_units.jsonl"]


def _interrupt_path(monkeypatch: pytest.MonkeyPatch, path: int, after: int) -> None:
    """Interrupt path ``path`` once ``after`` outputs were produced (after its warm-up)."""
    real = QstsRunner.iter_path

    def iter_path(self: QstsRunner, r: int, log: Any) -> Any:
        for n, output in enumerate(real(self, r, log)):
            if r == path and n == after:
                raise KeyboardInterrupt
            yield output

    monkeypatch.setattr(QstsRunner, "iter_path", iter_path)


@pytest.mark.parametrize(
    ("path", "after"),
    [(0, 0), (0, 1), (1, 1)],
    ids=["after-warm-up", "mid-part", "second-path-mid-part"],
)
def test_an_interrupted_trajectory_resumes_whole(
    clean: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: int, after: int
) -> None:
    out = tmp_path / "out"
    _interrupt_path(monkeypatch, path, after)
    with pytest.raises(KeyboardInterrupt):
        _run(out, tmp_path)
    monkeypatch.undo()
    statuses = _statuses(out)
    assert {statuses[k] for k in (PATH0, PATH1)[path]} == {"pending"}
    assert not _hidden(out)  # the staged parts of the interrupted path were removed
    assert not _files_of(out, (PATH0, PATH1)[path])  # none of its parts published
    kept = _files_of(out, PATH0 if path else ())
    with pytest.raises(ValueError, match="incomplete publication"):
        DatasetReader(out)
    _run(out, tmp_path)
    assert _files_of(out, PATH0 if path else ()) == kept  # a done path is not rewritten
    same_data(clean, out)


def test_a_hard_kill_leaves_a_partial_path_that_is_rerun_from_its_start(
    clean: Path, tmp_path: Path
) -> None:
    """What a killed process leaves of path 0: one of its parts published and truncated, staged
    files in several table directories, and the variant's tables published in part only. A
    resume removes the partial path, restores the missing variant table without touching the
    others, keeps path 1's parts and equals a clean run."""
    out = tmp_path / "out"
    shutil.copytree(clean, out)
    manifest = Manifest.load(out)
    for key in PATH0:
        manifest.units[key].status = "pending"
    manifest.save()
    part = out / "scenarios" / "node_results" / f"part-{PATH0[1]}.parquet"
    part.write_bytes(part.read_bytes()[:100])  # a corrupt part of the dead attempt
    for table in ("scenarios/scenario_meta", "trajectories/paths", "states/states"):
        (out / table / f".part-{PATH0[0]}.parquet.99.0badc0de.staged").write_bytes(b"x")
    lost = sorted(t for t in VARIANT_PART_TABLES if t != "variants/variants")[0]
    (out / lost / "part-00000-0000.parquet").unlink()
    shared = {
        p: p.stat().st_mtime_ns
        for t in VARIANT_PART_TABLES
        if t != lost
        for p in [out / t / "part-00000-0000.parquet"]
    }
    kept = _files_of(out, PATH1)
    with pytest.raises(ValueError, match="incomplete publication"):
        DatasetReader(out)
    _run(out, tmp_path)
    assert _files_of(out, PATH1) == kept
    assert {p: p.stat().st_mtime_ns for p in shared} == shared  # never removed or rewritten
    assert not _hidden(out)
    same_data(clean, out)


def test_a_path_rerun_after_its_states_were_merged(clean: Path, tmp_path: Path) -> None:
    """Path 1's states are already in the variant's merged state parts when it is rerun: its new
    chunk state parts are verified equal and merged away."""
    out = tmp_path / "out"
    shutil.copytree(clean, out)
    manifest = Manifest.load(out)
    for key in PATH1:
        manifest.units[key].status = "pending"
    manifest.save()
    _run(out, tmp_path)
    assert not list((out / "states" / "states").glob("part-*-*-*.parquet"))
    same_data(clean, out)


def test_a_kill_during_state_consolidation_resumes(
    clean: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merged state part is written, then the run dies before removing the chunk parts: a
    resume (every unit done) consolidates again to the same data."""
    real = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        # consolidation's removal of a merged chunk part (a cleanup passes missing_ok)
        if self.parent.parent.name == "states" and self.stem.count("-") == 3 and not missing_ok:
            raise KeyboardInterrupt
        real(self, missing_ok=missing_ok)

    out = tmp_path / "out"
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(KeyboardInterrupt):
        _run(out, tmp_path)
    monkeypatch.undo()
    assert set(_statuses(out).values()) == {"done"}
    assert (out / "states" / "states" / "part-00000-0000.parquet").exists()
    assert list((out / "states" / "states").glob("part-*-*-*.parquet"))
    _run(out, tmp_path)
    assert not list((out / "states" / "states").glob("part-*-*-*.parquet"))
    same_data(clean, out)


def test_a_resume_rechecks_config_and_versions(
    clean: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    shutil.copytree(clean, out)
    other = config().model_dump(mode="json")
    other["scenarios"]["trajectories"]["warmup_steps"] = 2
    other["scenarios"].pop("n_scenarios_per_variant")
    from gridfm_datakit_distr.config.schema import GenerationConfig

    with pytest.raises(GenerationError, match="another config or version"):
        generate(GenerationConfig.model_validate(other), out, catalog=catalog(tmp_path),
                 root=tmp_path)  # fmt: skip
    real = executor.versions
    monkeypatch.setattr(executor, "versions", lambda c: {**real(c), "dss_python": "0.0.0"})
    with pytest.raises(GenerationError, match="another config or version"):
        _run(out, tmp_path)
    monkeypatch.undo()
    same_data(clean, out)  # a refused resume touches nothing
