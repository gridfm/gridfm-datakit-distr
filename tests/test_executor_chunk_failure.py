"""A variant whose first chunk fails while its second succeeds: recorded, then resumed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io.writer import STATE_TABLES, part_key, read_states
from gridfm_datakit_distr.solve import executor
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import catalog, config, same_dataset


def test_chunk_zero_fails_chunk_one_succeeds_then_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunk 0 writes the variant's tables: when it fails and chunk 1 does not, the manifest says
    so, nothing of chunk 0 or of the variant is on disk (the variant's state files hold chunk 1's
    states, and keep them when chunk 0 fails again on resume), and a resume (without the fault)
    gives the dataset of a run without it."""
    real = executor._unit_tables

    def failing(slot: Any, unit: Any, *args: Any) -> Any:
        if (unit.network_idx, unit.variant_idx, unit.chunk) == (0, 0, 0):
            raise RuntimeError("boom")
        return real(slot, unit, *args)

    cat, out, clean = catalog(tmp_path), tmp_path / "out", tmp_path / "clean"
    generate(config(), clean, catalog=cat, root=tmp_path)
    with monkeypatch.context() as m:
        m.setattr(executor, "_unit_tables", failing)
        manifest = generate(config(), out, catalog=cat, root=tmp_path)
    states = {(u.network_idx, u.variant_idx, u.chunk): u.status for u in manifest.units.values()}
    assert states[0, 0, 0] == "failed"
    assert states[0, 0, 1] == "done"
    own = [
        p
        for p in out.rglob(f"part-{part_key(0, 0)}.parquet")
        if p.parent.relative_to(out).as_posix() not in STATE_TABLES
    ]
    assert not own  # the variant's own tables
    assert list(out.rglob(f"part-{part_key(0, 0, 1)}.parquet"))  # chunk 1's scenarios
    meta = pq.read_table(out / "scenarios" / "scenario_meta" / f"part-{part_key(0, 0, 1)}.parquet")
    met = {s for s in meta.column("state_id").to_pylist() if s is not None}
    assert met
    for _ in range(2):  # chunk 1's states, consolidated, outlive chunk 0 failing again
        states = read_states(out, "states/states", key=part_key(0, 0))
        assert states is not None
        assert met <= set(states.column("state_id").to_pylist())
        with monkeypatch.context() as m:
            m.setattr(executor, "_unit_tables", failing)
            generate(config(), out, catalog=cat, root=tmp_path)
    resumed = generate(config(), out, catalog=cat, root=tmp_path)
    assert {u.status for u in resumed.units.values()} == {"done"}
    same_dataset(clean, out)


FAULT_SCRIPT = """\
import sys
from pathlib import Path
sys.path.insert(0, {repo!r})
from gridfm_datakit_distr.solve import executor

if {fault!r}:
    real = executor._unit_tables

    def failing(slot, unit):
        if (unit.network_idx, unit.variant_idx, unit.chunk) == (0, 0, 0):
            raise RuntimeError("boom")
        return real(slot, unit)

    executor._unit_tables = failing  # module level: spawned workers re-import this script

from tests.test_executor import catalog, config
from gridfm_datakit_distr.solve.executor import generate

if __name__ == "__main__":
    root = Path({root!r})
    generate(config(num_processes=2), root / "out", catalog=catalog(root), root=root)
"""


def test_chunk_zero_fails_in_a_pool_without_aborting_it(tmp_path: Path) -> None:
    """With two processes, a failing chunk 0 is recorded, its sibling chunks and the other
    variants run to completion (the pool is not aborted), no orphan of the failed unit or of the
    variant's own tables stays on disk, and a resume without the fault gives the dataset of a
    clean run."""
    import subprocess
    import sys

    from gridfm_datakit_distr.io.manifest import Manifest

    repo = str(Path(__file__).resolve().parents[1])

    def run(fault: bool) -> subprocess.CompletedProcess[str]:
        script = tmp_path / f"make_{fault}.py"
        script.write_text(FAULT_SCRIPT.format(repo=repo, fault=fault, root=str(tmp_path)))
        return subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=tmp_path,
        )

    cat = catalog(tmp_path)
    clean = tmp_path / "clean"
    generate(config(), clean, catalog=cat, root=tmp_path)
    out = tmp_path / "out"
    done = run(fault=True)
    assert done.returncode == 0, done.stderr[-2000:]  # the pool was not aborted
    manifest = Manifest.load(out)
    states = {(u.network_idx, u.variant_idx, u.chunk): u for u in manifest.units.values()}
    assert states[0, 0, 0].status == "failed"
    assert "RuntimeError: boom" in (states[0, 0, 0].message or "")
    assert all(u.status == "done" for key, u in states.items() if key != (0, 0, 0))
    own = [
        p
        for p in out.rglob(f"part-{part_key(0, 0)}.parquet")
        if p.parent.relative_to(out).as_posix() not in STATE_TABLES
    ]
    assert not own  # the failed chunk 0 left no variant tables
    assert not list(out.rglob(f"part-{part_key(0, 0, 0)}.parquet"))  # nor chunk parts
    assert list(out.rglob(f"part-{part_key(0, 0, 1)}.parquet"))  # its sibling chunk ran
    done = run(fault=False)  # resume without the fault
    assert done.returncode == 0, done.stderr[-2000:]
    resumed = Manifest.load(out)
    assert {u.status for u in resumed.units.values()} == {"done"}
    same_dataset(clean, out)
