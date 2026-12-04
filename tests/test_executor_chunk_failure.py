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

    def failing(slot: Any, task: Any, unit: Any, cfg: Any, digest: str) -> Any:
        if (unit.network_idx, unit.variant_idx, unit.chunk) == (0, 0, 0):
            raise RuntimeError("boom")
        return real(slot, task, unit, cfg, digest)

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
