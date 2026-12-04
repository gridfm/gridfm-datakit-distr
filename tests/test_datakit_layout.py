"""Tests for the positive-sequence export in datakit's layout."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.io import datakit_columns as datakit
from gridfm_datakit_distr.io.reader import rows_by_key
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views import posseq_export
from tests.test_executor import catalog, config


def test_rows_by_key_keeps_row_order_and_takes_empty_tables() -> None:
    table = pa.table({"k": ["b", "a", "b", "a"], "x": [0, 1, 2, 3]})
    split = rows_by_key(table, "k")
    assert {k: v.column("x").to_pylist() for k, v in split.items()} == {"a": [1, 3], "b": [0, 2]}
    assert rows_by_key(table.slice(0, 0), "k") == {}


def tables_of(export: Path) -> dict[str, pa.Table]:
    """Every table an export wrote (each raw table read across its partitions), by path."""
    out = {}
    for network in sorted(p for p in export.rglob("raw") if p.is_dir()):
        top = network.parent
        for name in ("posseq_scenarios.parquet", "posseq_mapping.parquet"):
            out[str((top / name).relative_to(export))] = pq.read_table(top / name)
        for directory in datakit.FILES.values():
            parts = sorted((network / directory).glob("scenario_partition=*/part-0.parquet"))
            parts.sort(key=lambda q: int(q.parent.name.split("=")[1]))
            key = str((network / directory).relative_to(export))
            out[key] = pa.concat_tables([pq.read_table(q) for q in parts])
        n_scenarios = network / "n_scenarios.txt"
        out[str(n_scenarios.relative_to(export))] = pa.table({"n": [n_scenarios.read_text()]})
    return out


def test_partitions_stream_across_parts_variants_and_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partitions of 3 scenarios over chunks of 2 and variants of 5: the streamed export equals
    the export in one partition, and the export in two processes equals the one in one; no
    working directory stays."""
    out = tmp_path / "out"
    generate(config(), out, catalog=catalog(tmp_path), root=tmp_path)  # 2 variants x 5 scenarios
    monkeypatch.setattr(datakit, "N_SCENARIO_PER_PARTITION", 3)
    results = posseq_export.export_posseq(out, tmp_path / "small")
    for result in results:
        raw = result.raw_dir
        assert result.scenarios == 10
        names = sorted(p.name for p in (raw / "bus_data.parquet").iterdir())
        assert names == [f"scenario_partition={k}" for k in range(4)]  # 3 + 3 + 3 + 1
        for directory in datakit.FILES.values():
            for k in range(4):
                part = raw / directory / f"scenario_partition={k}" / "part-0.parquet"
                assert set((pq.read_table(part).column("scenario").to_numpy() // 3).tolist()) == {k}
    small = tables_of(tmp_path / "small")
    posseq_export.export_posseq(out, tmp_path / "pooled", processes=2)
    pooled = tables_of(tmp_path / "pooled")
    monkeypatch.setattr(datakit, "N_SCENARIO_PER_PARTITION", 100)
    posseq_export.export_posseq(out, tmp_path / "whole")
    whole = tables_of(tmp_path / "whole")
    assert sorted(small) == sorted(pooled) == sorted(whole)
    assert len(small) == 2 * 7
    for name, table in small.items():
        assert table.equals(whole[name]), name
        assert table.equals(pooled[name]), name
    for export in ("small", "pooled", "whole"):
        assert not list((tmp_path / export).rglob(posseq_export.WORK_DIR)), export
