"""When both starts of an OPF fail, the label records both statuses (needs the ``opf`` extra)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.opf import problem as problem_module
from gridfm_datakit_distr.solve.executor import generate
from tests.circuits import opf_catalog
from tests.test_opf_labels import config


def test_a_failed_retry_keeps_the_flat_starts_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ipopt's verdict from the flat start (here forced: infeasible) is not overwritten by the
    second start's (forced: iteration limit): the status is the last solve's, the message names
    the first."""
    solve = problem_module.OPFProblem.solve

    def forced(self: Any, *args: Any, start: Any = None, **kwargs: Any) -> Any:
        result = solve(self, *args, start=start, **kwargs)
        status = "Infeasible_Problem_Detected" if start is None else "Maximum_Iterations_Exceeded"
        return replace(result, status=status)

    monkeypatch.setattr(problem_module.OPFProblem, "solve", forced)
    out = tmp_path / "out"
    generate(
        config(**{"networks.include": ["t/lv"]}), out, catalog=opf_catalog(tmp_path), root=tmp_path
    )
    meta = pq.read_table(out / "opf" / "opf_meta").to_pylist()
    retried = [r for r in meta if r["opf_start"] == "power_flow"]
    assert retried
    for r in retried:
        assert r["opf_status"] == "Maximum_Iterations_Exceeded"
        assert r["opf_message"] == "flat start: Infeasible_Problem_Detected"


def test_a_wall_time_expiry_is_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A flat start that ran out of time (here forced) is not solved again from the power flow,
    which could take as long again: the row keeps the expiry as its status."""
    solve = problem_module.OPFProblem.solve
    retries: list[Any] = []

    def expired(self: Any, *args: Any, start: Any = None, **kwargs: Any) -> Any:
        if start is not None:
            retries.append(start)
        result = solve(self, *args, start=start, **kwargs)
        return replace(result, status="Maximum_WallTime_Exceeded")

    monkeypatch.setattr(problem_module.OPFProblem, "solve", expired)
    out = tmp_path / "out"
    generate(
        config(**{"networks.include": ["t/lv"]}), out, catalog=opf_catalog(tmp_path), root=tmp_path
    )
    meta = pq.read_table(out / "opf" / "opf_meta").to_pylist()
    expired_rows = [r for r in meta if r["opf_status"] == "Maximum_WallTime_Exceeded"]
    assert expired_rows
    assert all(r["opf_start"] == "flat" and r["opf_message"] is None for r in expired_rows)
    assert not retries
