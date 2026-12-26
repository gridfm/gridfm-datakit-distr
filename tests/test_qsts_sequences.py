"""Sequence windows stay within one trajectory and over consecutive labelled outputs; the dataset
card reports trajectory completion, first failures and coverage by feeder."""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from gridfm_datakit_distr.io.card import trajectory_lines
from gridfm_datakit_distr.io.sequences import path_outputs, sequence_windows

STATUS = {
    ("n/v0000", 0): ["converged", "converged", "error", "converged", "converged"],  # a gap at 2
    ("n/v0000", 1): ["converged"] * 5,
    ("n/v0001", 0): ["converged", "not_converged", "error", "error", "error"],  # diverged at 1
}


def meta() -> pa.Table:
    rows: list[dict[str, Any]] = []
    sid = 0
    for (variant, r), statuses in STATUS.items():
        for j, status in enumerate(statuses):
            rows.append({"scenario_id": sid, "variant_id": variant, "trajectory_id": r,
                         "step_idx": j, "pf_status": status})  # fmt: skip
            sid += 1
    rows.append({"scenario_id": 99, "variant_id": "n/v0000", "trajectory_id": None,
                 "step_idx": None, "pf_status": "converged"})  # fmt: skip
    table = pa.Table.from_pylist(rows[::-1])  # any row order
    return table.cast(table.schema.set(2, pa.field("trajectory_id", pa.int32())))


def test_windows_never_cross_a_gap_or_a_trajectory() -> None:
    windows = [w.tolist() for w in sequence_windows(meta(), 2)]
    # path (v0000, 0): ids 0-4, gap at 2; path (v0000, 1): ids 5-9; path (v0001, 0): ids 10-14
    assert windows == [[0, 1], [3, 4], [5, 6], [6, 7], [7, 8], [8, 9]]
    assert [w.tolist() for w in sequence_windows(meta(), 3)] == [[5, 6, 7], [6, 7, 8], [7, 8, 9]]
    assert [w.tolist() for w in sequence_windows(meta(), 2, stride=2)] == [[0, 1], [5, 6], [7, 8]]
    assert sequence_windows(meta(), 6) == []
    assert [w.tolist() for w in sequence_windows(meta(), 1)][:2] == [[0], [1]]  # 99 has none


def test_windows_respect_allowed_ids() -> None:
    # Restricting allowed_ids to path 1 excludes path 0 and breaks across removed steps
    allowed = [5, 6, 8, 9]
    assert [w.tolist() for w in sequence_windows(meta(), 2, allowed_ids=allowed)] == [
        [5, 6],
        [8, 9],
    ]
    assert sequence_windows(meta(), 3, allowed_ids=allowed) == []


def test_one_path_is_read_back_in_order() -> None:
    path = path_outputs(meta(), "n/v0000", 0)
    assert path["step_idx"].to_pylist() == [0, 1, 2, 3, 4]
    assert path["pf_status"].to_pylist() == STATUS[("n/v0000", 0)]


def test_the_card_reports_completion_first_failures_and_coverage() -> None:
    paths = [
        {"network_id": "n", "variant_id": "n/v0000", "trajectory_id": 0, "steps": 5,
         "n_converged": 4, "n_failed": 1, "n_unreachable": 0, "first_failed_step": 2,
         "failure_reason": None},
        {"network_id": "n", "variant_id": "n/v0000", "trajectory_id": 1, "steps": 5,
         "n_converged": 5, "n_failed": 0, "n_unreachable": 0, "first_failed_step": None,
         "failure_reason": None},
        {"network_id": "n", "variant_id": "n/v0001", "trajectory_id": 0, "steps": 5,
         "n_converged": 1, "n_failed": 1, "n_unreachable": 3, "first_failed_step": 1,
         "failure_reason": "live step diverged at engine time 120 s"},
    ]  # fmt: skip
    text = "\n".join(trajectory_lines(paths))
    assert "| `n` | 1 of 3 | 10 of 15 | 2 | 3 |" in text
    assert "`n/v0000` trajectory 0: step 2; a label failed, the path went on" in text
    assert "`n/v0001` trajectory 0: step 1; live step diverged at engine time 120 s" in text
    assert trajectory_lines([]) == []
