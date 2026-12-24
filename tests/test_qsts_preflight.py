"""Tests for QSTS preflight range checks and dry-run output (B13 A02).

``qsts_range_issues`` verifies, for every network, that the requested source range
``max(start_indices) + warmup_steps + steps`` fits the available profile rows and that the
source interval matches ``input_step_s``, naming the offending network and both ranges.
``_dry_run`` shows trajectories, input rows, control ticks, outputs, parts and label solves
separately for QSTS configs, without advancing generation state.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from gridfm_datakit_distr.config import validate_config
from gridfm_datakit_distr.config.schema import QstsScenarios
from gridfm_datakit_distr.scenarios.profiles import LoadshapeSeries
from gridfm_datakit_distr.solve.executor import Job, qsts_range_issues

QSTS: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["ieee13"]},
    "loads": {"provider": "network_loadshapes", "same_timestamp": True},
    "scenarios": {
        "mode": "qsts",
        "source_voltage_pu": 1.0,
        "source_unbalance": 0.0,
        "trajectories": {
            "start_indices": [540, 560],
            "warmup_steps": 2,
            "steps": 8,
            "input_step_s": 60,
            "output_step_s": 60,
        },
        "controls": {"mode": "time", "step_s": 1, "adaptive": False},
    },
    "settings": {"seed": 1, "chunk_size": 3},
}

SNAPSHOT: dict[str, Any] = {
    "dataset_name": "t",
    "networks": {"include": ["ieee13"]},
    "scenarios": {"n_scenarios_per_variant": 10},
    "settings": {"seed": 1},
}


def make_series(n_rows: int, interval_s: int = 60) -> LoadshapeSeries:
    return LoadshapeSeries(
        interval_s=interval_s,
        names=("Load.a",),
        p_w=np.zeros((1, n_rows)),
        q_var=np.zeros((1, n_rows)),
        constants={},
    )


def make_job(network_id: str = "ieee13") -> Job:
    from gridfm_datakit_distr.networks.catalog import Network

    return Job(
        network_idx=0,
        network=Network(id=network_id, source="test", master="/tmp/master.dss"),
        representation=None,
    )


# ------------------------------------------------------------------ snapshot: no QSTS checks


def test_snapshot_config_has_no_range_issues() -> None:
    config = validate_config(copy.deepcopy(SNAPSHOT))
    assert qsts_range_issues(config, [make_job()]) == []


# ------------------------------------------------------------------ QSTS range checks


def test_qsts_range_fits() -> None:
    """Requested range within available rows: no issues."""
    config = validate_config(copy.deepcopy(QSTS))
    assert isinstance(config.scenarios, QstsScenarios)
    # max start 560 + warmup 2 + steps 8 = 570; 1440 rows available
    with patch(
        "gridfm_datakit_distr.solve.qsts_schedule.read_series",
        return_value=make_series(1440, interval_s=60),
    ):
        assert qsts_range_issues(config, [make_job()]) == []


def test_qsts_range_overflow() -> None:
    """Requested range past the available rows: issue names network and both ranges."""
    config = validate_config(copy.deepcopy(QSTS))
    with patch(
        "gridfm_datakit_distr.solve.qsts_schedule.read_series",
        return_value=make_series(100, interval_s=60),
    ):
        issues = qsts_range_issues(config, [make_job()])
    assert len(issues) == 1
    loc, reason = issues[0]
    assert "ieee13" in loc
    assert "570" in reason  # requested stop
    assert "100" in reason  # available


def test_qsts_interval_mismatch() -> None:
    """Source interval different from input_step_s: issue names both."""
    config = validate_config(copy.deepcopy(QSTS))
    with patch(
        "gridfm_datakit_distr.solve.qsts_schedule.read_series",
        return_value=make_series(1440, interval_s=30),
    ):
        issues = qsts_range_issues(config, [make_job()])
    assert len(issues) == 1
    loc, reason = issues[0]
    assert "ieee13" in loc
    assert "30" in reason
    assert "60" in reason


def test_qsts_exact_fit_boundary() -> None:
    """Requested stop == available rows: exactly fits, no issue."""
    config = validate_config(copy.deepcopy(QSTS))
    # max start 560 + warmup 2 + steps 8 = 570
    with patch(
        "gridfm_datakit_distr.solve.qsts_schedule.read_series",
        return_value=make_series(570, interval_s=60),
    ):
        assert qsts_range_issues(config, [make_job()]) == []


def test_qsts_one_row_over() -> None:
    """Requested stop == available + 1: rejected."""
    config = validate_config(copy.deepcopy(QSTS))
    with patch(
        "gridfm_datakit_distr.solve.qsts_schedule.read_series",
        return_value=make_series(569, interval_s=60),
    ):
        issues = qsts_range_issues(config, [make_job()])
    assert len(issues) == 1


def test_qsts_multiple_networks_one_offending() -> None:
    """Only the offending network is named."""
    config = validate_config(copy.deepcopy(QSTS))

    def fake_read(network: Any, root: Path | None = None) -> LoadshapeSeries:
        n = 1440 if network.id == "good" else 100
        return make_series(n, interval_s=60)

    jobs = [make_job("good"), make_job("bad")]
    with patch("gridfm_datakit_distr.solve.qsts_schedule.read_series", side_effect=fake_read):
        issues = qsts_range_issues(config, jobs)
    assert len(issues) == 1
    assert "bad" in issues[0][0]


# ------------------------------------------------------------------ dry-run output


def test_dry_run_qsts_shows_temporal_counts() -> None:
    """The QSTS dry-run shows trajectories, input rows, ticks, outputs, parts, label solves."""
    from gridfm_datakit_distr.cli import _dry_run

    config = validate_config(copy.deepcopy(QSTS))
    assert isinstance(config.scenarios, QstsScenarios)

    # Mock the network loading: _dry_run compiles each network
    with (
        patch("gridfm_datakit_distr.networks.prepare.load_network") as mock_load,
        patch("gridfm_datakit_distr.solve.executor.check_units"),
        patch("gridfm_datakit_distr.networks.prepare.customers_of", return_value=[]),
    ):
        mock_load.return_value = type(
            "P", (), {"model": type("M", (), {"nodes": []})(), "ctx": None}
        )()
        text = _dry_run(config, [make_job()], None, Path("/tmp/out"))

    assert "qsts:" in text
    assert "2 trajectory(ies)" in text
    assert "8 outputs" in text
    assert "16 observations" in text
    assert "input rows:" in text
    assert "20" in text  # 2 paths * (2 warmup + 8 steps)
    assert "control ticks:" in text
    assert "1200" in text  # 20 rows * 60 ticks/row
    assert "output parts:" in text
    assert "label solves:" in text


def test_dry_run_snapshot_unchanged() -> None:
    """Snapshot dry-run output has no QSTS lines."""
    from gridfm_datakit_distr.cli import _dry_run

    config = validate_config(copy.deepcopy(SNAPSHOT))
    with (
        patch("gridfm_datakit_distr.networks.prepare.load_network") as mock_load,
        patch("gridfm_datakit_distr.solve.executor.check_units"),
        patch("gridfm_datakit_distr.networks.prepare.customers_of", return_value=[]),
    ):
        mock_load.return_value = type(
            "P", (), {"model": type("M", (), {"nodes": []})(), "ctx": None}
        )()
        text = _dry_run(config, [make_job()], None, Path("/tmp/out"))

    assert "qsts:" not in text
    assert "10 scenarios" in text


# ------------------------------------------------------------------ window limits (D01)


def test_window_issues_last_valid_start_and_overshoot() -> None:
    """The last valid start is ``available - W - T``; one more row is refused, and so is any
    source interval other than ``input_step_s``."""
    from gridfm_datakit_distr.solve.qsts_schedule import window_issues

    t = validate_config(copy.deepcopy(QSTS)).scenarios.trajectories  # type: ignore[union-attr]
    assert window_issues(t, 570, 60) == []  # 560 + 2 + 8
    (reason,) = window_issues(t, 569, 60)
    assert reason == (
        "trajectories request source rows up to 570 (max start 560 + warmup 2 + steps 8 x 1 "
        "input rows per output) but only 569 rows are available"
    )
    assert window_issues(t, 570, 30) == [
        "source interval 30 s does not match trajectories.input_step_s 60 s"
    ]
    # reporting every M = 3 rows: the window grows to W + 3*T rows
    t3 = t.model_copy(update={"output_step_s": 180})
    assert window_issues(t3, 560 + 2 + 3 * 8, 60) == []
    (reason,) = window_issues(t3, 560 + 2 + 3 * 8 - 1, 60)
    assert "up to 586" in reason
    assert "steps 8 x 3 input rows per output" in reason


def test_calendar_origin_only_when_supplied() -> None:
    """``calendar_origin`` defaults to null (no source is dated) and must be ISO 8601."""
    import pytest
    from pydantic import ValidationError

    config = validate_config(copy.deepcopy(QSTS))
    assert config.scenarios.trajectories.calendar_origin is None  # type: ignore[union-attr]
    data = copy.deepcopy(QSTS)
    data["scenarios"]["trajectories"]["calendar_origin"] = "2019-07-01T00:00:00"
    config = validate_config(data)
    assert config.scenarios.trajectories.calendar_origin == "2019-07-01T00:00:00"  # type: ignore[union-attr]
    data["scenarios"]["trajectories"]["calendar_origin"] = "July 1st"
    with pytest.raises((ValidationError, ValueError), match="ISO 8601"):
        validate_config(data)
