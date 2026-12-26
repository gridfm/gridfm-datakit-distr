"""Multi-period planned windows through YAML config and ``generate`` (``scenarios.plans``).

Tests config validation, ``config_hash`` preservation when ``plans`` is absent, atomic
publication and ``check_publication``, baseline isolation (PF/OPF/trajectory tables unchanged
when ``plans`` is enabled), multi-window generation with ``j0 > 0`` on an idle baseline,
dry-run reporting, and merge.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.manifest import config_hash
from gridfm_datakit_distr.io.merge import merge
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.windows import executed_mask, read_windows, verified_plan_mask
from gridfm_datakit_distr.solve.executor import generate, jobs_of
from tests.test_qsts_dataset import TIMINGS, parquet_files
from tests.test_qsts_storage_dataset import CONFIG as BASE_STORAGE_CONFIG
from tests.test_qsts_storage_dataset import catalog


def plan_config(
    *,
    include: tuple[str, ...] = ("t/q",),
    plans: dict[str, Any] | None = None,
    policy: str = "idle",
    steps: int = 4,
    start_indices: list[int] | None = None,
    opf: dict[str, Any] | None = None,
    num_processes: int = 1,
) -> dict[str, Any]:
    data = copy.deepcopy(BASE_STORAGE_CONFIG)
    data["networks"]["include"] = list(include)
    data["scenarios"]["trajectories"]["steps"] = steps
    if start_indices is not None:
        data["scenarios"]["trajectories"]["start_indices"] = start_indices
    data["scenarios"]["storage"]["policy"] = policy
    data["scenarios"]["storage"]["schedule"] = None
    data["scenarios"]["storage"]["initial_soc"] = 0.5
    data["scenarios"]["plans"] = plans
    data["opf"] = {} if opf is None else opf
    data["settings"]["num_processes"] = num_processes
    return data


DEFAULT_PLANS: dict[str, Any] = {
    "run_id": "arb",
    "horizon": 4,
    "storage_mode": "prescribed",
    "charging": [True, True, False, False],
    "terminal_rule": "cyclic",
    "tariff": {"buy_eur_per_mwh": [20.0, 20.0, 120.0, 120.0], "sell_eur_per_mwh": 0.0},
    "replay": True,
}


def test_plans_config_validation_and_hash_preservation() -> None:
    without = copy.deepcopy(BASE_STORAGE_CONFIG)
    with_null = copy.deepcopy(BASE_STORAGE_CONFIG)
    with_null["scenarios"]["plans"] = None
    h1 = config_hash(GenerationConfig.model_validate(without).model_dump(mode="json"))
    h2 = config_hash(GenerationConfig.model_validate(with_null).model_dump(mode="json"))
    assert h1 == h2

    # Valid prescribed + cyclic
    cfg = GenerationConfig.model_validate(plan_config(plans=DEFAULT_PLANS))
    assert cfg.scenarios.mode == "qsts"
    assert cfg.scenarios.plans is not None
    assert cfg.scenarios.plans.window_starts(4) == (0,)

    # Rejections
    bad_no_opf = plan_config(plans=DEFAULT_PLANS)
    bad_no_opf["opf"] = None
    with pytest.raises(ValueError, match="requires opf"):
        GenerationConfig.model_validate(bad_no_opf)

    bad_no_storage = plan_config(plans=DEFAULT_PLANS)
    bad_no_storage["storage"] = None
    bad_no_storage["scenarios"]["storage"] = None
    with pytest.raises(ValueError, match="requires storage"):
        GenerationConfig.model_validate(bad_no_storage)

    bad_horizon = plan_config(
        plans={
            **DEFAULT_PLANS,
            "horizon": 5,
            "charging": [True] * 5,
            "tariff": {"buy_eur_per_mwh": 20.0},
        }
    )
    with pytest.raises(ValueError, match=r"exceeds trajectories\.steps"):
        GenerationConfig.model_validate(bad_horizon)

    bad_sell = plan_config(
        plans={**DEFAULT_PLANS, "tariff": {"buy_eur_per_mwh": 10.0, "sell_eur_per_mwh": 20.0}}
    )
    with pytest.raises(ValueError, match="sell_eur_per_mwh"):
        GenerationConfig.model_validate(bad_sell)

    bad_both = plan_config(plans={**DEFAULT_PLANS, "stride": 2, "start_steps": [0]})
    with pytest.raises(ValueError, match="stride or start_steps"):
        GenerationConfig.model_validate(bad_both)

    # Band outside storage usable range
    bad_band = plan_config(
        plans={
            **DEFAULT_PLANS,
            "terminal_rule": "band",
            "terminal_soc_band": (0.05, 0.9),
        }
    )
    bad_band["scenarios"]["storage"]["soc_min"] = 0.2
    with pytest.raises(ValueError, match="usable range"):
        GenerationConfig.model_validate(bad_band)

    # Replay with start_step > 0 requires idle policy
    bad_replay = plan_config(
        steps=6,
        policy="load_following",
        plans={
            **DEFAULT_PLANS,
            "horizon": 2,
            "stride": 2,
            "charging": [True, False],
            "tariff": {"buy_eur_per_mwh": [20.0, 120.0]},
        },
    )
    with pytest.raises(ValueError, match="policy: idle"):
        GenerationConfig.model_validate(bad_replay)


def test_generate_with_plans_publishes_verifies_and_isolates_baseline(tmp_path: Path) -> None:
    pytest.importorskip("casadi")
    cat = catalog(tmp_path)
    cfg_base = GenerationConfig.model_validate(plan_config(plans=None))
    cfg_plan = GenerationConfig.model_validate(plan_config(plans=DEFAULT_PLANS))

    out_base = tmp_path / "base"
    out_plan = tmp_path / "plan"
    generate(cfg_base, out_base, catalog=cat, root=tmp_path)
    generate(cfg_plan, out_plan, catalog=cat, root=tmp_path)

    # Baseline PF, OPF, states and trajectory tables are bitwise identical (replay did not leak)
    import pyarrow.parquet as pq

    base_files = parquet_files(out_base)
    plan_files = {k: v for k, v in parquet_files(out_plan).items() if not k.startswith("plans/")}
    assert sorted(base_files) == sorted(plan_files)
    for rel, path in base_files.items():
        ta, tb = pq.read_table(path), pq.read_table(plan_files[rel])
        drop = [c for c in ta.column_names if c in TIMINGS]
        assert ta.drop_columns(drop).equals(tb.drop_columns(drop)), rel

    # DatasetReader checks publication of plans/* too
    DatasetReader(out_plan)

    tables = read_windows(out_plan)
    wins = tables["plans/windows"]
    assert wins.num_rows == 2  # 2 trajectories x 1 window each
    assert all(wins["complete"].to_pylist())
    assert all(wins["plan_verified"].to_pylist())
    assert wins["replay_status"].to_pylist() == ["ok", "ok"]
    assert verified_plan_mask(wins, tables["plans/window_steps"]).all()
    assert tables["plans/window_steps"].num_rows == 2 * 4
    assert tables["plans/window_energy"].num_rows == 2 * 5  # H+1 boundaries per window
    assert tables["plans/executions"].num_rows == 2 * 4 * 3  # 4 periods x 3 ticks
    assert executed_mask(tables["plans/executions"]).all()

    # Dry-run mentions planned windows
    from gridfm_datakit_distr.cli import _dry_run

    text = _dry_run(cfg_plan, jobs_of(cfg_plan, cat), tmp_path, out_plan)
    assert "planned windows: 2 per variant" in text

    # Card and stats report both trajectories and plans
    import json

    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app
    from gridfm_datakit_distr.stats.compute import summary, summary_text

    card_text = (out_plan / "README.md").read_text(encoding="utf-8")
    assert "## Planned windows" in card_text
    assert "| `t/q` | `arb` | 2 of 2 | 2 of 2 | 2 | 0 | 0 | 0 |" in card_text
    s = summary(out_plan)
    assert s.trajectories["t/q"].n_complete == 2
    assert s.plans["t/q"].n_verified == 2
    assert s.plans["t/q"].replay_statuses["ok"] == 2
    stext = summary_text(s)
    assert "trajectories: 2/2 complete" in stext
    assert "plans: 2/2 verified" in stext
    res = CliRunner().invoke(app, ["stats", str(out_plan)])
    assert res.exit_code == 0, res.output
    report = json.loads((out_plan / "stats" / "stats.json").read_text(encoding="utf-8"))
    assert report["trajectories"]["t/q"]["n_complete"] == 2
    assert report["plans"]["t/q"]["n_verified"] == 2

    # Removing one plans part breaks publication check
    part = next((out_plan / "plans" / "windows").glob("part-*.parquet"))
    part.unlink()
    with pytest.raises(ValueError, match="incomplete publication of plans/windows"):
        DatasetReader(out_plan)


def test_generate_multi_window_j0_gt_0_and_merge(tmp_path: Path) -> None:
    pytest.importorskip("casadi")
    cat = catalog(tmp_path, names=("a", "b"))
    plans = {
        "run_id": "w2",
        "horizon": 2,
        "stride": 2,
        "storage_mode": "prescribed",
        "charging": [True, False],
        "terminal_rule": "cyclic",
        "tariff": {"buy_eur_per_mwh": [20.0, 120.0], "sell_eur_per_mwh": 0.0},
        "replay": True,
    }
    cfg_a = GenerationConfig.model_validate(
        plan_config(include=("t/a",), start_indices=[40], steps=4, plans=plans)
    )
    cfg_b = GenerationConfig.model_validate(
        plan_config(include=("t/b",), start_indices=[40], steps=4, plans=plans)
    )
    out_a, out_b, out_m = tmp_path / "a", tmp_path / "b", tmp_path / "merged"
    generate(cfg_a, out_a, catalog=cat, root=tmp_path)
    generate(cfg_b, out_b, catalog=cat, root=tmp_path)
    merge([out_a, out_b], out_m)

    tables = read_windows(out_m)
    wins = tables["plans/windows"]
    assert wins.num_rows == 4  # 2 networks x 1 trajectory x 2 windows (j0=0 and j0=2)
    assert sorted(wins["start_step"].to_pylist()) == [0, 0, 2, 2]
    assert all(wins["plan_verified"].to_pylist())
    assert wins["replay_status"].to_pylist() == ["ok"] * 4
