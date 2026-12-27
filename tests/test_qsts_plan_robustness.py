"""Regressions of planned windows on QSTS paths (needs the ``opf`` extra): what must never cost a
trajectory its baseline, and what bounds a window's replay.

- A tariff the coupled solver refuses is refused by the config, before anything runs.
- A variant without storage units publishes its baseline with an incomplete window.
- A path without a warm-up replays its window from the declared initial energy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("casadi")

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.windows import read_windows
from gridfm_datakit_distr.opf.temporal import Tariff, TemporalInputs, resolve
from gridfm_datakit_distr.solve.executor import generate
from tests.test_qsts_dataset import TIMINGS, parquet_files
from tests.test_qsts_plans_generate import DEFAULT_PLANS, catalog, plan_config


def generated(root: Path, *raws: dict[str, Any]) -> list[Path]:
    """Each config generated into ``root/<i>`` on one catalog, every unit done."""
    cat, outs = catalog(root), []
    for i, raw in enumerate(raws):
        out = root / str(i)
        m = generate(GenerationConfig.model_validate(raw), out, catalog=cat, root=root)
        assert all(u.status == "done" for u in m.units.values()), [
            u.message for u in m.units.values()
        ]
        outs.append(out)
    return outs


def assert_same_baseline(base: Path, planned: Path) -> None:
    """``planned`` holds ``base``'s files, timings aside, plus its ``plans/*``."""
    a = parquet_files(base)
    b = {k: v for k, v in parquet_files(planned).items() if not k.startswith("plans/")}
    assert sorted(a) == sorted(b)
    for rel, path in a.items():
        ta, tb = pq.read_table(path), pq.read_table(b[rel])
        drop = [c for c in ta.column_names if c in TIMINGS]
        assert ta.drop_columns(drop).equals(tb.drop_columns(drop)), rel


def with_and_without_plans(**edit: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """One trajectory's config without and with :data:`DEFAULT_PLANS`, ``edit`` applied to
    ``scenarios.storage``, ``storage`` and ``scenarios.trajectories`` alike."""
    raws = []
    for plans in (None, DEFAULT_PLANS):
        raw = plan_config(start_indices=[40], plans=plans)
        raw["scenarios"]["storage"].update(edit.get("scenario_storage", {}))
        raw["storage"].update(edit.get("storage", {}))
        raw["scenarios"]["trajectories"].update(edit.get("trajectories", {}))
        raws.append(raw)
    return raws[0], raws[1]


# ----------------------------------------------------------------------------- tariffs


@pytest.mark.parametrize(
    ("buy", "sell"),
    [
        ([0.0, 20.0, 120.0, 120.0], 0.0),  # export at import in period 0 only: a mix
        ([20.0, 20.0, 120.0, 120.0], [20.0, 0.0, 0.0, 0.0]),  # a mix
        (20.0, -1.0),  # a negative export price
        (20.0, 30.0),  # an inversion
        ([20.0, 20.0, 120.0, 120.0], 0.0),  # below import in every period
        ([20.0, 20.0, 120.0, 120.0], [20.0, 20.0, 120.0, 120.0]),  # equal in every period
        (0.0, 0.0),
    ],
)
def test_the_config_refuses_exactly_the_tariffs_the_solver_refuses(
    buy: float | list[float], sell: float | list[float]
) -> None:
    raw = plan_config(
        plans={**DEFAULT_PLANS, "tariff": {"buy_eur_per_mwh": buy, "sell_eur_per_mwh": sell}}
    )
    inputs = TemporalInputs(
        dt_s=[900.0] * 4, tariff=Tariff(buy_eur_per_mwh=buy, sell_eur_per_mwh=sell)
    )
    try:
        resolve(inputs, np.full(4, 0.25), 0, 0)
    except ValueError:
        with pytest.raises(ValueError, match="sell_eur_per_mwh"):
            GenerationConfig.model_validate(raw)
    else:
        GenerationConfig.model_validate(raw)


# ----------------------------------------------------------------------------- generate


def test_a_variant_without_storage_units_publishes_its_baseline_and_an_incomplete_window(
    tmp_path: Path,
) -> None:
    base, planned = generated(tmp_path, *with_and_without_plans(storage={"share": 0.1}))
    assert pq.read_table(planned / "trajectories/storage").num_rows == 0  # seed 3 drew no unit
    assert_same_baseline(base, planned)
    assert DatasetReader(planned).meta.num_rows == 4
    tables = read_windows(planned)
    rows = tables["plans/windows"].to_pylist()
    assert [(w["complete"], w["plan_verified"], w["failure_reason"]) for w in rows] == [
        (False, False, "no storage units to plan")
    ]
    assert all(t.num_rows == 0 for name, t in tables.items() if name != "plans/windows")


def test_a_path_without_warm_up_replays_its_window_from_the_declared_energy(
    tmp_path: Path,
) -> None:
    _, raw = with_and_without_plans(trajectories={"warmup_steps": 0})
    (out,) = generated(tmp_path, raw)
    tables = read_windows(out)
    rows = tables["plans/windows"].to_pylist()
    assert [(w["plan_verified"], w["replay_status"]) for w in rows] == [(True, "ok")]
    starts = tables["plans/executions"]["start_s"].to_numpy()
    assert starts.min() == 0  # the first period is commanded from the path's start
