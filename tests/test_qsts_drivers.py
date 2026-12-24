"""Correlated drivers on the QSTS runner and in datasets (B13 D02).

PV, wind, a varying source voltage and a varying source unbalance drive the live path and its
frozen labels identically: every label verifies against the live state, the units' rows are
stored, and the same config gives the same dataset whatever the chunk size or worker count.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader, read_table
from gridfm_datakit_distr.opf.support import TOLERANCE_PU
from gridfm_datakit_distr.solve.executor import generate
from tests import test_qsts_dataset as qd
from tests.test_qsts_runner import assert_same_outputs, build, qsts_config, regulated

NOON = 12 * 3600
DRIVERS: dict[str, Any] = {
    "source_voltage_pu": {"mean": 1.0, "sigma": 0.01, "tau_s": 300, "lower": 0.97, "upper": 1.03},
    "source_unbalance": {"mean": 0.01, "sigma": 0.004, "tau_s": 300, "upper": 0.02,
                         "angle_sigma_rad": 0.1},
    "cloudiness": {"mean": 0.4, "sigma": 0.2, "tau_s": 300, "residual_sigma": 0.1},
    "wind_capacity_factor": {"mean": 0.5, "sigma": 0.2, "tau_s": 600},
    "solar_day_of_year": 172,
}  # fmt: skip
DER: dict[str, Any] = {
    "pv": {"penetration": 1.0, "kwp": 60.0},
    "wind": {"penetration": 1.0, "kw": 40.0},
}


def driven(**kw: Any) -> dict[str, Any]:
    return qsts_config(extra_scenarios=copy.deepcopy(DRIVERS), extra=copy.deepcopy(DER), **kw)


def test_driven_labels_verify_and_repeat(tmp_path: Path) -> None:
    """Every output of a driven path is a verified label at its drawn PV, wind and unbalanced
    source; a second run of the same path repeats it exactly."""
    cfg = driven(step_s=10, steps=6, warmup=2)
    rows = [100.0 + 20 * k for k in range(8)]
    runner, _, _ = build(tmp_path, regulated(50), cfg, rows, start_time_s=NOON)
    assert runner.pv is not None
    assert runner.wind is not None
    assert runner.unbalance_live is not None
    path = runner.run_path(0)
    assert path.failure is None
    for o in path.outputs:
        assert o.transition == "ok"
        assert o.outcome.pf_status == "converged", o.outcome.message
        assert o.frozen_gap_pu is not None
        assert o.frozen_gap_pu < TOLERANCE_PU
        assert o.outcome.pv_p_w is not None
        assert (o.outcome.pv_p_w > 0).all()  # noon
        assert o.outcome.wind_p_w is not None
        assert 0.0 < o.outcome.source_u2 <= 0.02
        assert o.outcome.source_u2_angle_rad is not None
    assert len({o.outcome.source_v_pu for o in path.outputs}) > 1  # the source varies
    assert len({float(o.outcome.pv_p_w[0]) for o in path.outputs}) > 1  # clouds move
    assert_same_outputs(path, runner.run_path(0))
    assert runner.run_path(0).source_digest == path.source_digest


def test_constant_drivers_keep_the_balanced_fixed_source(tmp_path: Path) -> None:
    """The defaults are constants: 1 pu balanced source, no unbalance source in either context,
    the digest of the source voltage alone (as before the drivers existed)."""
    runner, _, _ = build(tmp_path, regulated(50), qsts_config(), [100.0, 150.0, 200.0])
    assert runner.unbalance_live is None
    assert runner.unbalance_label is None
    path = runner.run_path(0)
    assert {o.outcome.source_v_pu for o in path.outputs} == {1.0}
    assert {o.outcome.source_u2_angle_rad for o in path.outputs} == {None}


# ------------------------------------------------------------------------------- datasets


def driven_config(**settings: Any) -> GenerationConfig:
    data = copy.deepcopy(qd.CONFIG)
    data["scenarios"].update(copy.deepcopy(DRIVERS))
    data.update(copy.deepcopy(DER))
    data["settings"].update(settings)
    return GenerationConfig.model_validate(data)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("driven")
    generate(driven_config(), root / "out", catalog=qd.catalog(root), root=root)
    return root / "out"


def test_a_driven_dataset_records_units_and_driver_counters(dataset: Path) -> None:
    meta = qd.meta_of(dataset)
    assert {r["pf_status"] for r in meta} == {"converged"}
    assert all(r["source_u2"] > 0 for r in meta)
    der = read_table(dataset / "scenarios" / "der").to_pylist()
    kinds = {r["der_type"] for r in der}
    assert kinds == {"pv", "wind"}
    assert len(der) == len(meta) * 6  # 3 PV + 3 wind units per output
    assert all(r["p_w"] == 0 for r in der if r["der_type"] == "pv")  # 00:01 to 00:16: night
    assert any(r["p_w"] > 0 for r in der if r["der_type"] == "wind")
    for path in qd.paths_of(dataset):
        assert path["solar_day_of_year"] == 172
        consumed = path["warmup_steps"] + path["steps"]
        assert 0 <= path["n_clipped_source_v"] <= consumed
        assert 0 <= path["n_clipped_source_u2"] <= consumed
        assert 0 <= path["n_clipped_cloudiness"] <= 3 * consumed
        assert 0 <= path["n_clipped_wind"] <= 3 * consumed
    DatasetReader(dataset).scenarios([r["scenario_id"] for r in meta])


@pytest.mark.parametrize(("chunk_size", "workers"), [(1, 1), (3, 2)])
def test_drivers_ignore_chunks_and_workers(
    dataset: Path, tmp_path: Path, chunk_size: int, workers: int
) -> None:
    """Draws are keyed by the source row: changing the parts or the processes changes no value
    (only the part layout of the files, compared row by row)."""
    out = tmp_path / "out"
    cfg = driven_config(chunk_size=chunk_size, num_processes=workers)
    generate(cfg, out, catalog=qd.catalog(tmp_path), root=tmp_path)
    for table in ("scenarios/scenario_meta", "scenarios/der", "scenarios/node_results",
                  "trajectories/paths"):  # fmt: skip
        a, b = read_table(dataset / table), read_table(out / table)
        keys = [c for c in ("scenario_id", "trajectory_id", "element_idx", "node_idx")
                if c in a.column_names]  # fmt: skip
        drop = [c for c in a.column_names if c in qd.TIMINGS]
        a, b = (t.drop_columns(drop).sort_by([(k, "ascending") for k in keys]) for t in (a, b))
        assert a.equals(b), table
    v = read_table(out / "scenarios" / "scenario_meta").column("source_v_pu").to_numpy()
    assert np.unique(v).size > 1
