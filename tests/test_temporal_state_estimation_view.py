"""The causal view of a QSTS dataset: whole trajectories of one temporal split, frames that hold
nothing an estimator may not know, a past no later change can reach, and a report that counts
what it streams.

The dataset is the regulated feeder of ``test_qsts_dataset``: two trajectories of six one-minute
outputs on disjoint source rows (``[0, 7)`` and ``[7, 14)`` with the warm-up), so a cutoff at
420 s puts trajectory 0 in train and trajectory 1 in test. The study is that of
``test_temporal_measurements`` (three-minute smart meter windows, late and lost packets).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import shutil
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import scipy.sparse as sp

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import read_table
from gridfm_datakit_distr.io.temporal_splits import make_temporal_splits
from gridfm_datakit_distr.measurements.temporal_types import (
    TEMPORAL_ASSUMPTIONS,
    CausalStepFrame,
)
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.state_estimation.temporal import (
    RollingEstimatorConfig,
    build_rolling_observation,
    build_snapshot_observation,
)
from gridfm_datakit_distr.views.temporal_state_estimation import TemporalStateEstimationDataset
from tests.test_qsts_dataset import CONFIG, catalog
from tests.test_temporal_measurements import LOSSY, STUDY, VARIANT, bits, interrupt, rewrite

LOSSY_STUDY = STUDY.with_updates(**LOSSY)
"""Late, lost and dropped-out packets: absent markers among the past readings."""
CUTOFFS_S = (420, 420)
FORBIDDEN_FIELDS = frozenset(
    {"v_true", "s_drawn", "clean_instantaneous", "truth_steps", "model", "seed", "reader",
     "streamer", "config", "v_source", "setpoints", "study_digest", "placement_digest"}
)  # fmt: skip
"""Names of the truth, the noise seed and handles to the dataset: none may name a frame's field."""


def generate_dataset(root: Path, scenarios: dict[str, Any] | None = None) -> Path:
    """The QSTS dataset of the module doc, or a snapshot dataset of the same feeder."""
    data = copy.deepcopy(CONFIG)
    data["scenarios"]["trajectories"].update({"start_indices": [0, 7], "steps": 6})
    if scenarios is not None:
        data["scenarios"] = scenarios
    generate(GenerationConfig.model_validate(data), root / "out", catalog=catalog(root), root=root)
    return root / "out"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generate_dataset(tmp_path_factory.mktemp("temporal_view"))


@pytest.fixture(scope="module")
def splits(dataset: Path) -> pa.Table:
    table, report = make_temporal_splits(dataset, cutoffs_s=CUTOFFS_S)
    assert (report.n_groups, report.crossing_paths) == (2, 0)
    return table


def walk(value: Any, names: set[str], leaves: list[Any]) -> None:
    """Every field name and leaf value reachable from ``value``."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        assert type(value).__module__.startswith("gridfm_datakit_distr.measurements."), value
        for f in dataclasses.fields(value):
            names.add(f.name)
            walk(getattr(value, f.name), names, leaves)
    elif isinstance(value, tuple | list):
        for item in value:
            walk(item, names, leaves)
    else:
        assert isinstance(value, str | int | float | np.ndarray | sp.sparray | sp.spmatrix) or (
            value is None
        ), type(value)
        leaves.append(value)


# ------------------------------------------------------------------------------ refusals


def test_refuses_a_snapshot_dataset(tmp_path: Path) -> None:
    snapshot = generate_dataset(tmp_path, {"n_scenarios_per_variant": 2})
    assert not any(read_table(snapshot / "scenarios" / "scenario_meta")["trajectory_id"].is_valid())
    with pytest.raises(ValueError, match="snapshot dataset"):
        TemporalStateEstimationDataset(snapshot, STUDY)


def test_refuses_pooled_splits_and_a_split_without_its_table(
    dataset: Path, splits: pa.Table
) -> None:
    assert set(splits["split"].to_pylist()) == {"train", "test"}
    with pytest.raises(ValueError, match="pass split"):
        TemporalStateEstimationDataset(dataset, STUDY, splits)
    with pytest.raises(ValueError, match="temporal split table"):
        TemporalStateEstimationDataset(dataset, STUDY, split="test")


# ------------------------------------------------------------------------------- splits


def test_trajectories_stay_whole_in_their_split(dataset: Path, splits: pa.Table) -> None:
    """Train and test hold one trajectory each, whole, on disjoint source rows; a trajectory of
    the other split is refused, and a table that moves one output of a trajectory elsewhere is
    refused."""
    train = TemporalStateEstimationDataset(dataset, STUDY, splits, split="train")
    test = TemporalStateEstimationDataset(dataset, STUDY, splits, split="test")
    assert train.trajectories() == ((VARIANT, 0),)
    assert test.trajectories() == ((VARIANT, 1),)
    assert TemporalStateEstimationDataset(dataset, STUDY).trajectories() == (
        (VARIANT, 0),
        (VARIANT, 1),
    )
    split_of = dict(
        zip(splits["scenario_id"].to_pylist(), splits["split"].to_pylist(), strict=True)
    )
    for name, data in (("train", train), ("test", test)):
        for path, frames in data.iter_trajectories():
            telemetry = data.telemetry(*path)
            assert len(frames) == len(telemetry.steps) == 6
            assert {split_of[s.scenario_id] for s in telemetry.steps} == {name}
    rows = {
        p["trajectory_id"]: p for p in read_table(dataset / "trajectories" / "paths").to_pylist()
    }
    spans = {
        t: (p["start_index"], p["start_index"] + p["warmup_steps"] + p["steps"])
        for t, p in rows.items()
    }
    assert spans[0][1] <= spans[1][0]  # no source row read by both
    with pytest.raises(ValueError, match="not in the selection"):
        test.causal_frames(VARIANT, 0)
    with pytest.raises(ValueError, match="not in the selection"):
        train.telemetry(VARIANT, 1)
    first = min(sid for sid, name in split_of.items() if name == "train")
    moved = ["val" if sid == first else name for sid, name in split_of.items()]
    at = splits.schema.get_field_index("split")
    cut = splits.set_column(at, splits.schema.field(at), pa.array(moved))
    with pytest.raises(ValueError, match="several splits"):
        TemporalStateEstimationDataset(dataset, STUDY, cut, split="train")


# --------------------------------------------------------------------------- no leakage


def test_frames_hold_nothing_an_estimator_may_not_know(dataset: Path, splits: pa.Table) -> None:
    """Every frame, in time order: causal readings, no truth, clean reading, seed or handle
    among its fields, no stored voltage among its arrays; and an estimator reads it verbatim."""
    data = TemporalStateEstimationDataset(dataset, LOSSY_STUDY)
    n_meter = 0
    for path, frames in data.iter_trajectories():
        telemetry = data.telemetry(*path)
        truth = {t.info.step_idx: t.v_true for t in telemetry.truth_steps}
        assert [f.key.step_idx for f in frames] == [s.step_idx for s in telemetry.steps]
        assert all(a.query_time_s < b.query_time_s for a, b in pairwise(frames))
        for frame in frames:
            assert type(frame) is CausalStepFrame
            assert frame.assumptions == TEMPORAL_ASSUMPTIONS
            assert all(r.present for r in frame.arrived_readings)
            assert all(
                r.arrival_time_s <= frame.query_time_s and r.interval_end_s <= frame.query_time_s
                for r in frame.arrived_readings
            )
            names: set[str] = set()
            leaves: list[Any] = []
            walk(frame, names, leaves)
            assert not names & FORBIDDEN_FIELDS
            stored = {v.tobytes() for v in truth.values() if v is not None}
            arrays = [x for x in leaves if isinstance(x, np.ndarray) and x.dtype.kind == "c"]
            assert not any(x.tobytes() in stored for x in arrays)
            build_snapshot_observation(frame)  # every reading fits the frame's layout
            build_rolling_observation(frame, config=RollingEstimatorConfig())
            n_meter += sum(r.sensor_id.startswith("service_meter@") for r in frame.arrived_readings)
    assert n_meter  # smart meter readings reach the frames, by their layout channel ids
    public = data.study_report().public_dict()
    json.dumps(public, allow_nan=False)
    assert not set(public) & FORBIDDEN_FIELDS
    assert public["public_study_digest"] == LOSSY_STUDY.public_study_digest()
    private = {LOSSY_STUDY.study_digest(), LOSSY_STUDY.placement_digest()}
    assert not private & {v for v in public.values() if isinstance(v, str)}


def test_a_future_change_never_reaches_a_past_frame(dataset: Path, tmp_path: Path) -> None:
    """Every stored voltage and unit power after step k = 4 (t = 300 s) changed: every frame up
    to step k is bit-for-bit the same, though the readings of the later steps change."""
    k = 4
    before = TemporalStateEstimationDataset(dataset, LOSSY_STUDY)
    later = {s.scenario_id for s in before.telemetry(VARIANT, 0).steps if s.step_idx > k}
    copy_ = tmp_path / "copy"
    shutil.copytree(dataset, copy_)

    def scale_voltage(row: dict[str, Any]) -> None:
        if row["scenario_id"] in later:
            row["v_re"], row["v_im"] = 1.03 * row["v_re"], 1.03 * row["v_im"]

    def scale_load(row: dict[str, Any]) -> None:
        if row["scenario_id"] in later:
            row["p_w"] = 1.2 * row["p_w"]

    rewrite(copy_, "scenarios/node_results", scale_voltage)
    rewrite(copy_, "scenarios/loads", scale_load)
    after = TemporalStateEstimationDataset(copy_, LOSSY_STUDY)
    past = [f for f in before.causal_frames(VARIANT, 0) if f.key.step_idx <= k]
    assert len(past) == k + 1
    assert any(r.sensor_id.startswith("service_meter@") for r in past[-1].arrived_readings)
    changed = [f for f in after.causal_frames(VARIANT, 0) if f.key.step_idx <= k]
    assert bits(changed) == bits(past)
    assert bits(after.telemetry(VARIANT, 0).readings) != bits(before.telemetry(VARIANT, 0).readings)
    assert bits(after.causal_frames(VARIANT, 1)) == bits(before.causal_frames(VARIANT, 1))


# ------------------------------------------------------------------------------- report


def test_the_report_counts_what_the_view_streams(
    dataset: Path, splits: pa.Table, tmp_path: Path
) -> None:
    """Step 4 of trajectory 0 fails verification: its frame is gone, and the windows it cuts
    are read as partial ones; every count is that of the telemetry."""
    copy_ = tmp_path / "copy"
    shutil.copytree(dataset, copy_)
    failed = TemporalStateEstimationDataset(dataset, STUDY).telemetry(VARIANT, 0).steps[4]
    interrupt(copy_, {failed.scenario_id: ("converged", "verification_failed")})
    data = TemporalStateEstimationDataset(copy_, STUDY)
    telemetry = [data.telemetry(*p) for p in data.trajectories()]
    frames = [f for _, fs in data.iter_trajectories() for f in fs]
    report = data.study_report()
    assert report is data.study_report()
    assert (report.n_trajectories, report.n_steps_total, report.n_steps_eligible) == (2, 12, 11)
    assert report.n_steps_eligible == len(frames)
    assert 4 not in [f.key.step_idx for f in frames if f.key.trajectory_id == 0]
    assert report.n_readings_total == sum(len(t.readings) for t in telemetry)
    partial = sum(r.is_partial for t in telemetry for r in t.readings)
    assert report.n_partial_readings == partial > 0
    assert (report.split, report.split_digest) == (None, None)
    assert report.study_digest == STUDY.study_digest()
    assert report.placement_digest == STUDY.placement_digest()
    assert report.dataset_manifest_digest == data.dataset_digest
    assert (report.scada_delay_s, report.smart_meter_window_s, report.smart_meter_delay_s) == (
        5, 180, 30
    )  # fmt: skip
    assert (report.voltage_aggregation, report.allow_partial_windows) == ("rms", True)
    assert report.assumptions == TEMPORAL_ASSUMPTIONS
    test = TemporalStateEstimationDataset(dataset, STUDY, splits, split="test").study_report()
    assert (test.split, test.n_trajectories, test.n_steps_total, test.n_partial_readings) == (
        "test", 1, 6, 0
    )  # fmt: skip
    assert test.split_digest is not None
    train = TemporalStateEstimationDataset(dataset, STUDY, splits, split="train").study_report()
    assert train.split_digest not in (None, test.split_digest)
    assert set(report.to_dict()) - set(report.public_dict()) == {"study_digest", "placement_digest"}
