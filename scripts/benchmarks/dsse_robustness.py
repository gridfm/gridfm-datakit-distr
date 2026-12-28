"""Robustness of state estimation to one stress factor at a time, on the runner of
``scripts/benchmarks/dsse_study.py`` (its protocol: capped evaluation split, priors fitted on the
training split alone, matched keys, estimator-visible inputs only). A research script, not part
of the package's API: import it from the repository root
(``from scripts.benchmarks.dsse_robustness import run_robustness_study``).

At one share, with population priors, each arm changes one factor of a clean Gaussian baseline:
``dropout`` (:data:`DROPOUT` of the sensors out), ``bias`` (:data:`BIAS_SIGMAS` sigmas on the
first voltage-magnitude channel of each network), ``outliers`` (:data:`OUTLIER_RATE` of the
readings off by ``outlier_scale`` sigmas) solved with the squared (``outliers_wls``) and the
Huber (``outliers_huber``) loss, and ``phasor`` (a synchronized head phasor, angles referenced to
it). Arms are compared to the baseline, and Huber to WLS, on the samples both solve
(:func:`~gridfm_datakit_distr.evaluation.state_estimation.compare_dsse_reports`: a customer
subset only where it holds the same pairs in both, so a lost voltage reading moves a sample out
of the dropout arm's comparison of that subset).

Each outlier arm has its detector: it flags the channels whose whitened residual exceeds the
threshold that maximizes F1 against the validation samples' hidden bad-data masks
(:func:`~gridfm_datakit_distr.state_estimation.robust.calibrate_bad_data_threshold`); the test
samples never move it. Nothing here imports the engine or CasADi.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

from gridfm_datakit_distr.evaluation.metrics import ConfusionCounts
from gridfm_datakit_distr.evaluation.state_estimation import (
    PairedComparison,
    _plain,
    compare_dsse_reports,
)
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.measurements.config import MeasurementConfig, NoiseConfig
from gridfm_datakit_distr.measurements.noise import channel_sigmas
from gridfm_datakit_distr.measurements.types import MeasurementLayout
from gridfm_datakit_distr.state_estimation.priors import fit_service_priors
from gridfm_datakit_distr.state_estimation.robust import (
    CalibratedThreshold,
    calibrate_bad_data_threshold,
)
from scripts.benchmarks.dsse_study import (
    Solver,
    StudyCellResult,
    StudyProvenance,
    _at,
    _cell,
    _distinct,
    _provenance,
    _Run,
    _run,
    _Variant,
    capped_split,
)

ARMS = ("baseline", "dropout", "bias", "outliers_wls", "outliers_huber", "phasor")
DROPOUT = 0.10
BIAS_SIGMAS = 5.0
OUTLIER_RATE = 0.05


@dataclass(frozen=True, slots=True)
class BadDataResult:
    """A detector's threshold, calibrated on validation samples, and its counts on the test
    present channels (with their precision, recall and F1 in :meth:`to_dict` form)."""

    calibration: CalibratedThreshold
    test: ConfusionCounts | None


@dataclass(frozen=True, slots=True)
class RobustnessArmResult:
    """One arm: its study (seedless digest), its samples as a cell, and its detector."""

    arm: str
    public_study_digest: str
    cell: StudyCellResult
    bad_data: BadDataResult | None = None


@dataclass(frozen=True, slots=True)
class RobustnessStudyReport:
    """:func:`run_robustness_study`: provenance, each arm, and the paired comparisons:
    ``<arm>_vs_baseline`` (``a`` the baseline) and ``outliers_huber_vs_outliers_wls`` (``a``
    WLS)."""

    provenance: StudyProvenance
    share: float
    solver: str
    val_split: str
    arms: tuple[RobustnessArmResult, ...]
    paired: dict[str, PairedComparison]
    wall_time_s: float

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready values, NaN (undefined) as None."""
        out = _plain(self)
        assert isinstance(out, dict)
        return out


def _calibrated(run: _Run) -> CalibratedThreshold | None:
    """The F1-best threshold on ``run``'s validation residuals; None when nothing calibrates
    (no solved sample, or no bad channel among them)."""
    if not run.bad_data:
        return None
    residuals, present, masks = zip(*run.bad_data, strict=True)
    try:
        return calibrate_bad_data_threshold(residuals, present, masks)
    except ValueError:
        return None


def _bias(layouts: Mapping[str, MeasurementLayout], config: MeasurementConfig) -> dict[str, float]:
    """:data:`BIAS_SIGMAS` sigmas on the first voltage-magnitude channel of each network."""
    out = {}
    for layout in layouts.values():
        sigmas = channel_sigmas(layout, config)
        for channel, sigma in zip(layout.channels, sigmas.tolist(), strict=True):
            if channel.kind == "v_mag":
                out[channel.channel_id] = BIAS_SIGMAS * sigma
                break
    return out


def run_robustness_study(
    reader: DatasetReader,
    base_config: MeasurementConfig,
    splits: pa.Table | Path,
    *,
    eval_split: str = "test",
    val_split: str = "val",
    train_split: str = "train",
    share: float = 0.30,
    solver: Solver = "sparse",
    max_scenarios_per_feeder: int = 20,
) -> RobustnessStudyReport:
    """The arms of the module doc at ``share`` on the capped ``eval_split`` samples, each from
    the clean Gaussian baseline of ``base_config`` (its noise replaced), with population priors
    fitted on ``train_split`` and detectors calibrated on ``val_split``. ``ValueError`` if two
    splits are one."""
    _distinct(eval_split, train_split, val_split)
    start = time.perf_counter()
    test = capped_split(reader, splits, eval_split, max_scenarios_per_feeder)
    val = capped_split(reader, splits, val_split, max_scenarios_per_feeder)
    priors = fit_service_priors(reader, splits, train_split=train_split)
    clean = _at(base_config, share, base_config.placement_id, base_config.replicate)
    clean = clean.with_updates(noise=NoiseConfig())
    wls, huber = _Variant(priors), _Variant(priors, "huber")
    baseline = _run(reader, clean, test, eval_split, solver, {"wls": wls})["wls"]
    outliers = clean.with_updates(noise=NoiseConfig(outlier_rate=OUTLIER_RATE))
    bias = _bias(baseline.layouts, clean)
    configs = {
        "baseline": clean,
        "dropout": clean.with_updates(noise=NoiseConfig(sensor_dropout=DROPOUT)),
        "bias": clean.with_updates(noise=NoiseConfig(bias_by_sensor=bias)),
        "outliers_wls": outliers,
        "outliers_huber": outliers,
        "phasor": clean.with_updates(
            head=clean.head.with_updates(synchronized_phasor=True), reference="synchronized"
        ),
    }
    losses = {"outliers_wls": wls, "outliers_huber": huber}
    on_val = _run(reader, outliers, val, val_split, solver, losses)
    calibrated = {name: _calibrated(run) for name, run in on_val.items()}
    detectors = {
        name: dataclasses.replace(v, threshold=c.threshold if (c := calibrated[name]) else None)
        for name, v in losses.items()
    }
    runs = {"baseline": baseline}
    for name in ("dropout", "bias", "phasor"):
        runs[name] = _run(reader, configs[name], test, eval_split, solver, {name: wls})[name]
    runs |= _run(reader, outliers, test, eval_split, solver, detectors)
    arms = []
    for name in ARMS:
        run, calibration = runs[name], calibrated.get(name)
        bad = None
        if calibration is not None:
            test_counts = None if run.report is None else run.report.pooled.bad_data
            bad = BadDataResult(calibration, test_counts)
        cell = _cell(share, "population", [run], None, (1, 1), 1)
        arms.append(RobustnessArmResult(name, configs[name].public_study_digest(), cell, bad))
    paired = {}
    pairs = [(f"{n}_vs_baseline", "baseline", n) for n in ARMS[1:]]
    for label, a, b in [*pairs, ("outliers_huber_vs_outliers_wls", *ARMS[3:5])]:
        report_a, report_b = runs[a].report, runs[b].report
        if report_a is not None and report_b is not None:
            paired[label] = compare_dsse_reports(report_a, report_b)
    return RobustnessStudyReport(
        provenance=_provenance(
            base_config, baseline, eval_split, train_split, {"population": priors}
        ),
        share=share,
        solver=solver,
        val_split=val_split,
        arms=tuple(arms),
        paired=paired,
        wall_time_s=time.perf_counter() - start,
    )
