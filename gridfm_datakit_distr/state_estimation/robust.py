"""Bad-data detection on the whitened residuals of an estimate, calibrated on validation data.

Robust estimation itself is :func:`~gridfm_datakit_distr.state_estimation.wls.solve_wls_dense`
with a robust loss (``WLSConfig(loss="huber")`` or ``soft_l1``) and, for correlated errors, the
:class:`~gridfm_datakit_distr.measurements.corruptions.WhiteningTransform` of the corrupted
observations: every reading stays in the fit, a gross error pulls with a bounded force.

Bad data. A channel is flagged when its whitened residual exceeds a threshold. The threshold is
calibrated on validation samples against their hidden ``bad_data_mask``, never on the test
samples it is then applied to. Flags are reported, never acted on. Residuals are given per
channel, in layout order, 0 (or anything finite) on absent channels: the estimate's
``weighted_residuals`` spread over its present mask.

Experimental: a research baseline, imported from this module (not the package root).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

Criterion = Literal["f1", "fpr"]


def flag_bad_data(
    channel_residuals: NDArray[np.float64], present: NDArray[np.bool_], *, threshold: float
) -> NDArray[np.bool_]:
    """The present channels whose ``|residual|`` exceeds ``threshold``; a new array, the
    observations untouched."""
    r, mask = _aligned(channel_residuals, present)
    if not (math.isfinite(threshold) and threshold >= 0):
        raise ValueError(f"threshold must be finite and >= 0, got {threshold}")
    return np.asarray(mask & (np.abs(r) > threshold), dtype=np.bool_)


def score_bad_data_detection(
    flagged: NDArray[np.bool_], truth_mask: NDArray[np.bool_], present: NDArray[np.bool_]
) -> tuple[int, int, int, int]:
    """``(tp, fp, fn, tn)`` of ``flagged`` against ``truth_mask`` over the present channels."""
    f, b, p = (np.asarray(a) for a in (flagged, truth_mask, present))
    if not (f.dtype == b.dtype == p.dtype == np.bool_ and f.shape == b.shape == p.shape):
        raise ValueError("flagged, truth_mask and present must be boolean arrays of one shape")
    f, b = f[p], b[p]
    return int((f & b).sum()), int((f & ~b).sum()), int((~f & b).sum()), int((~f & ~b).sum())


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall and F1; a ratio with a zero denominator is 0."""

    def ratio(a: int, b: int) -> float:
        return a / b if b else 0.0

    return ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)


@dataclass(frozen=True, slots=True)
class CalibratedThreshold:
    """A bad-data threshold and its scores on the validation channels it was chosen on."""

    threshold: float
    """A channel is flagged when ``|residual| > threshold``."""
    criterion: Criterion
    val_precision: float
    val_recall: float
    val_f1: float
    val_fpr: float
    n_val_channels: int
    n_val_bad: int


def calibrate_bad_data_threshold(
    val_abs_residuals: Sequence[NDArray[np.float64]],
    val_present: Sequence[NDArray[np.bool_]],
    val_bad_masks: Sequence[NDArray[np.bool_]],
    *,
    criterion: Criterion = "f1",
    target_fpr: float = 0.01,
) -> CalibratedThreshold:
    """The threshold, among the pooled present validation residuals, that maximizes F1 (ties to
    the larger threshold) under ``f1``, or the smallest whose false-positive rate is at most
    ``target_fpr`` under ``fpr``. Validation samples only: per sample, the residuals of every
    channel, the present channels and the hidden bad-data mask."""
    if criterion not in get_args(Criterion):
        raise ValueError(f"unknown criterion {criterion!r}; one of {get_args(Criterion)}")
    if not (math.isfinite(target_fpr) and 0.0 <= target_fpr <= 1.0):
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}")
    if not len(val_abs_residuals) == len(val_present) == len(val_bad_masks) > 0:
        raise ValueError("one residual array, present mask and bad-data mask per sample needed")
    pooled_r, pooled_b = [], []
    for r, p, b in zip(val_abs_residuals, val_present, val_bad_masks, strict=True):
        residual, mask = _aligned(r, p)
        bad = np.asarray(b)
        if bad.dtype != np.bool_ or bad.shape != mask.shape:
            raise ValueError("a bad-data mask must be boolean, aligned with its residuals")
        pooled_r.append(np.abs(residual[mask]))
        pooled_b.append(bad[mask])
    r_all, b_all = np.concatenate(pooled_r), np.concatenate(pooled_b)
    n, n_bad = r_all.size, int(b_all.sum())
    if n == 0 or (criterion == "f1" and n_bad == 0) or (criterion == "fpr" and n_bad == n):
        raise ValueError(f"{n} present validation channels, {n_bad} bad: nothing to calibrate")
    order = np.argsort(r_all, kind="stable")
    r_sorted, bad_below = r_all[order], np.concatenate(([0], np.cumsum(b_all[order])))
    candidates = np.unique(r_sorted)  # flag strictly above each; the largest flags nothing
    above = n - np.searchsorted(r_sorted, candidates, side="right")
    tp = n_bad - bad_below[n - above]
    fp = above - tp
    if criterion == "f1":
        f1 = 2 * tp / (2 * tp + fp + (n_bad - tp))
        pick = int(np.flatnonzero(f1 == f1.max())[-1])
    else:
        pick = int(np.flatnonzero(fp <= target_fpr * (n - n_bad))[0])
    t_tp, t_fp = int(tp[pick]), int(fp[pick])
    precision, recall, f1_score = precision_recall_f1(t_tp, t_fp, n_bad - t_tp)
    return CalibratedThreshold(
        threshold=float(candidates[pick]),
        criterion=criterion,
        val_precision=precision,
        val_recall=recall,
        val_f1=f1_score,
        val_fpr=t_fp / (n - n_bad) if n > n_bad else 0.0,
        n_val_channels=n,
        n_val_bad=n_bad,
    )


def _aligned(
    residuals: NDArray[np.float64], present: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    r, p = np.asarray(residuals, dtype=np.float64), np.asarray(present)
    if p.dtype != np.bool_ or r.ndim != 1 or p.shape != r.shape:
        raise ValueError("residuals and a boolean present mask of one 1-D shape needed")
    if not np.isfinite(r[p]).all():
        raise ValueError("present residuals must be finite")
    return r, p
