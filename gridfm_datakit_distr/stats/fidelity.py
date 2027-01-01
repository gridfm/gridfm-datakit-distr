"""Distances between the distributions of two datasets, from their histograms.

Two histograms of a quantity are compared on a common grid: :data:`STORED_BINS` bins over the union
of their ranges, each histogram's in-range counts redistributed onto it by linear interpolation of
its cumulative counts (uniform within each of its bins; exact when the ranges agree, as for the
fixed :data:`~gridfm_datakit_distr.stats.physics.RANGES` of the power-flow quantities). On that
grid:

- ``wasserstein_1d``: the 1-Wasserstein (earth mover's) distance between the two distributions,
  each bin's mass at its centre, in the quantity's unit;
- ``jsd``: the Jensen-Shannon divergence in bits, in [0, 1]: 0 for equal distributions, 1 for
  disjoint supports;
- ``entropy_delta``: ``H_a - H_b`` of their normalized entropies
  (:func:`~gridfm_datakit_distr.stats.entropy.normalized_shannon_entropy`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import wasserstein_distance

from gridfm_datakit_distr.stats.entropy import normalized_shannon_entropy
from gridfm_datakit_distr.stats.physics import STORED_BINS, Histogram, NetworkStats

_Binned = tuple[float, float, NDArray[np.float64]]
"""(lo, hi, in-range counts over equal bins)."""


def _pair(counts_a: ArrayLike, counts_b: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    a = np.asarray(counts_a, dtype=np.float64).ravel()
    b = np.asarray(counts_b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(f"{a.size} and {b.size} bins")
    if (a < 0).any() or (b < 0).any() or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("counts must be finite and non-negative")
    return a, b


def wasserstein_1d_hist(counts_a: ArrayLike, counts_b: ArrayLike, lo: float, hi: float) -> float:
    """The 1-Wasserstein distance between two histograms of equal bins over ``[lo, hi]`` (each
    bin's mass at its centre), in the unit of ``lo`` and ``hi``; NaN when either is empty."""
    a, b = _pair(counts_a, counts_b)
    if not (a.sum() > 0 and b.sum() > 0):
        return float("nan")
    centres = lo + (np.arange(a.size) + 0.5) * (hi - lo) / a.size
    return float(wasserstein_distance(centres, centres, a, b))


def jensen_shannon_divergence(counts_a: ArrayLike, counts_b: ArrayLike) -> float:
    """``JSD(p, q) = (KL(p ‖ m) + KL(q ‖ m)) / 2`` in bits (``m = (p + q) / 2``), in [0, 1], of
    the normalized counts over the same bins; NaN when either is empty."""
    a, b = _pair(counts_a, counts_b)
    if not (a.sum() > 0 and b.sum() > 0):
        return float("nan")
    p, q = a / a.sum(), b / b.sum()
    m = (p + q) / 2

    def kl(x: NDArray[np.float64]) -> float:
        nz = x > 0
        return float((x[nz] * np.log2(x[nz] / m[nz])).sum())

    return min(1.0, max(0.0, (kl(p) + kl(q)) / 2))


@dataclass(frozen=True, slots=True)
class DistributionComparison:
    """One quantity of two datasets (``a``, ``b``) on their common grid."""

    quantity: str
    n_a: int
    n_b: int
    """In-range values counted."""
    wasserstein_1d: float
    jsd: float
    entropy_delta: float

    def to_dict(self) -> dict[str, float | int | None]:
        def num(x: float) -> float | None:
            return x if np.isfinite(x) else None

        return {
            "n_a": self.n_a,
            "n_b": self.n_b,
            "wasserstein_1d": num(self.wasserstein_1d),
            "jsd": num(self.jsd),
            "entropy_delta": num(self.entropy_delta),
        }


def _binned(h: Histogram) -> _Binned:
    return h.lo, h.hi, h.counts[: h.bins].astype(np.float64)


def _rebin(h: _Binned, lo: float, hi: float) -> NDArray[np.float64]:
    """``h``'s counts on ``STORED_BINS`` bins over ``[lo, hi]`` (a range containing ``h``'s)."""
    h_lo, h_hi, counts = h
    cdf = np.r_[0.0, np.cumsum(counts)]
    edges = np.linspace(h_lo, h_hi, counts.size + 1)
    return np.diff(np.interp(np.linspace(lo, hi, STORED_BINS + 1), edges, cdf))


def _pool(hs: Sequence[_Binned]) -> _Binned:
    lo, hi = min(h[0] for h in hs), max(h[1] for h in hs)
    return lo, hi, np.sum([_rebin(h, lo, hi) for h in hs], axis=0)


def compare_histograms(
    quantity: str, a: Histogram | _Binned, b: Histogram | _Binned
) -> DistributionComparison:
    """``a`` against ``b`` on their common grid."""
    ha = _binned(a) if isinstance(a, Histogram) else a
    hb = _binned(b) if isinstance(b, Histogram) else b
    lo, hi = min(ha[0], hb[0]), max(ha[1], hb[1])
    ca, cb = _rebin(ha, lo, hi), _rebin(hb, lo, hi)
    return DistributionComparison(
        quantity=quantity,
        n_a=round(float(ha[2].sum())),
        n_b=round(float(hb[2].sum())),
        wasserstein_1d=wasserstein_1d_hist(ca, cb, lo, hi),
        jsd=jensen_shannon_divergence(ca, cb),
        entropy_delta=normalized_shannon_entropy(ca) - normalized_shannon_entropy(cb),
    )


Histograms = Mapping[str, NetworkStats] | Mapping[str, Mapping[str, Histogram]]
"""Network id -> its histograms by quantity: :func:`~gridfm_datakit_distr.stats.physics.physics`'s
result, or :attr:`~gridfm_datakit_distr.stats.diversity.Diversity.histograms`."""


def _by_network(stats: Histograms) -> dict[str, dict[str, _Binned]]:
    return {
        nid: {
            q: _binned(h)
            for q, h in (s.histograms if isinstance(s, NetworkStats) else s).items()
            if h.n
        }
        for nid, s in stats.items()
    }


def compare_datasets(
    stats_a: Histograms, stats_b: Histograms, *, pooled: bool = False
) -> dict[str, dict[str, DistributionComparison]]:
    """Network id -> quantity -> the comparison of ``stats_a`` with ``stats_b``, for the networks
    and quantities with values in both; ``pooled``: all networks' histograms of a quantity summed
    (on the union of their ranges) into one network ``"pooled"``."""
    a, b = _by_network(stats_a), _by_network(stats_b)
    if pooled:
        a, b = ({"pooled": _pool_networks(x)} for x in (a, b))
    return {
        nid: {
            q: compare_histograms(q, a[nid][q], b[nid][q]) for q in sorted(a[nid].keys() & b[nid])
        }
        for nid in sorted(a.keys() & b.keys())
    }


def _pool_networks(by_network: Mapping[str, Mapping[str, _Binned]]) -> dict[str, _Binned]:
    names = sorted({q for hs in by_network.values() for q in hs})
    return {q: _pool([hs[q] for hs in by_network.values() if q in hs]) for q in names}
