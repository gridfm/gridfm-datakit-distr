"""Shannon entropy of counts and histograms.

For counts ``c_b >= 0`` over ``B`` bins with ``p_b = c_b / Σ c``, the Shannon entropy is
``H = -Σ_{p_b > 0} p_b ln p_b`` (nats) and the normalized entropy ``H / ln B`` lies in [0, 1]: 1
for an even spread over the ``B`` bins, 0 for a single occupied bin. A histogram's entropy is that
of its in-range counts merged to :data:`~gridfm_datakit_distr.stats.physics.STORED_BINS` bins; the
two tail counts of :class:`~gridfm_datakit_distr.stats.physics.Histogram` (below ``lo``, at or above
``hi``) are excluded, so it measures the spread over the histogram's range and depends on it.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from gridfm_datakit_distr.stats.physics import STORED_BINS, Histogram


def _counts(counts: ArrayLike) -> NDArray[np.float64]:
    c = np.asarray(counts, dtype=np.float64).ravel()
    if (c < 0).any() or not np.isfinite(c).all():
        raise ValueError("counts must be finite and non-negative")
    return c


def shannon_entropy(counts: ArrayLike) -> float:
    """``-Σ p ln p`` (nats) of ``counts``; NaN when they sum to 0. ``ValueError`` on a negative
    or non-finite count."""
    c = _counts(counts)
    total = c.sum()
    if not total > 0:
        return float("nan")
    p = c[c > 0] / total
    return float(-(p * np.log(p)).sum()) + 0.0  # + 0.0: no -0.0 for a single bin


def normalized_shannon_entropy(counts: ArrayLike, n_bins: int | None = None) -> float:
    """``H / ln B`` in [0, 1] of ``counts`` over ``B = n_bins`` bins (default: ``len(counts)``;
    bins not listed count 0); NaN when the counts sum to 0 or ``B <= 1``. ``ValueError`` when
    ``counts`` has more than ``n_bins`` entries, or on a negative or non-finite count."""
    c = _counts(counts)
    b = c.size if n_bins is None else n_bins
    if c.size > b:
        raise ValueError(f"{c.size} counts for {b} bins")
    h = shannon_entropy(c)
    if b <= 1 or math.isnan(h):
        return float("nan")
    return min(1.0, h / math.log(b))


def histogram_entropy(h: Histogram) -> float:
    """The normalized entropy of ``h``'s in-range counts at ``STORED_BINS`` bins (NaN: none)."""
    return normalized_shannon_entropy(h.stored_counts()[:STORED_BINS])


def histogram(lo: float, hi: float) -> Histogram:
    """``STORED_BINS`` bins over ``[lo, hi]``, ``hi`` included (the range is widened by a relative
    1e-9 so that the maximum is not counted as above it); ``lo == hi`` (a constant) gets width 1,
    all its values in the first bin."""
    width = hi - lo
    pad = max(width * 1e-9, float(np.spacing(abs(hi))) * 16) if width > 0 else 1.0
    return Histogram(lo, hi + pad, STORED_BINS)


def value_histogram(values: ArrayLike) -> Histogram:
    """A :func:`histogram` over the finite ``values``' own ``[min, max]``, filled with them."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    h = histogram(float(v.min()), float(v.max())) if v.size else histogram(0.0, 0.0)
    h.add(v)
    return h
