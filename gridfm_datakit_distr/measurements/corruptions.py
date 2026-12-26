"""Stress-test corruptions of the measurements: correlated errors, fixed biases, gross errors,
and the whitening an estimator needs to weigh correlated readings.

Principle. The clean readings, the sensor outages and the standardized errors ``eps`` are those of
:func:`~gridfm_datakit_distr.measurements.noise.simulate_observations`, drawn from the same seed
tree (its module doc); each corruption is a separate, deterministic stage on top:

1. correlated errors: on a :class:`CovarianceBlock` of covariance ``C = L Lᵀ`` (Cholesky) the
   error is ``L @ eps``, ``eps`` drawn by channel id under ``GAUSSIAN_STREAM`` as everywhere
   else, so ``C`` diagonal gives back ``sigma * eps`` and every channel outside a block keeps its
   draw. ``pq_correlation`` pairs the P and Q readings of one meter at one location;
2. fixed bias: ``bias_by_sensor`` adds a constant by channel id and by sensor id (both when both
   are given);
3. gross errors: under ``OUTLIER_STREAM`` each channel draws ``u, w ~ U(0, 1)`` by its id; it is
   an outlier when ``u < outlier_rate`` (so an outlier at one rate is one at every larger rate),
   offset by ``± outlier_scale * sigma``, the sign ``+`` when ``w < 0.5``;
4. outages and the synchronized-phasor reference: as ``simulate_observations``.

With no bias, no outlier and no correlation the observations are bit-for-bit those of
``simulate_observations``. The corruptions are evaluator-side truth (:class:`CorruptionMetadata`,
with the ``bad_data_mask`` a detector is scored against); they never enter the
:class:`~gridfm_datakit_distr.measurements.types.ObservationSet`, and no reading is deleted.

Whitening. A block's error covariance restricted to its *present* channels is the marginal
``C_pp`` (a Gaussian's marginal is the sub-matrix), so after an outage the weight of the
surviving readings is ``L_pp⁻¹``, ``L_pp = chol(C_pp)``: a lone survivor gets ``1 / sigma``,
never a share of a dropped channel's error. :class:`WhiteningTransform` holds ``W``, block
lower-triangular with ``W C_present Wᵀ = I``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import overload

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from numpy.typing import NDArray

from gridfm_datakit_distr.measurements.config import MeasurementConfig, NoiseConfig
from gridfm_datakit_distr.measurements.noise import (
    GAUSSIAN_STREAM,
    OUTLIER_STREAM,
    UNSYNCHRONIZED,
    _frozen,
    _rng,
    _tag,
    simulate_observations,
)
from gridfm_datakit_distr.measurements.types import MeasurementLayout, ObservationSet, SampleKey
from gridfm_datakit_distr.model.ids import network_key

PHASOR_PARTS = {"v_re": ("v", "re"), "v_im": ("v", "im"), "i_re": ("i", "re"), "i_im": ("i", "im")}
"""Synchronized phasor channel kinds: their quantity and component."""
_PQ_PARTS = {
    "p_service": ("service", "p"),
    "q_service": ("service", "q"),
    "p_terminal": ("terminal", "p"),
    "q_terminal": ("terminal", "q"),
}


@dataclass(frozen=True, slots=True, eq=False)
class CovarianceBlock:
    """The joint error covariance of a few channels (units squared), read-only."""

    channel_indices: tuple[int, ...]
    """Distinct indices into the layout's channels."""
    covariance: NDArray[np.float64]
    """``(k, k)``, symmetric and strictly positive definite."""

    def __post_init__(self) -> None:
        idx = tuple(int(i) for i in self.channel_indices)
        k = len(idx)
        if k == 0 or len(set(idx)) != k or min(idx) < 0:
            raise ValueError(f"covariance block: distinct indices >= 0 needed, got {idx}")
        cov = np.array(self.covariance, dtype=np.float64, copy=True)
        if cov.shape != (k, k) or not np.isfinite(cov).all():
            raise ValueError(f"covariance block {idx}: a finite ({k}, {k}) matrix needed")
        if not np.allclose(cov, cov.T):
            raise ValueError(f"covariance block {idx}: not symmetric")
        try:
            np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as error:
            raise ValueError(f"covariance block {idx}: not positive definite") from error
        eigenvalues = np.linalg.eigvalsh(cov)  # Cholesky passes some singular blocks on round-off
        if eigenvalues[0] <= k * np.finfo(np.float64).eps * eigenvalues[-1]:
            raise ValueError(f"covariance block {idx}: numerically singular")
        cov.flags.writeable = False
        object.__setattr__(self, "channel_indices", idx)
        object.__setattr__(self, "covariance", cov)


def build_pq_covariance_blocks(
    layout: MeasurementLayout, sigmas: NDArray[np.float64], pq_correlation: float
) -> tuple[CovarianceBlock, ...]:
    """A 2 x 2 block ``[[sp², rho sp sq], [rho sp sq, sq²]]`` per meter location reading both P
    and Q (``p_service``/``q_service`` at one pair, ``p_terminal``/``q_terminal`` at one
    terminal, of one sensor), ``rho = pq_correlation`` in ``(-1, 1)``; ``sigmas`` per channel."""
    rho = pq_correlation
    if not (math.isfinite(rho) and -1.0 < rho < 1.0):
        raise ValueError(f"pq_correlation must be finite in (-1, 1), got {rho}")
    sigma = np.asarray(sigmas, dtype=np.float64)
    if sigma.shape != (len(layout.channels),):
        raise ValueError(f"sigmas must have shape ({len(layout.channels)},), got {sigma.shape}")
    slots: dict[tuple[object, ...], dict[str, int]] = {}
    for i, c in enumerate(layout.channels):
        if c.kind not in _PQ_PARTS:
            continue
        family, part = _PQ_PARTS[c.kind]
        where = (c.sensor_id, family, c.node_p, c.node_q, c.element_idx, c.terminal)
        slot = slots.setdefault(where, {})
        if part in slot:
            raise ValueError(f"channel {c.channel_id!r}: a second {c.kind} at one meter location")
        slot[part] = i
    blocks = []
    for slot in slots.values():
        if len(slot) == 2:
            p, q = slot["p"], slot["q"]
            cross = rho * sigma[p] * sigma[q]
            cov = np.array([[sigma[p] ** 2, cross], [cross, sigma[q] ** 2]], dtype=np.float64)
            blocks.append(CovarianceBlock((p, q), cov))
    return tuple(blocks)


@dataclass(frozen=True, slots=True, eq=False)
class WhiteningTransform:
    """``W``, mapping the present channels' raw residuals (layout order) to independent unit-
    variance ones: ``W C_present Wᵀ = I`` (module doc)."""

    present_indices: NDArray[np.int64]
    """Layout indices of the present channels, ascending; read-only."""
    whitening_matrix: sp.csr_matrix
    """``(n_present, n_present)``: ``L_pp⁻¹`` on each block's present channels, ``1 / sigma``
    on the diagonal elsewhere."""

    def __post_init__(self) -> None:
        idx = np.array(self.present_indices, dtype=np.int64, copy=True)
        m = idx.size
        if idx.ndim != 1 or (m and (idx[0] < 0 or (np.diff(idx) <= 0).any())):
            raise ValueError("present_indices must be ascending distinct indices >= 0")
        if self.whitening_matrix.shape != (m, m):
            raise ValueError(f"whitening matrix must be ({m}, {m})")
        idx.flags.writeable = False
        object.__setattr__(self, "present_indices", idx)

    @classmethod
    def from_observations(
        cls,
        sigmas: NDArray[np.float64],
        present: NDArray[np.bool_],
        blocks: Sequence[CovarianceBlock] = (),
    ) -> WhiteningTransform:
        """The whitening of the ``present`` channels: per block, ``chol(C_pp)⁻¹`` over its
        present channels; ``1 / sigma`` for every other present channel. ``ValueError`` for
        overlapping or out-of-range blocks, or a block whose variances disagree with
        ``sigmas`` on a present channel."""
        sigma = np.asarray(sigmas, dtype=np.float64)
        mask = np.asarray(present)
        n = sigma.size
        if sigma.ndim != 1 or mask.dtype != np.bool_ or mask.shape != (n,):
            raise ValueError("sigmas and present must be 1-D arrays of one length, present bool")
        if not (np.isfinite(sigma[mask]).all() and (sigma[mask] > 0).all()):
            raise ValueError("a present channel needs a positive finite sigma")
        idx = np.flatnonzero(mask).astype(np.int64)
        position = np.full(n, -1, dtype=np.int64)
        position[idx] = np.arange(idx.size)
        covered = np.zeros(n, dtype=np.bool_)
        rows: list[NDArray[np.int64]] = []
        cols: list[NDArray[np.int64]] = []
        values: list[NDArray[np.float64]] = []
        for block in blocks:
            members = np.array(block.channel_indices, dtype=np.int64)
            if members.max() >= n or covered[members].any():
                raise ValueError(f"block {block.channel_indices}: out of range or overlapping")
            covered[members] = True
            keep = mask[members]
            std = np.sqrt(np.diag(block.covariance))
            if not np.allclose(std[keep], sigma[members][keep], rtol=1e-9, atol=0.0):
                raise ValueError(f"block {block.channel_indices}: variances disagree with sigmas")
            if not keep.any():
                continue
            chol = np.linalg.cholesky(block.covariance[np.ix_(keep, keep)])
            inverse = scipy.linalg.solve_triangular(chol, np.eye(chol.shape[0]), lower=True)
            pos = position[members[keep]]
            rows.append(np.repeat(pos, pos.size))
            cols.append(np.tile(pos, pos.size))
            values.append(np.asarray(inverse, dtype=np.float64).ravel())
        single = position[mask & ~covered]
        rows.append(single)
        cols.append(single)
        values.append(1.0 / sigma[mask & ~covered])
        matrix = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(idx.size, idx.size),
        )
        return cls(idx, matrix)

    def whiten_residual(self, raw_residual_present: NDArray[np.float64]) -> NDArray[np.float64]:
        """``W r`` of the present channels' raw residuals ``r`` (their units)."""
        r = np.asarray(raw_residual_present, dtype=np.float64)
        if r.shape != (self.present_indices.size,):
            raise ValueError(f"expected {self.present_indices.size} residuals, got {r.shape}")
        return np.asarray(self.whitening_matrix @ r, dtype=np.float64)

    @overload
    def whiten_jacobian(self, raw_jacobian_present: NDArray[np.float64]) -> NDArray[np.float64]: ...

    @overload
    def whiten_jacobian(self, raw_jacobian_present: sp.csr_matrix) -> sp.csr_matrix: ...

    def whiten_jacobian(
        self, raw_jacobian_present: NDArray[np.float64] | sp.csr_matrix
    ) -> NDArray[np.float64] | sp.csr_matrix:
        """``W J`` of the present channels' Jacobian rows, sparse in, sparse out."""
        if raw_jacobian_present.shape[0] != self.present_indices.size:
            raise ValueError(f"expected {self.present_indices.size} Jacobian rows")
        if sp.issparse(raw_jacobian_present):
            return sp.csr_matrix(self.whitening_matrix @ raw_jacobian_present)
        return np.asarray(self.whitening_matrix @ raw_jacobian_present, dtype=np.float64)


def validate_phasor_clocks(layout: MeasurementLayout) -> None:
    """``ValueError`` unless every sensor reading a phasor (``v_re``/``v_im``, ``i_re``/
    ``i_im``) has a synchronized clock (not ``unsynchronized``), the layout's reference, which
    each of its phasor channels carries, and reads each phasor as exactly one Re and one Im
    channel at one location."""
    sensors = {s.sensor_id: s for s in layout.sensors}
    parts: dict[tuple[object, ...], list[str]] = {}
    for c in layout.channels:
        if c.kind not in PHASOR_PARTS:
            continue
        clock = sensors[c.sensor_id].clock_reference
        owner = f"phasor channel {c.channel_id!r}"
        if clock == UNSYNCHRONIZED:
            raise ValueError(f"{owner}: sensor {c.sensor_id!r} has no synchronized clock")
        if clock != layout.reference or c.reference != clock:
            raise ValueError(
                f"{owner}: reference {c.reference!r}, sensor clock {clock!r} and layout "
                f"reference {layout.reference!r} must agree"
            )
        quantity, part = PHASOR_PARTS[c.kind]
        where = (
            c.sensor_id,
            quantity,
            c.node_p,
            c.node_q,
            c.element_idx,
            c.terminal,
            c.conductor_pos,
        )
        parts.setdefault(where, []).append(part)
    for location, found in parts.items():
        if sorted(found) != ["im", "re"]:
            raise ValueError(f"sensor {location[0]!r}: phasor read as {sorted(found)}, not Re + Im")


@dataclass(frozen=True, slots=True, eq=False)
class CorruptionMetadata:
    """How a sample's corrupted observations were made: evaluator-side truth, never shown to an
    estimator. Arrays in layout order, read-only; every offset 0 on absent channels."""

    clean_values: NDArray[np.float64]
    base_noise: NDArray[np.float64]
    """The random error: ``sigma * eps``, or ``L @ eps`` on a covariance block."""
    applied_bias: NDArray[np.float64]
    outlier_offsets: NDArray[np.float64]
    bad_data_mask: NDArray[np.bool_]
    """Present channels carrying a gross error or a nonzero bias."""
    sensor_dropped: tuple[tuple[str, bool], ...]
    covariance_blocks: tuple[CovarianceBlock, ...]
    phasor_reference_lost: bool
    effective_reference: str

    def __post_init__(self) -> None:
        for name in ("clean_values", "base_noise", "applied_bias", "outlier_offsets"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        mask = np.array(self.bad_data_mask, dtype=np.bool_, copy=True)
        mask.flags.writeable = False
        object.__setattr__(self, "bad_data_mask", mask)


def _stream(key: SampleKey, name: str) -> tuple[int, ...]:
    """The sample's seed stream ``name``, keyed as in :mod:`~.noise`."""
    net = network_key(key.network_id)
    return (net >> 32, net & 0xFFFF_FFFF, key.variant_idx, key.s, _tag(name), key.replicate)


def _bias(layout: MeasurementLayout, bias_by_id: Mapping[str, float]) -> NDArray[np.float64]:
    """Each channel's bias: its own entry plus its sensor's; ids not in the layout are left
    alone (a study config spans networks)."""
    bad = [name for name, value in bias_by_id.items() if not math.isfinite(value)]
    if bad:
        raise ValueError(f"bias_by_sensor: non-finite bias for {bad}")
    return np.array(
        [
            bias_by_id.get(c.channel_id, 0.0) + bias_by_id.get(c.sensor_id, 0.0)
            for c in layout.channels
        ],
        dtype=np.float64,
    )


def _outliers(
    layout: MeasurementLayout,
    sigma: NDArray[np.float64],
    present: NDArray[np.bool_],
    noise: NoiseConfig,
    seed: int,
    stream: tuple[int, ...],
) -> NDArray[np.float64]:
    """Each present channel's gross error (module doc, stage 3); 0 elsewhere."""
    offsets = np.zeros(len(layout.channels), dtype=np.float64)
    if noise.outlier_rate == 0.0:
        return offsets
    for i, c in enumerate(layout.channels):
        if present[i]:
            u, w = _rng(seed, stream, c.channel_id).random(2)
            if u < noise.outlier_rate:
                offsets[i] = (1.0 if w < 0.5 else -1.0) * noise.outlier_scale * sigma[i]
    return offsets


def simulate_corrupted_observations(
    layout: MeasurementLayout,
    clean_values: NDArray[np.float64],
    config: MeasurementConfig,
    *,
    key: SampleKey,
    sigmas: NDArray[np.float64] | None = None,
    extra_blocks: Sequence[CovarianceBlock] = (),
) -> tuple[ObservationSet, CorruptionMetadata, WhiteningTransform]:
    """The corrupted observations of one sample, how they were made and their whitening.

    Stages as in the module doc: ``config.noise``'s ``pq_correlation``, ``bias_by_sensor``,
    ``outlier_rate`` and ``outlier_scale`` on top of the outages and errors of
    :func:`~gridfm_datakit_distr.measurements.noise.simulate_observations` (same arguments).
    ``extra_blocks`` correlate further channels; no channel may sit in two blocks. ``ValueError``
    for an inconsistent phasor clock (:func:`validate_phasor_clocks`) or a non-finite bias."""
    validate_phasor_clocks(layout)
    noise = config.noise
    bias = _bias(layout, noise.bias_by_sensor)
    plain = noise.model_copy(
        update={"bias_by_sensor": {}, "outlier_rate": 0.0, "pq_correlation": 0.0}
    )
    base, meta = simulate_observations(
        layout, clean_values, config.model_copy(update={"noise": plain}), key=key, sigmas=sigmas
    )
    sigma, present = base.sigma, base.present
    blocks = tuple(extra_blocks)
    if noise.pq_correlation != 0.0:
        blocks = (*build_pq_covariance_blocks(layout, sigma, noise.pq_correlation), *blocks)
    whitening = WhiteningTransform.from_observations(sigma, present, blocks)
    error = np.array(meta.noise_values, copy=True)
    gaussian = _stream(key, GAUSSIAN_STREAM)
    for block in blocks:
        members = list(block.channel_indices)
        eps = [
            _rng(config.seed, gaussian, layout.channels[i].channel_id).standard_normal()
            for i in members
        ]
        error[members] = np.linalg.cholesky(block.covariance) @ np.array(eps)
    error = np.where(present, error, 0.0)
    bias = np.where(present, bias, 0.0)
    outliers = _outliers(layout, sigma, present, noise, config.seed, _stream(key, OUTLIER_STREAM))
    observation = ObservationSet(
        layout_digest=base.layout_digest,
        channel_ids=base.channel_ids,
        z=np.where(present, meta.clean_values + (error + bias + outliers), 0.0),
        sigma=sigma,
        present=present,
        sensor_online=base.sensor_online,
    )
    metadata = CorruptionMetadata(
        clean_values=meta.clean_values,
        base_noise=error,
        applied_bias=bias,
        outlier_offsets=outliers,
        bad_data_mask=present & ((bias != 0.0) | (outliers != 0.0)),
        sensor_dropped=meta.sensor_dropped,
        covariance_blocks=blocks,
        phasor_reference_lost=meta.phasor_reference_lost,
        effective_reference=meta.effective_reference,
    )
    return observation, metadata, whitening
