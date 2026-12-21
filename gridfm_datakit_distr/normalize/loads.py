"""Load normalisation.

Every enabled load gets the constant-power model (``model=1``) and the voltage window
[``vminpu``, ``vmaxpu``] (defaults 0.6 and 1.5) through OpenDSS ``Edit`` commands; connection,
phases and setpoints are not touched. Outside the window OpenDSS silently changes the load model
and still reports convergence, so every solve is checked against the setpoints
(``engine.setpoints``).

Generators of the source models are not edited (none of the catalog networks has one); the
setpoint check covers them.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gridfm_datakit_distr.engine.context import DssContext


class LoadNormalisationError(RuntimeError):
    """An edit did not take effect, or a load's loadshape cannot be used."""


@dataclass(frozen=True, slots=True)
class LoadNormalisation:
    """What :func:`normalize_loads` did, for ``inspect``."""

    vminpu: float
    vmaxpu: float
    n_loads: int
    models_before: dict[int, int]
    """OpenDSS load model number -> number of enabled loads that had it."""


def _enabled_loads(ctx: DssContext) -> list[tuple[str, int]]:
    """(name, model) of the enabled loads; ``Loads.First/Next`` skips disabled ones."""
    api = ctx.api
    loads: list[tuple[str, int]] = []
    with ctx.engine_call("Loads"):
        i = api.Loads.First()
        while i > 0:
            loads.append((str(api.Loads.Name()), int(api.Loads.Model())))
            i = api.Loads.Next()
    return loads


def normalize_loads(
    ctx: DssContext, *, vminpu: float = 0.6, vmaxpu: float = 1.5
) -> LoadNormalisation:
    """Apply the load normalisation to the compiled circuit of ``ctx`` and read it back."""
    if not 0.0 < vminpu < 1.0 < vmaxpu:
        raise ValueError(f"need 0 < vminpu < 1 < vmaxpu, got {vminpu}, {vmaxpu}")
    loads = _enabled_loads(ctx)
    api = ctx.api
    want = (1, vminpu, vmaxpu)
    for name, _ in loads:
        command = f"Edit Load.{name} model=1 vminpu={vminpu!r} vmaxpu={vmaxpu!r}"
        ctx.command(command)
        with ctx.engine_call(f"Loads {name}"):
            api.Loads.Name(name)
            got = (int(api.Loads.Model()), float(api.Loads.Vminpu()), float(api.Loads.Vmaxpu()))
        if (
            got[0] != want[0]
            or not math.isclose(got[1], want[1], rel_tol=1e-12, abs_tol=1e-15)
            or not math.isclose(got[2], want[2], rel_tol=1e-12, abs_tol=1e-15)
        ):
            # an Edit of a missing element is silent
            raise LoadNormalisationError(f"{command}: Load.{name} reads {got}, expected {want}")
    return LoadNormalisation(
        vminpu=vminpu,
        vmaxpu=vmaxpu,
        n_loads=len(loads),
        models_before=dict(sorted(Counter(before for _, before in loads).items())),
    )


@dataclass(frozen=True, slots=True)
class BaseLoads:
    """What :func:`loads_at_coincident_peak` did, for ``inspect``."""

    n_loads: int
    total_kw_before: float
    total_kw: float
    total_kvar: float
    coincident_peak_ratio: float
    """The network's coincident peak over the profile window / the sum of its loads' means."""
    window_h: float
    """Duration of the profile window (h): the shortest multi-point shape."""
    commands_sha256: str
    """SHA-256 of the newline-joined ``Edit`` commands (one per load)."""


@dataclass(frozen=True, slots=True, eq=False)
class ShapedLoad:
    """An enabled load and the multipliers of its daily (else yearly) loadshape, as compiled."""

    name: str
    """The load's name, without ``Load.``."""
    kw: float
    kvar: float
    shape: str
    """The loadshape's name; empty when the load has neither (the multipliers are then empty)."""
    pmult: NDArray[np.float64]
    qmult: NDArray[np.float64] | None
    """None without a Q curve: Q then keeps the load's kvar/kW ratio, as in OpenDSS."""
    use_actual: bool
    """The multipliers are kW and kvar; otherwise they scale the load's kW and kvar."""
    interval_s: float


def read_loadshapes(ctx: DssContext) -> list[ShapedLoad]:
    """Every enabled load (``Loads.First/Next`` skips disabled ones), in engine order, with its
    daily, else yearly, loadshape. A shape with no points or with a Q curve of another length
    raises :class:`LoadNormalisationError`: OpenDSS reads ``mult`` only after ``npts``, and a
    shape without points reads as one multiplier 0, a load silently off."""
    api = ctx.api
    loads: list[tuple[str, float, float, str]] = []
    with ctx.engine_call("Loads"):
        i = api.Loads.First()
        while i > 0:
            shape = str(api.Loads.Daily()) or str(api.Loads.Yearly())
            loads.append((str(api.Loads.Name()), float(api.Loads.kW()), float(api.Loads.kvar()),
                          shape))  # fmt: skip
            i = api.Loads.Next()
    out = []
    for name, kw, kvar, shape in loads:
        if not shape:
            out.append(ShapedLoad(name, kw, kvar, "", np.zeros(0), None, False, 0.0))
            continue
        with ctx.engine_call(f"LoadShape {shape}"):
            api.LoadShape.Name(shape)
            npts = int(api.LoadShape.Npts())
            pmult = np.asarray(api.LoadShape.PMult(), dtype=np.float64)
            qmult = np.asarray(api.LoadShape.QMult(), dtype=np.float64)
            actual = bool(api.LoadShape.UseActual())
            interval = float(api.LoadShape.SInterval())
        # QMult() reads [0.0] when the shape has no Q curve; the property text is empty.
        has_q = bool(ctx.command(f"? LoadShape.{shape}.qmult").strip())
        if npts == 0 or pmult.size == 0:
            raise LoadNormalisationError(f"LoadShape.{shape} of Load.{name} has no points")
        if has_q and qmult.size != pmult.size:
            raise LoadNormalisationError(
                f"LoadShape.{shape}: {qmult.size} Q points, {pmult.size} P"
            )
        out.append(ShapedLoad(name, kw, kvar, shape, pmult, qmult if has_q else None, actual,
                              interval))  # fmt: skip
    return out


def profile_interval(loads: Sequence[ShapedLoad]) -> int | None:
    """The interval (s) of the multi-point shapes of ``loads``, None without one; a non-positive
    or fractional interval, or different ones, raise :class:`LoadNormalisationError`. One-point
    shapes are constants and have none."""
    intervals = set()
    for load in loads:
        if load.pmult.size < 2:
            continue
        if load.interval_s <= 0 or load.interval_s != round(load.interval_s):
            raise LoadNormalisationError(
                f"LoadShape.{load.shape}: interval {load.interval_s} s is not a whole second"
            )
        intervals.add(int(load.interval_s))
    if len(intervals) > 1:
        raise LoadNormalisationError(f"loadshapes with different intervals {sorted(intervals)} s")
    return intervals.pop() if intervals else None


def loads_at_coincident_peak(ctx: DssContext) -> BaseLoads:
    """Set each enabled load's base kW and kvar to ``c`` times the mean of its loadshape.

    ``c`` is one ratio for the network: the maximum of the loads' summed P over the profile window
    divided by the sum of their means, so the base loads add up to the network's coincident peak
    (base kW at the peak is OpenDSS's convention; its ``Cfactor`` is the same kind of ratio, per
    load). The window is the shortest multi-point shape;
    one-point shapes are constants (as the ``network_loadshapes`` provider reads them). Each mean is
    over the load's whole shape.

    Loadshapes as :func:`read_loadshapes` reads them. A load without a loadshape raises: the source
    gives no operating point for it; so do loads whose means sum to no positive power.
    """
    api = ctx.api
    loads = read_loadshapes(ctx)
    p_kw: list[np.ndarray] = []
    means: list[tuple[float, float]] = []
    for load in loads:
        if not load.shape:
            raise LoadNormalisationError(f"Load.{load.name} has no daily or yearly loadshape")
        p = load.pmult * (1.0 if load.use_actual else load.kw)
        kw_mean = float(p.mean())
        if load.qmult is not None:
            kvar_mean = float(load.qmult.mean()) * (1.0 if load.use_actual else load.kvar)
        else:
            kvar_mean = kw_mean * load.kvar / load.kw if load.kw else 0.0
        p_kw.append(p)
        means.append((kw_mean, kvar_mean))
    interval = profile_interval(loads)
    total_mean = sum(kw for kw, _ in means)
    if total_mean <= 0:
        raise LoadNormalisationError(
            f"the loads' mean P sums to {total_mean} kW: no coincident peak to scale to"
        )
    n = min((p.size for p in p_kw if p.size > 1), default=1)
    peak = sum((p[:n] if p.size > 1 else p[0] for p in p_kw), start=np.zeros(n)).max()
    ratio = float(peak / total_mean)
    commands = []
    total_kw = total_kvar = 0.0
    for load, (kw_mean, kvar_mean) in zip(loads, means, strict=True):
        name = load.name
        kw_new, kvar_new = ratio * kw_mean, ratio * kvar_mean
        command = f"Edit Load.{name} kW={kw_new!r} kvar={kvar_new!r}"
        ctx.command(command)
        with ctx.engine_call(f"Loads {name}"):
            api.Loads.Name(name)
            got = (float(api.Loads.kW()), float(api.Loads.kvar()))
        if not np.allclose(got, (kw_new, kvar_new), rtol=1e-12, atol=1e-12):
            raise LoadNormalisationError(f"{command}: Load.{name} reads {got}")
        commands.append(command)
        total_kw += kw_new
        total_kvar += kvar_new
    digest = hashlib.sha256("\n".join(commands).encode()).hexdigest()
    return BaseLoads(
        n_loads=len(loads),
        total_kw_before=sum(load.kw for load in loads),
        total_kw=total_kw,
        total_kvar=total_kvar,
        coincident_peak_ratio=ratio,
        window_h=n * interval / 3600 if interval is not None else 0.0,
        commands_sha256=digest,
    )
