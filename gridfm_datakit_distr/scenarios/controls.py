"""Controls per scenario: settle and freeze the network state.

``static_settle``: with the scenario's setpoints applied, ``ControlMode=STATIC`` lets the
regulators and capacitor controls settle within one solve. With a tap jitter ``J``, the taps of the
regulated windings then move by a uniform integer number of steps in ``[-J, J]`` (``"tap_jitter"``
stream), clipped to the tap limits, and the controls settle again from there: a regulator does not
move while its voltage is inside its band, so where it stops depends on where it starts, and every
state is one the controls hold. The controls are frozen (``ControlMode=OFF``) at that state, which
the label solve uses (labels always use ``OFF``). ``as_is``: ``OFF`` with the taps and capacitor
states as compiled. A frozen state reproduces the settled solution (C3).

The state covers the transformers of the RegControls (all their windings) and the capacitors of the
CapControls: the tap-dependent elements of the model (``Element.is_tap_dependent``), read once per
circuit (:func:`read_controls`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np

from gridfm_datakit_distr.engine.context import DssContext, SolveStatus
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.state import NetworkState, Origin

ControlsMode = Literal["static_settle", "as_is"]
MAX_CONTROL_ITER = 100


class RegulatedWinding(NamedTuple):
    """A winding a RegControl regulates and its tap range (pu)."""

    transformer: str
    winding: int
    min_tap: float
    max_tap: float
    step: float


@dataclass(frozen=True, slots=True)
class CircuitControls:
    """What the controls of a circuit act on: the state's transformers and capacitors."""

    transformers: tuple[str, ...]
    """Transformers of the RegControls (every winding is in the state), ordered."""
    windings: tuple[RegulatedWinding, ...]
    """The regulated windings (:func:`regulated_windings`)."""
    capacitors: tuple[str, ...]
    """Capacitors of the CapControls, ordered."""


def read_controls(ctx: DssContext) -> CircuitControls:
    """The controls of the circuit in ``ctx`` (they do not change with the scenario)."""
    windings = tuple(regulated_windings(ctx))
    transformers = tuple(sorted({w.transformer for w in windings}))
    return CircuitControls(transformers, windings, tuple(_controlled_capacitors(ctx)))


def regulated_windings(ctx: DssContext) -> list[RegulatedWinding]:
    """The winding of every RegControl, ordered."""
    api = ctx.api
    pairs = set()
    i = api.RegControls.First()
    while i:
        pairs.add((str(api.RegControls.Transformer()).lower(), int(api.RegControls.Winding())))
        i = api.RegControls.Next()
    out = []
    for t, w in sorted(pairs):
        api.Transformers.Name(t)
        api.Transformers.Wdg(w)
        lo, hi = float(api.Transformers.MinTap()), float(api.Transformers.MaxTap())
        out.append(RegulatedWinding(t, w, lo, hi, (hi - lo) / int(api.Transformers.NumTaps())))
    return out


def has_controls(ctx: DssContext) -> bool:
    """Whether the circuit has an enabled element of a control class (as the engine classifies
    them): without one, ``ControlMode=STATIC`` changes nothing."""
    return bool(enabled_controls(ctx))


def enabled_controls(ctx: DssContext) -> list[str]:
    """The full names (``Class.name``) of the circuit's enabled elements of a control class, as
    the engine classifies them."""
    api = ctx.api
    found = []
    for name in api.Basic.Classes():
        api.Circuit.SetActiveClass(name)
        if api.ActiveClass.ActiveClassParent() != "TControlClass":
            continue
        i = api.ActiveClass.First()  # makes it the active circuit element
        while i:
            if api.CktElement.Enabled():
                found.append(str(api.CktElement.Name()))
            i = api.ActiveClass.Next()
    return found


def _controlled_capacitors(ctx: DssContext) -> list[str]:
    api, names = ctx.api, set()
    i = api.CapControls.First()
    while i:
        names.add(str(api.CapControls.Capacitor()).lower())
        i = api.CapControls.Next()
    return sorted(names)


def read_state(
    ctx: DssContext, variant_id: str, origin: Origin, controls: CircuitControls | None = None
) -> NetworkState:
    """The taps of the regulated transformers and the steps of the controlled capacitors;
    ``controls``: the circuit's (:func:`read_controls`), read when None."""
    if controls is None:
        controls = read_controls(ctx)
    api = ctx.api
    taps = []
    for t in controls.transformers:
        api.Transformers.Name(t)
        windings = []
        for w in range(1, int(api.Transformers.NumWindings()) + 1):
            api.Transformers.Wdg(w)
            windings.append(float(api.Transformers.Tap()))
        taps.append((t, tuple(windings)))
    capacitors = []
    for c in controls.capacitors:
        api.Capacitors.Name(c)
        capacitors.append((c, tuple(int(s) for s in api.Capacitors.States())))
    return NetworkState(variant_id, tuple(taps), tuple(capacitors), origin)


def apply_state(ctx: DssContext, state: NetworkState) -> None:
    """Set the taps and capacitor steps of ``state`` (taken at the next solve)."""
    api = ctx.api
    for t, taps in state.taps:
        api.Transformers.Name(t)
        for w, tap in enumerate(taps, start=1):
            api.Transformers.Wdg(w)
            api.Transformers.Tap(float(tap))
    for c, states in state.capacitors:
        api.Capacitors.Name(c)
        api.Capacitors.States(list(states))


def settle(
    ctx: DssContext,
    mode: ControlsMode,
    variant_id: str,
    *,
    jitter_steps: int = 0,
    rng: np.random.Generator | None = None,
    controls: CircuitControls | None = None,
) -> tuple[NetworkState, SolveStatus | None]:
    """Settle (or keep) the controls of the setpoints in ``ctx`` and freeze them: the returned
    state is applied and ``ControlMode`` is ``OFF``; the status is the last settling solve's. The
    origin is ``static_settle+jitter`` when settling again from the jittered taps ends at another
    state than the first settling; when that second settling does not converge, the first
    settling (state and status) stands. ``controls``: the circuit's (:func:`read_controls`), read
    when None."""
    if controls is None:
        controls = read_controls(ctx)
    if mode == "as_is":
        ctx.command("Set ControlMode=OFF")
        return read_state(ctx, variant_id, "as_is", controls), None
    ctx.command(f"Set ControlMode=STATIC MaxControlIter={MAX_CONTROL_ITER}")
    status = ctx.solve()
    state = read_state(ctx, variant_id, "static_settle", controls)
    if jitter_steps and status.converged:
        if rng is None:
            raise ValueError("tap jitter needs the scenario's tap_jitter generator")
        jittered = _jitter(state, jitter_steps, rng, controls)
        if jittered != state:  # an unmoved state is one the controls already hold
            apply_state(ctx, jittered)
            again_status = ctx.solve()  # the controls settle again from the jittered taps
            if again_status.converged:
                status = again_status
                again = read_state(ctx, variant_id, "static_settle+jitter", controls)
                if again != state:
                    state = again
    ctx.command("Set ControlMode=OFF")
    apply_state(ctx, state)
    return state, status


def _jitter(
    state: NetworkState, steps: int, rng: np.random.Generator, controls: CircuitControls
) -> NetworkState:
    """``state`` with each regulated tap moved by a uniform integer in ``[-steps, steps]`` tap
    steps, clipped to the tap limits."""
    taps = {t: list(values) for t, values in state.taps}
    for t, w, lo, _hi, step in controls.windings:
        n = round((_hi - lo) / step)
        position = round((taps[t][w - 1] - lo) / step)
        new = min(max(position + int(rng.integers(-steps, steps + 1)), 0), n)
        if new != position:
            taps[t][w - 1] = lo + new * step
    return replace(state, taps=tuple((t, tuple(v)) for t, v in sorted(taps.items())))


def model_at_state(model: ElectricalModel, ctx: DssContext) -> ElectricalModel:
    """``model`` with the Yprims of its tap-dependent elements read from ``ctx`` (after a
    solve)."""
    elements = [
        replace(e, yprim=ctx.element_yprim(e.name))
        if e.is_tap_dependent and e.yprim is not None
        else e
        for e in model.elements
    ]
    return ElectricalModel(model.network_id, model.variant_id, list(model.nodes), elements)
