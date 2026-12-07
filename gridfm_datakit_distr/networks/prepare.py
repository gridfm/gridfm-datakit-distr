"""Prepare a catalog network: compile, normalise, solve and extract it, then check it.

:func:`load_network` (what generation needs): compile with the catalog recipe and a variant's
edits; load normalisation; solve (C1); extraction (unsupported elements raise, C4); voltage
bases (buses on a wrong level are re-based, then the circuit is solved and extracted again,
since bases enter the stopping test). :func:`diagnose_network` adds what passports and the
conformance suite report: voltage bases after the fix, power base, neutral (C6) and phase (C5)
reports, setpoints of the base case. Hard failures raise; check outcomes are reported, not
raised. :func:`customers_of`: the enabled loads of a loaded network with their nominal powers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path

from gridfm_datakit_distr.engine.context import DssContext, SolveStatus
from gridfm_datakit_distr.engine.setpoints import SetpointReport, setpoint_report
from gridfm_datakit_distr.extract.extract_electrical import declared_line_amps, extract_circuit
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import base_variant_id
from gridfm_datakit_distr.model.topology import galvanic_zones
from gridfm_datakit_distr.model.units import SQRT3
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.compile import CompileRecord, compile_network
from gridfm_datakit_distr.normalize.bases import BaseReport, check_bases, fix_bases, s_base_va
from gridfm_datakit_distr.normalize.loads import LoadNormalisation, normalize_loads
from gridfm_datakit_distr.normalize.neutral import NeutralReport, classify_neutral
from gridfm_datakit_distr.normalize.phases import PhaseReport, phase_consistency


@dataclass(frozen=True, slots=True)
class PrepareOptions:
    """Normalisation parameters (config ``normalisation``) and solver settings."""

    vminpu: float = 0.6
    vmaxpu: float = 1.5
    tolerance: float = 1e-10
    max_iterations: int = 200
    s_base_va: float | None = None
    """The configured power base (VA); None: ``auto`` (:func:`normalize.bases.s_base_va`)."""


@dataclass(frozen=True, slots=True)
class LoadedNetwork:
    """A compiled, normalised and solved network and its extracted model."""

    network: Network
    options: PrepareOptions
    ctx: DssContext
    model: ElectricalModel
    compiled: CompileRecord
    loads: LoadNormalisation
    solve: SolveStatus
    bases_as_loaded: BaseReport
    base_fix: tuple[str, ...]
    """``SetkVBase`` commands applied; empty if no bus was on a wrong level."""
    excluded: tuple[str, ...]
    """Disabled elements, left out of the model."""


@dataclass(frozen=True, slots=True)
class PreparedNetwork(LoadedNetwork):
    """A loaded network with everything its passport reports."""

    bases: BaseReport
    s_base: tuple[float, str]
    neutral: NeutralReport
    phases: PhaseReport
    setpoints: SetpointReport


def with_nominal(model: ElectricalModel, levels: dict[float, float]) -> ElectricalModel:
    """``model`` with the nominal voltage of the levels the catalog declares (line-to-line base
    kV -> nominal phase-to-neutral kV); a declared level that matches no bus is an error."""
    if not levels:
        return model
    nodes = list(model.nodes)
    for base_ll, nominal_ln in levels.items():
        matched = [
            n.idx for n in nodes if math.isclose(n.kv_base_ln * SQRT3, base_ll, rel_tol=1e-6)
        ]
        if not matched:
            raise ValueError(f"{model.network_id}: no bus on the declared {base_ll} kV level")
        for i in matched:
            nodes[i] = replace(nodes[i], kv_nominal_ln=nominal_ln)
    return ElectricalModel(model.network_id, model.variant_id, nodes, model.elements)


def load_network(
    network: Network,
    options: PrepareOptions | None = None,
    root: Path | None = None,
    *,
    variant_id: str | None = None,
    edits: Sequence[str] = (),
) -> LoadedNetwork:
    """Compile, normalise, solve and extract ``network`` from the cache under ``root``.

    ``edits`` (a variant's script) run right after the catalog recipe, before the load
    normalisation; the model is extracted as ``variant_id`` (default: the base variant).
    """
    opts = options or PrepareOptions()
    ctx = DssContext.new()
    compiled = compile_network(ctx, network, root)
    line_amps = declared_line_amps(ctx) if edits else None
    for command in edits:
        ctx.command(command)
    loads = normalize_loads(ctx, vminpu=opts.vminpu, vmaxpu=opts.vmaxpu)
    ctx.set_options(tolerance=opts.tolerance, max_iterations=opts.max_iterations)
    status = ctx.solve()
    variant = variant_id or base_variant_id(network.id)
    model, excluded = extract_circuit(ctx, network.id, variant, line_amps)
    as_loaded = check_bases(ctx, model)
    fix = tuple(fix_bases(ctx, as_loaded)) if as_loaded.rebase else ()
    if fix:
        status = ctx.solve()
        model, excluded = extract_circuit(ctx, network.id, variant, line_amps)
    return LoadedNetwork(
        network=network,
        options=opts,
        ctx=ctx,
        model=with_nominal(model, network.nominal_kv_ln),
        compiled=compiled,
        loads=loads,
        solve=status,
        bases_as_loaded=as_loaded,
        base_fix=fix,
        excluded=excluded,
    )


def diagnose_network(loaded: LoadedNetwork) -> PreparedNetwork:
    """The reports of a network right after :func:`load_network` (its context unchanged since):
    voltage bases after the fix, power base, neutral, phases and base-case setpoints."""
    ctx, model, opts = loaded.ctx, loaded.model, loaded.options
    zones = galvanic_zones([n.bus for n in model.nodes], model.elements)
    return PreparedNetwork(
        **{f.name: getattr(loaded, f.name) for f in fields(LoadedNetwork)},
        bases=check_bases(ctx, model, zones) if loaded.base_fix else loaded.bases_as_loaded,
        s_base=(
            s_base_va(ctx, model, zones)
            if opts.s_base_va is None
            else (opts.s_base_va, "configured")
        ),
        neutral=classify_neutral(model, zones),
        phases=phase_consistency(model),
        setpoints=setpoint_report(ctx),
    )


def prepare_network(
    network: Network,
    options: PrepareOptions | None = None,
    root: Path | None = None,
    *,
    variant_id: str | None = None,
    edits: Sequence[str] = (),
) -> PreparedNetwork:
    """:func:`diagnose_network` of :func:`load_network`: a network with its full reports."""
    return diagnose_network(
        load_network(network, options, root, variant_id=variant_id, edits=edits)
    )


@dataclass(frozen=True, slots=True)
class Customer:
    element: str
    """``Load.<name>``."""
    p_w: float
    """Nominal active power of the variant (W): its base kW after the catalog recipe."""
    q_var: float
    """Nominal reactive power of the variant (var)."""


def customers_of(prepared: LoadedNetwork) -> tuple[Customer, ...]:
    """The enabled loads of a prepared variant with their nominal powers, ordered by name."""
    api = prepared.ctx.api
    out = []
    i = api.Loads.First()
    while i:
        if api.CktElement.Enabled():
            out.append(
                Customer(
                    f"Load.{api.Loads.Name()}",
                    float(api.Loads.kW()) * 1e3,
                    float(api.Loads.kvar()) * 1e3,
                )
            )
        i = api.Loads.Next()
    return tuple(sorted(out, key=lambda c: c.element))
