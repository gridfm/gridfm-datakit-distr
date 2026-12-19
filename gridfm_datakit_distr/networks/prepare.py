"""Prepare a catalog network: compile, normalise, solve and extract it, then check it.

:func:`load_network` (what generation needs): compile with the catalog recipe; load
normalisation; a variant's edits; solve (C1); extraction (unsupported elements raise, C4); voltage
bases (buses on a wrong level are re-based, then the circuit is solved and extracted again,
since bases enter the stopping test). :func:`diagnose_network` adds what ``inspect`` and the
conformance suite report: voltage bases after the fix, power base, neutral (C6) and phase (C5)
reports, setpoints of the base case. Hard failures raise; check outcomes are reported, not
raised. :func:`customers_of`: the enabled loads of a loaded network with their nominal powers.
:func:`network_record`: a loaded network's row of ``catalog/networks``; :func:`inspect_text`: the
summary of a diagnosed network that ``inspect`` prints.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from gridfm_datakit_distr.engine.context import DssContext, SolveStatus
from gridfm_datakit_distr.engine.setpoints import SetpointReport, setpoint_report
from gridfm_datakit_distr.extract.extract_electrical import declared_line_amps, extract_circuit
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import base_variant_id
from gridfm_datakit_distr.model.topology import galvanic_zones
from gridfm_datakit_distr.model.units import PHASE_LABELS, SQRT3
from gridfm_datakit_distr.networks.catalog import LocalSource, Network, Source
from gridfm_datakit_distr.networks.compile import CompileRecord, compile_network
from gridfm_datakit_distr.normalize.bases import BaseReport, check_bases, fix_bases, s_base_va
from gridfm_datakit_distr.normalize.loads import LoadNormalisation, normalize_loads
from gridfm_datakit_distr.normalize.neutral import NeutralReport, classify_neutral
from gridfm_datakit_distr.normalize.phases import PhaseReport, phase_consistency


@dataclass(frozen=True, slots=True)
class PrepareOptions:
    """Normalisation parameters (config ``networks``: ``load_vminpu``, ``load_vmaxpu``,
    ``s_base_va``) and solver settings."""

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
    """A loaded network with its reports (``inspect``, the conformance suite)."""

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

    ``edits`` (a variant's script) run right after the load normalisation, so that a variant's
    load model (ZIP) stays; the model is extracted as ``variant_id`` (default: the base variant).
    """
    opts = options or PrepareOptions()
    ctx = DssContext.new()
    compiled = compile_network(ctx, network, root)
    line_amps = declared_line_amps(ctx) if edits else None
    loads = normalize_loads(ctx, vminpu=opts.vminpu, vmaxpu=opts.vmaxpu)
    for command in edits:
        ctx.command(command)
    ctx.set_options(tolerance=opts.tolerance, max_iterations=opts.max_iterations)
    status = ctx.solve()
    variant = variant_id or base_variant_id(network.id)
    model, excluded = extract_circuit(ctx, network.id, variant, line_amps)
    # the model reads a source's conductors as phases a, b, c 120° apart (and a fourth as a
    # neutral): OpenDSS's n-phase Vsource is 360°/n apart, so refuse before the base check
    for e in model.elements:
        if e.enabled and e.element_class == "vsource" and e.n_conductors not in (1, 3):
            raise ValueError(
                f"voltage source {e.name} has {e.n_conductors} phases; only one- and three-phase "
                "sources are supported (a two-phase Vsource is a split-phase supply: model it "
                "with a centre-tapped transformer)"
            )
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


def network_record(loaded: LoadedNetwork, source: Source | LocalSource) -> dict[str, Any]:
    """The row of ``catalog/networks`` of a network right after :func:`load_network` (its context
    unchanged since), but for its index and representation in the dataset (``manifest.json``):
    provenance from its catalog ``source`` (a local network's: ``local``, the master's SHA-256),
    counts, neutral representation, power base, frequency and engine version."""
    ctx, model, opts = loaded.ctx, loaded.model, loaded.options
    zones = galvanic_zones([n.bus for n in model.nodes], model.elements)
    s_base = s_base_va(ctx, model, zones)[0] if opts.s_base_va is None else opts.s_base_va
    return {
        "network_id": loaded.network.id,
        "source": source.id,
        "original_format": "opendss",
        "converter": None,
        "license": source.license,
        "citation": source.citation,
        "n_buses": len({n.bus for n in model.nodes}),
        "n_nodes": model.n_nodes,
        "n_elements": len(model.elements),
        "neutral_representation": classify_neutral(model, zones).representation,
        "has_split_phase": any(n.conductor in ("s1", "s2") for n in model.nodes),
        "s_base_va": float(s_base),
        "frequency_hz": float(ctx.api.Solution.Frequency()),
        "engine_version": ctx.engine_version(),
        "source_sha256": source.manifest_sha256,
    }


def inspect_text(prepared: PreparedNetwork, license: str) -> str:
    """Human summary of a diagnosed network (``gridfm_datakit_distr inspect``): recipe, counts,
    neutral, voltage levels, power base, load, normalisation, base case and checks."""
    network, model, ctx = prepared.network, prepared.model, prepared.ctx
    classes = Counter(e.element_class for e in model.elements)
    levels: dict[float, list[float]] = {}  # nominal kV LN rounded -> [kV LN, zones]
    for zone in prepared.bases.zones:
        if zone.nominal_kv_ln is not None:
            levels.setdefault(round(zone.nominal_kv_ln, 9), [zone.nominal_kv_ln, 0])[1] += 1
    neutral = prepared.neutral
    kinds = Counter(z.kind for z in neutral.zones)
    p = q = 0.0
    n_loads = 0
    with ctx.engine_call("Loads"):
        i = ctx.api.Loads.First()
        while i > 0:
            p, q, n_loads = p + ctx.api.Loads.kW(), q + ctx.api.Loads.kvar(), n_loads + 1
            i = ctx.api.Loads.Next()
    stop = network.master_stop_before
    lines = [
        f"{network.id} ({network.source}; licence: {license})",
        f"master: {network.master}" + (f" (up to '{stop}')" if stop else ""),
        f"recipe: {len(prepared.compiled.extra_commands)} extra commands, "
        f"base loads {network.base_loads}",
        f"buses {len({n.bus for n in model.nodes})}, nodes {model.n_nodes}, elements "
        f"{len(model.elements)} (+{len(prepared.excluded)} disabled)",
        "elements: " + ", ".join(f"{k} {v}" for k, v in sorted(classes.items())),
        f"neutral: {neutral.representation} (zones: "
        + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items()))
        + f"); grounded neutrals {len(neutral.grounded_neutrals)}, floating islands "
        f"{len(neutral.floating_islands)}",
        f"split phase: {'yes' if any(n.conductor in ('s1', 's2') for n in model.nodes) else 'no'}",
        "voltage levels (kV LL): "
        + ", ".join(
            f"{kv * SQRT3:.4g}" + (f" (x{zones:g})" if zones > 1 else "")
            for kv, zones in (levels[k] for k in sorted(levels, reverse=True))
        ),
        f"s_base: {prepared.s_base[0] / 1e3:.6g} kVA ({prepared.s_base[1]})",
        f"total load: {p:.6g} kW, {q:.6g} kvar ({n_loads} loads)",
        "normalisation:",
    ]
    b = prepared.compiled.base_loads
    if b is not None:
        lines.append(f"  base loads: {network.base_loads} ({b.n_loads} loads, "
                     f"{b.total_kw_before:.6g} -> {b.total_kw:.6g} kW, coincident peak / mean "
                     f"{b.coincident_peak_ratio:.6g} over {b.window_h:g} h)")  # fmt: skip
    loads = prepared.loads
    before = ", ".join(f"model {k}: {v}" for k, v in loads.models_before.items())
    lines += [
        f"  loads: constant_power, vminpu {loads.vminpu}, vmaxpu {loads.vmaxpu} "
        f"({loads.n_loads} loads; before: {before})",
        f"  voltage bases: {len(prepared.base_fix)} buses re-based; max deviation "
        f"{prepared.bases_as_loaded.max_deviation:.1e} as loaded, "
        f"{prepared.bases.max_deviation:.1e} after",
    ]
    pu = np.abs(ctx.ynode_voltages()) / model.base_v()
    phase = np.array([n.conductor in PHASE_LABELS for n in model.nodes], dtype=bool)
    vmin, vmax = (pu[phase].min(), pu[phase].max()) if phase.any() else (np.nan, np.nan)
    solve = prepared.solve
    lines.append(
        f"base case (taps as compiled): {'converged' if solve.converged else 'NOT converged'} in "
        f"{solve.iterations} iterations (Tolerance {prepared.options.tolerance:g}); setpoints max "
        f"deviation {prepared.setpoints.max_rel:.0e}, {len(prepared.setpoints.off)} off; phase "
        f"voltages {vmin:.4f}-{vmax:.4f} pu"
    )
    checks = {
        "C1_converged": solve.converged,
        "C5_phases": prepared.phases.passes(),
        "C6_neutral": prepared.neutral.passes(network.neutral),
        "bases": prepared.bases.passes(),
        "setpoints": prepared.setpoints.passes(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    lines.append("checks: " + ("all pass" if not failed else "FAIL " + ", ".join(failed)))
    return "\n".join(lines) + "\n"
