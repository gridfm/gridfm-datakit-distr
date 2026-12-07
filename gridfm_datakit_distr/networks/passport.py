"""Network passports (outputs.md §3): provenance, recipe, normalisations, checks.

A passport is a JSON document per network: what was compiled and from where (licence, citation,
checksums), how (recipe and normalisations) and what came
out (counts, voltage levels, neutral representation, base case). ``inspect_text`` renders the
human summary of ``gridfm_datakit_distr inspect``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from gridfm_datakit_distr.io.schema import SCHEMA_VERSION
from gridfm_datakit_distr.model.units import PHASE_LABELS, SQRT3
from gridfm_datakit_distr.networks.catalog import Catalog
from gridfm_datakit_distr.networks.prepare import PreparedNetwork

SLACK_DEFINITION = (
    "Vsource bus nodes at their solved voltages; the source impedance is not part of the "
    "network admittance"
)


def _voltage_levels(prepared: PreparedNetwork) -> list[dict[str, Any]]:
    levels: dict[float, dict[str, Any]] = {}
    for zone in prepared.bases.zones:
        if zone.nominal_kv_ln is None:
            continue
        key = round(zone.nominal_kv_ln, 9)
        level = levels.setdefault(
            key, {"kv_ln": zone.nominal_kv_ln, "kv_ll": zone.nominal_kv_ln * SQRT3,
                  "zones": 0, "buses": 0},
        )  # fmt: skip
        level["zones"] += 1
        level["buses"] += len(zone.buses)
    return [levels[k] for k in sorted(levels, reverse=True)]


def _total_load(prepared: PreparedNetwork) -> dict[str, Any]:
    api = prepared.ctx.api
    p = q = 0.0
    n = 0
    with prepared.ctx.engine_call("Loads"):
        i = api.Loads.First()
        while i > 0:
            p += float(api.Loads.kW())
            q += float(api.Loads.kvar())
            n += 1
            i = api.Loads.Next()
    return {"n_loads": n, "p_kw": p, "q_kvar": q}


def _phase_voltages(prepared: PreparedNetwork) -> list[float]:
    """Min and max phase-to-ground voltage (pu of the bus base) of the base case."""
    model = prepared.model
    pu = np.abs(prepared.ctx.ynode_voltages()) / model.base_v()
    phase = np.array([n.conductor in PHASE_LABELS for n in model.nodes], dtype=bool)
    return [float(pu[phase].min()), float(pu[phase].max())] if phase.any() else []


def _recipe(prepared: PreparedNetwork) -> dict[str, Any]:
    network, compiled = prepared.network, prepared.compiled
    return {
        "master": network.master,
        "master_stop_before": network.master_stop_before,
        "extra_commands": list(compiled.extra_commands),
        "base_loads": network.base_loads,
        "load_actions": list(compiled.load_actions),
    }


def _normalisation(prepared: PreparedNetwork) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    b = prepared.compiled.base_loads
    if b is not None:
        steps.append({
            "step": "base_loads", "policy": prepared.network.base_loads,
            "n_loads": b.n_loads, "total_kw_before": b.total_kw_before, "total_kw": b.total_kw,
            "total_kvar": b.total_kvar, "coincident_peak_ratio": b.coincident_peak_ratio,
            "window_h": b.window_h,
            "commands_sha256": b.commands_sha256,
        })  # fmt: skip
    loads = prepared.loads
    steps.append({
        "step": "loads", "model": "constant_power", "vminpu": loads.vminpu,
        "vmaxpu": loads.vmaxpu, "n_loads": loads.n_loads,
        "models_before": {str(k): v for k, v in loads.models_before.items()},
    })  # fmt: skip
    steps.append({
        "step": "voltage_bases", "rebased_buses": len(prepared.base_fix),
        "max_deviation_as_loaded": prepared.bases_as_loaded.max_deviation,
        "max_deviation": prepared.bases.max_deviation,
        "ambiguous": list(prepared.bases.ambiguous), "conflicts": list(prepared.bases.conflicts),
    })  # fmt: skip
    return steps


def _neutral(prepared: PreparedNetwork) -> dict[str, Any]:
    neutral = prepared.neutral
    return {
        "expected": prepared.network.neutral,
        "zones": dict(sorted(Counter(z.kind for z in neutral.zones).items())),
        "grounded_neutrals": len(neutral.grounded_neutrals),
        "floating_islands": len(neutral.floating_islands),
        "grounded_pc_in_explicit": len(neutral.grounded_pc_in_explicit),
    }


def _counts(prepared: PreparedNetwork) -> dict[str, Any]:
    model = prepared.model
    return {
        "buses": len({n.bus for n in model.nodes}),
        "nodes": model.n_nodes,
        "elements": len(model.elements),
        "by_class": dict(sorted(Counter(e.element_class for e in model.elements).items())),
        "disabled": len(prepared.excluded),
    }


def _base_case(prepared: PreparedNetwork) -> dict[str, Any]:
    return {
        "controls": "ControlMode OFF, taps and capacitor states as compiled",
        "converged": prepared.solve.converged,
        "iterations": prepared.solve.iterations,
        "tolerance": prepared.options.tolerance,
        "setpoints_max_rel": prepared.setpoints.max_rel,
        "off_setpoint": len(prepared.setpoints.off),
        "phase_voltage_pu": _phase_voltages(prepared),
    }


def _checks(prepared: PreparedNetwork) -> dict[str, bool]:
    return {
        "C1_converged": prepared.solve.converged,
        "C4_coverage": True,  # unsupported elements raise in the extraction
        "C5_phases": prepared.phases.passes(),
        "C6_neutral": prepared.neutral.passes(prepared.network.neutral),
        "bases": prepared.bases.passes(),
        "setpoints": prepared.setpoints.passes(),
    }


def _known_differences(prepared: PreparedNetwork) -> list[str]:
    network, known = prepared.network, []
    if network.extra_commands or network.base_loads != "as_is":
        known.append("source model compiled with corrections (recipe: extra_commands, base_loads), "
                     "each explained in the package's networks/catalog.yaml")  # fmt: skip
    if prepared.base_fix:
        known.append(f"{len(prepared.base_fix)} buses re-based from OpenDSS's nearest listed base "
                     "to their zone nominal voltage")  # fmt: skip
    return known


def build_passport(prepared: PreparedNetwork, catalog: Catalog) -> dict[str, Any]:
    """The passport of a prepared network (JSON-serialisable)."""
    network, model = prepared.network, prepared.model
    source = catalog.source(network.source)
    return {
        "network_id": network.id,
        "schema_version": SCHEMA_VERSION,
        "source": source.id,
        "source_url": source.homepage,
        "doi": source.doi,
        "license": source.license,
        "citation": source.citation,
        "country": source.country,
        "checksums": {
            "source_manifest_sha256": source.manifest_sha256,
            "master_sha256": source.manifest.get(network.master),
            "compiled_sha256": prepared.compiled.master_sha256,
        },
        "original_format": "opendss",
        "converter": None,
        "engine_version": prepared.ctx.engine_version(),
        "recipe": _recipe(prepared),
        "normalisation": _normalisation(prepared),
        "s_base_va": prepared.s_base[0],
        "s_base_origin": prepared.s_base[1],
        "frequency_hz": float(prepared.ctx.api.Solution.Frequency()),
        "neutral_representation": prepared.neutral.representation,
        "neutral": _neutral(prepared),
        "voltage_levels": _voltage_levels(prepared),
        "counts": _counts(prepared),
        "has_split_phase": any(n.conductor in ("s1", "s2") for n in model.nodes),
        "total_load": _total_load(prepared),
        "base_case": _base_case(prepared),
        "checks": _checks(prepared),
        "slack_definition": SLACK_DEFINITION,
        "known_differences": _known_differences(prepared),
        "excluded_elements": list(prepared.excluded),
    }


def write_passport(passport: dict[str, Any], directory: Path) -> Path:
    """Write ``<directory>/<network_id>.json`` (ids with '/' make sub-folders)."""
    path = directory / f"{passport['network_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(passport, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def inspect_text(passport: dict[str, Any]) -> str:
    """Human summary of a passport (``gridfm_datakit_distr inspect``)."""
    p = passport
    counts, recipe, base = p["counts"], p["recipe"], p["base_case"]
    classes = ", ".join(f"{k} {v}" for k, v in counts["by_class"].items())
    levels = ", ".join(
        f"{lv['kv_ll']:.4g}" + (f" (x{lv['zones']})" if lv["zones"] > 1 else "")
        for lv in p["voltage_levels"]
    )
    zones = ", ".join(f"{v} {k}" for k, v in p["neutral"]["zones"].items())
    load = p["total_load"]
    lines = [
        f"{p['network_id']} ({p['source']}; licence: {p['license']})",
        f"master: {recipe['master']}"
        + (f" (up to '{recipe['master_stop_before']}')" if recipe["master_stop_before"] else ""),
        f"recipe: {len(recipe['extra_commands'])} extra commands, "
        f"base loads {recipe['base_loads']}",
        f"buses {counts['buses']}, nodes {counts['nodes']}, elements {counts['elements']}"
        f" (+{counts['disabled']} disabled)",
        f"elements: {classes}",
        f"neutral: {p['neutral_representation']} (zones: {zones}); grounded neutrals "
        f"{p['neutral']['grounded_neutrals']}, floating islands {p['neutral']['floating_islands']}",
        f"split phase: {'yes' if p['has_split_phase'] else 'no'}",
        f"voltage levels (kV LL): {levels}",
        f"s_base: {p['s_base_va'] / 1e3:.6g} kVA ({p['s_base_origin']})",
        f"total load: {load['p_kw']:.6g} kW, {load['q_kvar']:.6g} kvar ({load['n_loads']} loads)",
        "normalisation:",
    ]
    for step in p["normalisation"]:
        if step["step"] == "loads":
            before = ", ".join(f"model {k}: {v}" for k, v in step["models_before"].items())
            window = f"vminpu {step['vminpu']}, vmaxpu {step['vmaxpu']}"
            lines.append(
                f"  loads: {step['model']}, {window} ({step['n_loads']} loads; before: {before})"
            )
        elif step["step"] == "voltage_bases":
            lines.append(f"  voltage bases: {step['rebased_buses']} buses re-based; max deviation "
                         f"{step['max_deviation_as_loaded']:.1e} as loaded, "
                         f"{step['max_deviation']:.1e} after")  # fmt: skip
        elif step["step"] == "base_loads":
            ratio = step["coincident_peak_ratio"]
            change = (f"{step['total_kw_before']:.6g} -> {step['total_kw']:.6g} kW, coincident "
                      f"peak / mean {ratio:.6g} over {step['window_h']:g} h")  # fmt: skip
            lines.append(f"  base loads: {step['policy']} ({step['n_loads']} loads, {change})")
    vmin, vmax = base["phase_voltage_pu"] or [float("nan")] * 2
    lines.append(
        f"base case (taps as compiled): {'converged' if base['converged'] else 'NOT converged'} in "
        f"{base['iterations']} iterations (Tolerance {base['tolerance']:g}); setpoints max "
        f"deviation {base['setpoints_max_rel']:.0e}, {base['off_setpoint']} off; phase voltages "
        f"{vmin:.4f}-{vmax:.4f} pu"
    )
    failed = [name for name, ok in p["checks"].items() if not ok]
    lines.append("checks: " + ("all pass" if not failed else "FAIL " + ", ".join(failed)))
    return "\n".join(lines) + "\n"
