"""Variant generator.

A variant is the network as compiled by its catalog recipe plus an OpenDSS edit script drawn from
the config. Each attempt is compiled afresh, its edits are checked against the perturbation
(:func:`check_edits` and read-backs: a wrong edit is a bug, raised), and its base case must pass
C1 (converges) and C2 (KCL residual). A variant failing C1 or C2 is redrawn with the next
attempt's streams, at most :data:`MAX_ATTEMPTS` times; then it is recorded as failed, with the
reasons, for the manifest. Datasets hold only sampled variants (``v0000`` ...); the default
config perturbs every one of them.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from gridfm_datakit_distr.extract.injections import injections
from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel
from gridfm_datakit_distr.model.ids import variant_id
from gridfm_datakit_distr.model.seeds import network_key, variant_seed
from gridfm_datakit_distr.model.topology import SwitchingGraph, is_open
from gridfm_datakit_distr.model.units import generator_name
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import LoadedNetwork, PrepareOptions, load_network
from gridfm_datakit_distr.validate.residual import residual
from gridfm_datakit_distr.variants.perturbation import (
    Perturbation,
    VariantSpec,
    check_edits,
    edit_script,
    placed_units,
    sample_perturbation,
)
from gridfm_datakit_distr.variants.targets import VariantTargets

MAX_ATTEMPTS = 3
EDIT_TOL = 1e-12
"""Largest relative deviation of an edited line's Yprim from its perturbation (round-off ~1e-15)."""


class VariantError(RuntimeError):
    """An edit script did not realise its perturbation: a bug, never resampled."""


@dataclass(frozen=True, slots=True)
class VariantResult:
    network_id: str
    variant_idx: int
    seed: int
    """Fingerprint of the variant's seed sequence (``seed`` column)."""
    status: Literal["ok", "failed"]
    perturbation: Perturbation | None
    """The accepted attempt's perturbation; None if every attempt failed."""
    script: tuple[str, ...]
    failures: tuple[str, ...]
    """``attempt <a>: <check>: <reason>`` of every rejected attempt."""
    model: ElectricalModel | None
    prepared: LoadedNetwork | None = field(default=None, repr=False, compare=False)
    """The accepted attempt's compiled network, kept when asked for (``keep_prepared``) for a
    :class:`~gridfm_datakit_distr.solve.pf_batch.VariantRunner` to take over."""

    @property
    def variant_id(self) -> str:
        return variant_id(self.network_id, self.variant_idx)

    @property
    def script_sha1(self) -> str:
        return hashlib.sha1("\n".join(self.script).encode("utf-8")).hexdigest()

    def record(self) -> dict[str, Any]:
        """The row of ``variants/variants`` (outputs.md §4)."""
        if self.model is None or self.perturbation is None:
            raise ValueError(f"{self.variant_id} failed: it has no record, only failures")
        return {
            "variant_id": self.variant_id,
            "network_id": self.network_id,
            "variant_idx": self.variant_idx,
            "seed": self.seed,
            "perturbation": self.perturbation.to_json(),
            "perturbation_script_sha1": self.script_sha1,
            "n_nodes": len(self.model.nodes),
            "n_elements": len(self.model.elements),
        }


def physics_failures(prepared: LoadedNetwork) -> list[str]:
    """C1 and C2 on the base case of a prepared variant; empty when both pass."""
    if not prepared.solve.converged:
        return [f"C1: not converged after {prepared.solve.iterations} iterations"]
    ctx, model = prepared.ctx, prepared.model
    r = residual(
        model, ctx.ynode_voltages(), injections(ctx, model), tolerance=prepared.options.tolerance
    )
    return [] if r.passes() else [f"C2: KCL residual ratio {r.ratio:.1e} at {r.worst_node}"]


def readback_mismatches(
    p: Perturbation, targets: VariantTargets, prepared: LoadedNetwork
) -> list[str]:
    """Grounding resistances, added earth electrodes, load connections, ZIP weights (as
    extracted: constant power where ``p`` draws none), DER units, the source admittance and the
    switched elements of ``prepared`` that differ from ``p``, and the nodes the topology edits
    leave without supply."""
    api, model = prepared.ctx.api, prepared.model
    out = []
    for g in targets.groundings:
        if g.key not in p.grounding_ohm:
            continue
        ohm, name = p.grounding_ohm[g.key], g.element.split(".", 1)[1]
        if g.winding is None:
            api.Reactors.Name(name)
            got = float(api.Reactors.R())
        else:
            api.Transformers.Name(name)
            api.Transformers.Wdg(g.winding)
            got = float(api.Transformers.Rneut())
        if not math.isclose(got, ohm, rel_tol=EDIT_TOL, abs_tol=1e-15):
            out.append(f"{g.key}: resistance {got!r}, drawn {ohm!r}")
    elements = {e.name: e for e in model.elements}
    node_idx = {n.opendss_node: n.idx for n in model.nodes}
    for t in targets.neutrals:
        if t.element not in p.earthing_ohm:
            continue
        e, y = elements.get(t.element), 1.0 / p.earthing_ohm[t.element]
        if e is None or e.yprim is None or e.terminals != [[node_idx.get(t.node)], [GROUND]]:
            out.append(f"{t.element}: not from {t.node} to ground")
        elif np.abs(e.yprim - np.array([[y, -y], [-y, y]])).max() > EDIT_TOL * y:
            out.append(f"{t.element}: Yprim {e.yprim[0, 0]!r}, drawn 1/R = {y!r} S")
    for load, (_, new) in p.phases.items():
        bus, *conductors = new.split(".")
        nodes = [
            model.nodes[k].opendss_node if k != GROUND else "0" for k in elements[load].terminals[0]
        ]
        expected = [f"{bus}.{c}" for c in conductors] + ["0"] * (len(nodes) - len(conductors))
        if nodes != expected:
            out.append(f"{load}: nodes {nodes}, drawn {expected}")
    for e in model.elements:
        if e.element_class == "load":
            weights, drawn = e.zip.weights if e.zip else None, p.load_zip.get(e.name)
            if weights is None and drawn is None:
                continue
            if (
                weights is None
                or drawn is None
                or not np.allclose(weights, drawn, rtol=EDIT_TOL, atol=1e-15)
            ):
                out.append(f"{e.name}: ZIP weights {weights}, drawn {drawn}")

    def nodes_of(name: str) -> list[int] | None:
        e = elements.get(name)
        return None if e is None else e.terminals[0]

    for prefix, load in [(prefix, load) for prefix, loads in placed_units(p) for load in loads]:
        generator = generator_name(prefix, load)
        if nodes_of(generator) is None or nodes_of(generator) != nodes_of(load):
            out.append(f"{generator}: not on the nodes of {load}")
    if p.source_impedance != 1.0 and targets.source is not None:
        y0 = targets.source.y_s / p.source_impedance
        y_s = read_source(prepared.ctx, model).y_s
        deviation = float(np.abs(y_s - y0).max() / np.abs(y0).max())
        if deviation > EDIT_TOL:
            out.append(f"{targets.source.element}: admittance deviates by {deviation:.1e}")
    for names, closed in ((p.topology_closed, True), (p.topology_opened, False)):
        for name in names:
            if name not in elements or is_open(elements[name]) == closed:
                out.append(f"{name}: not {'closed' if closed else 'open'}")
    if (p.topology_closed or p.topology_opened) and targets.switching is not None:
        lost = targets.switching.energized() - SwitchingGraph.of(model).energized()
        if lost:
            out.append(f"topology: {len(lost)} nodes without supply, e.g. {sorted(lost)[0]}")
    return out


def generate_variant(
    network: Network,
    targets: VariantTargets,
    spec: VariantSpec,
    seed: int,
    k: int,
    *,
    options: PrepareOptions | None = None,
    root: Path | None = None,
    keep_prepared: bool = False,
) -> VariantResult:
    """Variant ``k`` of ``network``, drawn as ``spec`` says (:func:`sample_perturbation`). Its
    draws depend on the network's id, not on its place in the dataset. With ``keep_prepared``
    the result carries the accepted attempt's compiled network (its OpenDSS context stays
    alive)."""
    vid = variant_id(network.id, k)
    net = network_key(network.id)
    fingerprint = variant_seed(seed, net, k)
    opts = options or PrepareOptions()
    failures: list[str] = []
    for attempt in range(MAX_ATTEMPTS):
        p = sample_perturbation(spec, targets, seed, net, k, attempt)
        script = edit_script(p, targets, (opts.vminpu, opts.vmaxpu))
        prepared = load_network(network, options, root, variant_id=vid, edits=script)
        deviation = check_edits(p, targets, prepared.model)
        if deviation > EDIT_TOL:
            raise VariantError(
                f"{vid}: edits not realised: line Yprims deviate from the perturbation by "
                f"{deviation:.1e} (tolerance {EDIT_TOL:g})"
            )
        mismatches = readback_mismatches(p, targets, prepared)
        if mismatches:
            raise VariantError(f"{vid}: edits not realised: {'; '.join(mismatches[:3])}")
        reasons = physics_failures(prepared)
        if not reasons:
            return VariantResult(
                network.id, k, fingerprint, "ok", p, tuple(script), tuple(failures),
                prepared.model, prepared if keep_prepared else None,
            )  # fmt: skip
        failures += [f"attempt {attempt}: {reason}" for reason in reasons]
    return VariantResult(network.id, k, fingerprint, "failed", None, (), tuple(failures), None)
