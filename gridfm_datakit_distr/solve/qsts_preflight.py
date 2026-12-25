"""What a QSTS runner refuses or verifies before its first tick (B13 A04-A09).

Refused with the offending element named: placed dispatchable generators (their set-points have
no chronology yet), placed storage without ``scenarios.storage``, native ``Storage`` units and
input providers without indexed reads. ``InvControl`` controls are refused at compile (the
extractor names the unsupported element). Native dynamic elements are refused because their
injection cannot be reproduced exactly on the label context. The live and label contexts must
be two identical compilations of the same variant edit script
(:func:`check_context_equivalence`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from gridfm_datakit_distr.config.schema import GenerationConfig, QstsScenarios
from gridfm_datakit_distr.networks.catalog import Network
from gridfm_datakit_distr.networks.prepare import Customer, LoadedNetwork
from gridfm_datakit_distr.scenarios.controls import read_controls, read_state
from gridfm_datakit_distr.scenarios.profiles import LoadDraw, SyntheticProvider, make_provider
from gridfm_datakit_distr.solve.frozen import ContextWiring, NativeUnits
from gridfm_datakit_distr.solve.qsts_schedule import window_issues
from gridfm_datakit_distr.variants.perturbation import Perturbation, placed_units

__all__ = [
    "IndexedProvider",
    "check_context_equivalence",
    "indexed_provider",
    "refuse_native_storage",
    "refuse_unscheduled_units",
]


class IndexedProvider(Protocol):
    """An input provider with deterministic indexed reads (B13 A04, A05)."""

    name: str

    @property
    def n_times(self) -> int: ...

    @property
    def interval_s(self) -> int: ...

    def read_index(self, t: int) -> LoadDraw: ...


def refuse_unscheduled_units(variant_id: str, p: Perturbation, storage: object | None) -> None:
    """``ValueError`` for placed DG units, and for placed storage units without ``storage``
    (``scenarios.storage``): their set-points have no chronology."""
    for kind, placed in placed_units(p):
        if placed and (kind == "dg" or (kind == "bess" and storage is None)):
            raise ValueError(
                f"{variant_id}: QSTS runs no placed {kind} units "
                f"{'yet' if kind == 'dg' else 'without scenarios.storage'} ({len(placed)}): "
                "their set-points have no chronology"
            )


def refuse_native_storage(variant_id: str, native: NativeUnits) -> None:
    """``ValueError`` naming the network's own ``Storage`` units, if any."""
    dynamic = [u for u, c in zip(native.units, native.classes, strict=True) if c == "storage"]
    if dynamic:
        raise ValueError(
            f"{variant_id}: native dynamic elements are not supported on the Q1A "
            f"path (their injection cannot be reproduced exactly): storage {dynamic}"
        )


def indexed_provider(
    config: GenerationConfig,
    customers: Sequence[Customer],
    network: Network,
    root: Path | None,
    level: float,
    variant_id: str,
) -> IndexedProvider:
    """The config's input provider for ``customers`` (scaled by ``level``, the variant's scale);
    ``ValueError`` for the synthetic provider (it draws randomly) or when the trajectories do
    not fit its rows."""
    built = make_provider(config.loads, customers, network, root, level)
    if isinstance(built, SyntheticProvider):
        raise ValueError(
            f"{variant_id}: QSTS needs indexed input reads; the synthetic provider draws randomly"
        )
    check_provider_window(config, built, variant_id)
    return built


def check_provider_window(
    config: GenerationConfig, provider: IndexedProvider, variant_id: str
) -> None:
    """``ValueError`` when the trajectories do not fit ``provider``'s rows (the preflight refuses
    this for catalog profiles; here for any provider)."""
    assert isinstance(config.scenarios, QstsScenarios)
    window = window_issues(config.scenarios.trajectories, provider.n_times, provider.interval_s)
    if window:
        raise ValueError(f"{variant_id}: " + "; ".join(window))


def check_context_equivalence(
    live: LoadedNetwork,
    label: LoadedNetwork,
    variant_id: str,
    load_elements: tuple[str, ...],
    live_wiring: ContextWiring,
    label_wiring: ContextWiring,
) -> None:
    """Verify that two compilations of the same variant edit script match (B13 A07).

    Names, node mapping, compiled taps and capacitor steps, source and voltage bases must
    agree, and each context's independently derived indices must map to the same elements.
    Raises :class:`ValueError` naming every mismatch.
    """
    problems: list[str] = []
    if live.ctx.ynode_order() != label.ctx.ynode_order():
        problems.append("node mapping (YNodeOrder) differs")
    live_nodes = [(n.opendss_node, n.kv_base_ln) for n in live.model.nodes]
    label_nodes = [(n.opendss_node, n.kv_base_ln) for n in label.model.nodes]
    if [n for n, _ in live_nodes] != [n for n, _ in label_nodes]:
        problems.append("model nodes differ")
    elif not np.allclose(
        [b for _, b in live_nodes], [b for _, b in label_nodes], rtol=0.0, atol=1e-12
    ):
        problems.append("voltage bases differ")
    live_elements = [(e.name, e.element_class, e.enabled) for e in live.model.elements]
    label_elements = [(e.name, e.element_class, e.enabled) for e in label.model.elements]
    if live_elements != label_elements:
        problems.append("element names, classes or enabled flags differ")
    state_live = read_state(live.ctx, variant_id, "as_is", read_controls(live.ctx))
    state_label = read_state(label.ctx, variant_id, "as_is", read_controls(label.ctx))
    if state_live.taps != state_label.taps:
        problems.append(f"compiled taps differ: {state_live.taps} vs {state_label.taps}")
    if state_live.capacitors != state_label.capacitors:
        problems.append("compiled capacitor steps differ")
    if live_wiring.source != label_wiring.source:
        problems.append(f"source differs: {live_wiring.source} vs {label_wiring.source}")
    for ctx, wiring, what in (
        (live.ctx, live_wiring, "live"),
        (label.ctx, label_wiring, "label"),
    ):
        names = [n.lower() for n in ctx.api.Loads.AllNames()]
        for idx, element in zip(wiring.load_idx, load_elements, strict=True):
            if names[idx - 1] != element.split(".", 1)[1].lower():
                problems.append(f"{what} context: load index {idx} is not {element}")
    if problems:
        raise ValueError(
            f"{variant_id}: the live and label contexts differ: " + "; ".join(problems)
        )
