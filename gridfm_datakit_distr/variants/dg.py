"""The capacity of a network's dispatchable generators (DG).

As in the DG case study of Geth, Claeys and Deconinck ("Optimal power flow in four-wire distribution
networks: formulation and benchmarking", PSCC 2022, §IV-B): a DG at every 4th load
(:func:`~gridfm_datakit_distr.variants.perturbation.dg_sites`), every DG with the same capacity
``P^max``. The paper sizes them "such that [...] the DGs can congest the network" and gives no
number. Ours is a rule without a power flow: the units together have ``der.dg.capacity_scale``
times the customers' total nominal apparent power, split equally,
``P^max = scale · Σ |S_nominal| / n_units``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from gridfm_datakit_distr.networks.prepare import Customer
from gridfm_datakit_distr.variants.perturbation import dg_sites
from gridfm_datakit_distr.variants.targets import VariantTargets


@dataclass(frozen=True, slots=True)
class DGCapacity:
    """The capacity of a network's DG, as ``manifest.json`` records it."""

    status: str
    """``ok``; ``no_site`` (fewer than 4 loads)."""
    n_units: int
    p_max_w: float | None = None
    """``P^max`` (W) with ``ok``, else None."""

    @property
    def kw(self) -> float | None:
        """``P^max`` in kW, None without a capacity."""
        return None if self.p_max_w is None else self.p_max_w / 1e3

    def record(self) -> dict[str, Any]:
        return {"status": self.status, "n_units": self.n_units, "p_max_w": self.p_max_w}


def dg_capacity(targets: VariantTargets, customers: Sequence[Customer], scale: float) -> DGCapacity:
    """The DG capacity of a network: ``targets`` its unperturbed targets, ``customers`` its
    loads with their nominal powers, ``scale`` the units' total capacity per unit of theirs."""
    n = len(dg_sites(targets))
    if n == 0:
        return DGCapacity("no_site", 0)
    total = sum(abs(complex(c.p_w, c.q_var)) for c in customers)
    return DGCapacity("ok", n, scale * total / n)
