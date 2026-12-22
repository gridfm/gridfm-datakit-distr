"""The part layout of a dataset: which chunk part holds scenario ``s`` of a variant.

A snapshot dataset cuts each variant's ``n`` scenarios into chunks of ``chunk_size``: scenario
``s`` lies in chunk ``s // chunk_size`` and a variant has ``ceil(n / chunk_size)`` chunks. A QSTS
dataset cuts each trajectory on its own (:class:`~gridfm_datakit_distr.model.trajectory.
TrajectoryPlan`): ``R=2, T=7, C=3`` gives 6 chunks, not 5, and ``s=11`` of ``T=8, C=3`` lies in
chunk 4, not 3. Every reader of a dataset's parts (reader, merge) asks this module, built from the
resolved config of ``manifest.json``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from gridfm_datakit_distr.model.trajectory import TrajectoryPlan

__all__ = ["PartLayout", "trajectory_plan"]


def trajectory_plan(config: Mapping[str, Any]) -> TrajectoryPlan | None:
    """The trajectory plan of a resolved config (``manifest.json``'s), None for a snapshot one
    (a config before schema 2.5.0 has no ``scenarios.mode``)."""
    scenarios = config["scenarios"]
    if scenarios.get("mode") != "qsts":
        return None
    t = scenarios["trajectories"]
    return TrajectoryPlan(
        start_indices=tuple(int(a) for a in t["start_indices"]),
        warmup_steps=int(t["warmup_steps"]),
        steps=int(t["steps"]),
        input_step_s=int(t["input_step_s"]),
        output_step_s=int(t["output_step_s"]),
        control_step_s=int(scenarios["controls"]["step_s"]),
        chunk_size=int(config["settings"]["chunk_size"]),
    )


@dataclass(frozen=True, slots=True)
class PartLayout:
    """The chunks of one variant of a dataset (module docstring)."""

    n_scenarios: int
    """Scenarios per variant (``R * T`` for QSTS)."""
    chunk_size: int
    plan: TrajectoryPlan | None
    """The trajectory plan of a QSTS dataset, None for a snapshot one."""

    @classmethod
    def of(cls, config: Mapping[str, Any]) -> PartLayout:
        """The layout of a resolved config (``manifest.json``'s)."""
        return cls(
            n_scenarios=int(config["scenarios"]["n_scenarios_per_variant"]),
            chunk_size=int(config["settings"]["chunk_size"]),
            plan=trajectory_plan(config),
        )

    @property
    def n_chunks(self) -> int:
        """The chunks of a variant."""
        if self.plan is not None:
            return self.plan.n_parts
        return -(-self.n_scenarios // self.chunk_size)

    def chunk(self, s: int) -> int:
        """The chunk holding scenario ``s`` of a variant (``IndexError`` out of a QSTS plan)."""
        if self.plan is not None:
            return self.plan.locate(s)[0]
        return s // self.chunk_size

    def path_chunks(self) -> tuple[int, ...]:
        """The first chunk of each trajectory, which holds its ``trajectories/paths`` row; empty
        for a snapshot dataset."""
        if self.plan is None:
            return ()
        return tuple(r * self.plan.parts_per_path for r in range(self.plan.n_paths))
