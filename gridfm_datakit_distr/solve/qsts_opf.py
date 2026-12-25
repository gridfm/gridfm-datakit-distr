"""Snapshot OPF labels of QSTS outputs, on the isolated label context (B13 Q1C).

At each reported output, right after its frozen label solve, the snapshot
:class:`~gridfm_datakit_distr.solve.opf_labeller.OPFLabeller` labels the reached
:class:`~gridfm_datakit_distr.model.state.NetworkState` with the output's input frame: the same
problem, statuses, classes and verification as a snapshot scenario. The labeller is bound to the
**label** context, never the live one: its OpenDSS verification and the ``controls_hold`` static
check solve and edit the context it holds, and the label context is re-applied (frame and state)
before every frozen solve, so a label can never steer the live path. Warm-up rows and internal
control ticks are never labelled.

An output without a known live state (a diverged live step, an unreachable output) gets
``no_pf_label`` with the live reason: the snapshot fallback of settling the controls without DER
(``settle_no_der``) would invent a state the trajectory never reached, so it is never run here.
Sampled costs come from the trajectory's per-source-row ``"opf_costs"`` stream
(:func:`~gridfm_datakit_distr.model.seeds.trajectory_input_rng`): a path's costs do not shift
when ``steps`` or the number of paths change.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.model.seeds import trajectory_input_rng
from gridfm_datakit_distr.model.state import NetworkState
from gridfm_datakit_distr.solve.frozen import native_outputs_of
from gridfm_datakit_distr.solve.opf_labeller import OPFLabeller, OPFRow
from gridfm_datakit_distr.solve.pf_batch import ScenarioOutcome, VariantRunner

if TYPE_CHECKING:
    from gridfm_datakit_distr.solve.qsts import QstsOutput, QstsRunner

NO_PF_LABEL = "no_pf_label"
"""The OPF status of an output without a label to solve at: nothing is solved."""


class _LabelSide:
    """The part of a :class:`VariantRunner` that :class:`OPFLabeller` reads, on the QSTS
    runner's isolated label context: the placed PV, wind and storage units and the network's own
    units, fixed (QSTS places no dispatchable generators yet). A storage unit's active power is
    the live path's delivered baseline; the OPF may dispatch only its reactive power, here."""

    dg = None

    def __init__(self, runner: QstsRunner) -> None:
        self.pv, self.wind = runner.pv, runner.wind
        self.storage = runner.storage_setpoints
        self.ctx = runner.label.ctx
        self.model = runner.label.model
        self.customers = runner.customers
        self.load_elements = runner.load_elements
        self.native = runner.native_label
        self.native_units = runner.native_label.units
        self.net, self.k = runner.net, runner.k
        self._evaluator = runner.label_evaluator

    def state_model(self, state_id: str) -> ElectricalModel:
        return self._evaluator.state_model(state_id)

    def native_outputs(self) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        return native_outputs_of(self.ctx, self.native)

    def settle_no_der(self, s: int, o: ScenarioOutcome) -> tuple[NetworkState, ElectricalModel]:
        raise RuntimeError("a QSTS output is never settled without DER: its state is the live one")


class QstsOPF:
    """The snapshot OPF labels of one QSTS runner's outputs."""

    def __init__(self, runner: QstsRunner, config: GenerationConfig) -> None:
        plan, seed = runner.plan, config.settings.seed
        net, k = runner.net, runner.k

        def cost_rng(sid: int) -> np.random.Generator:
            r, j = plan.split_output_index(split_scenario_id(sid)[2])
            return trajectory_input_rng(seed, net, k, r, plan.source_row(r, j), "opf_costs")

        # shortcut: _LabelSide duck-types the attributes OPFLabeller reads; a Protocol if it grows
        side = cast(VariantRunner, _LabelSide(runner))
        self.labeller = OPFLabeller(side, config, cost_rng=cost_rng)

    def label(self, output: QstsOutput) -> OPFRow:
        """The OPF row of ``output``, called right after the runner yielded it (the label context
        still holds its frozen solve)."""
        o = output.outcome
        if output.state is None and self.labeller.reason is None:
            costs = self.labeller.costs_of(o.scenario_id)
            message = f"live state unknown: {o.message}"
            return OPFRow(o.scenario_id, NO_PF_LABEL, "C", message, costs=costs)
        row = self.labeller.label(o)
        if row.status == NO_PF_LABEL and row.message is None:  # keep the PF's own reason
            row = replace(row, message=o.message)
        return row

    def tables(self, rows: Sequence[OPFRow]) -> dict[str, pa.Table]:
        """The ``opf/`` tables of ``rows`` (:meth:`OPFLabeller.tables`)."""
        return self.labeller.tables(rows)
