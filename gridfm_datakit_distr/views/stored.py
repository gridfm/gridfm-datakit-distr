"""The stored truth of a variant, read back for the views computed after generation.

The positive-sequence view is built from a dataset, not during generation, so everything it needs
comes from the stored tables:

- :class:`PosSeqSettings`: the generation settings the view reads, from the manifest's config;
- :class:`StoredVariant`: the variant's model (rebuilt with ``io.model_parquet.from_tables``) and
  its extraction plan, the customers and DER units (PV, storage and dispatchable generators) in
  the order of ``scenarios/loads`` and ``scenarios/der``, the network's power base
  (``catalog/networks``, or the configured ``normalisation.s_base_va``), the solver tolerance of
  the generation, and the model at any network state of the variant;
- :class:`StoredScenario`: a converged scenario, with its voltages and the currents into the
  power-delivery elements recomputed as ``Yprim · V`` at its state, the extraction's own formula
 , so that they equal what the generation computed;
- :class:`VariantStore`: reads both for variant ``k`` of network ``i``, one chunk of scenarios at
  a time (memory stays bounded), in ``scenario_id`` order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.config.schema import GenerationConfig, Settings, VoltageLimits
from gridfm_datakit_distr.io.model_parquet import NODES, YPRIM_STATE
from gridfm_datakit_distr.io.reader import StatePlanCache, VariantTables, rows_by_key
from gridfm_datakit_distr.io.writer import parse_part_key, part_key, read_states
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.extraction import ExtractionPlan


@dataclass(frozen=True, slots=True)
class PosSeqSettings:
    """The generation settings the positive-sequence view reads."""

    vmin_pu: float
    vmax_pu: float
    """``networks.voltage_limits``, pu of each bus's nominal voltage."""
    s_base_va: float | None
    """``normalisation.s_base_va`` (VA); None for ``auto``: each network's own."""
    validation_tolerance: float
    """``settings.validation_tolerance``: OpenDSS ``Tolerance`` of the generation's solves."""

    @classmethod
    def from_manifest(cls, config: Mapping[str, Any]) -> PosSeqSettings:
        """From a manifest's resolved config (``manifest.config``); a key a dataset's version did
        not write takes today's default."""
        limits = config.get("networks", {}).get("voltage_limits", {})
        s_base = config.get("normalisation", {}).get("s_base_va", "auto")
        tolerance = config.get("settings", {}).get(
            "validation_tolerance", Settings.model_fields["validation_tolerance"].default
        )
        default = VoltageLimits()
        return cls(
            vmin_pu=float(limits.get("vmin_pu", default.vmin_pu)),
            vmax_pu=float(limits.get("vmax_pu", default.vmax_pu)),
            s_base_va=None if isinstance(s_base, str) else float(s_base),
            validation_tolerance=float(tolerance),
        )

    @classmethod
    def from_config(cls, config: GenerationConfig) -> PosSeqSettings:
        return cls.from_manifest(config.model_dump(mode="json"))


@dataclass(frozen=True, slots=True)
class StoredVariant:
    """What the positive-sequence view needs of a variant (in place of the generation's runner)."""

    variant_id: str
    model: ElectricalModel
    """The variant's model at one of its network states (topology, ratings and Yprims)."""
    plan: ExtractionPlan
    customer_elements: tuple[str, ...]
    """Load names, in the order of each scenario's ``scenarios/loads`` rows."""
    der_generators: tuple[str, ...]
    """DER generator names (PV, storage, then dispatchable generators), in the order of each
    scenario's ``scenarios/der`` rows; the ``der_*`` arrays of :class:`StoredScenario` follow
    it."""
    tolerance: float
    """OpenDSS ``Tolerance`` of the generation's solves."""
    s_base_va: float
    """Power base of the network (VA): the scale of the view's source limits and balance check."""
    state_model: Callable[[str], ElectricalModel]
    """The variant's model at a network state (tap-dependent Yprims of that state)."""


@dataclass(frozen=True, slots=True)
class StoredScenario:
    """A converged scenario of the full model, as stored (currents recomputed)."""

    scenario_id: int
    variant_id: str
    state_id: str
    v: NDArray[np.complex128]
    """Node voltages to ground (V), in the model's node order."""
    i_pd: NDArray[np.complex128]
    """Currents into the PD elements per local position (A): ``Yprim · V`` at the state."""
    load_p_w: NDArray[np.float64]
    load_q_var: NDArray[np.float64]
    der_p_w: NDArray[np.float64] | None
    der_q_var: NDArray[np.float64] | None
    der_p_avail_w: NDArray[np.float64] | None


class VariantStore:
    """The stored truth of variant ``k`` of network ``i`` in the dataset at ``root``."""

    def __init__(self, root: Path, i: int, k: int, settings: PosSeqSettings) -> None:
        self.root, self.i, self.k = root, i, k
        key = part_key(i, k)
        variants = pq.read_table(root / "variants/variants" / f"part-{key}.parquet")
        self.variant_id = str(variants.column("variant_id")[0].as_py())
        yprim_state = read_states(root, YPRIM_STATE, key=key)
        self.stored = VariantTables(root, key, self.variant_id, yprim_state)
        self.states = StatePlanCache(self.stored)
        """The model and plan at each network state met."""
        explicit = settings.s_base_va
        self.s_base_va = explicit if explicit is not None else self._catalog_s_base()
        """The configured base, else the network's (``catalog/networks``: equal for new datasets;
        older ones stored the auto base even with a configured one)."""
        self.tolerance = settings.validation_tolerance
        self._meta_parts = sorted((root / "scenarios/scenario_meta").glob(f"part-{key}-*.parquet"))

    def _catalog_s_base(self) -> float:
        networks = pq.read_table(self.root / "catalog" / "networks.parquet")
        row = networks.filter(pc.equal(networks["network_idx"], pa.scalar(self.i, pa.int32())))
        if row.num_rows != 1:
            raise ValueError(f"{self.root}: network {self.i} is not in catalog/networks")
        return float(row.column("s_base_va")[0].as_py())

    # ------------------------------------------------------------------------- the variant

    def at_state(self, state_id: str) -> tuple[ElectricalModel, ExtractionPlan]:
        """The model and the extraction plan at a network state (cached)."""
        return self.states.at_state(state_id)

    def first_state(self) -> str | None:
        """The state of the first converged scenario, None if no scenario converged."""
        for path in self._meta_parts:
            meta = pq.read_table(path, columns=["pf_status", "state_id"])
            done = meta.filter(pc.equal(meta["pf_status"], pa.scalar("converged")))
            if done.num_rows:
                return str(done.column("state_id")[0].as_py())
        return None

    def variant(self) -> StoredVariant:
        """The variant as the view needs it (raises if no scenario converged)."""
        state = self.first_state()
        if state is None:
            raise ValueError(f"{self.variant_id}: no converged scenario")
        model, plan = self.at_state(state)
        names = [e.name for e in model.elements]
        return StoredVariant(
            variant_id=self.variant_id,
            model=model,
            plan=plan,
            customer_elements=tuple(names[j] for j in self._order("scenarios/loads")),
            der_generators=tuple(names[j] for j in self._order("scenarios/der")),
            tolerance=self.tolerance,
            s_base_va=self.s_base_va,
            state_model=lambda sid: self.at_state(sid)[0],
        )

    def _order(self, table: str) -> list[int]:
        """Element indices of the first scenario with rows in ``table`` (every scenario of a
        variant has the same rows in the same order: its customers, its DER units)."""
        for meta in self._meta_parts:
            path = self.root / table / meta.name
            if not path.is_file():
                continue
            rows = pq.read_table(path, columns=["scenario_id", "element_idx"])
            if rows.num_rows:
                sids = rows.column("scenario_id").to_numpy()
                first = sids == sids[0]
                return [int(e) for e in rows.column("element_idx").to_numpy()[first]]
        return []

    # ------------------------------------------------------------------------ its scenarios

    def converged(self) -> Iterator[tuple[int, list[int]]]:
        """The ids of the converged scenarios of each chunk."""
        for meta_path in self._meta_parts:
            chunk = parse_part_key(meta_path)[2]
            meta = pq.read_table(meta_path, columns=["scenario_id", "pf_status"])
            done = meta.filter(pc.equal(meta["pf_status"], pa.scalar("converged")))
            yield chunk, [int(s) for s in done.column("scenario_id").to_numpy().tolist()]

    def chunks(self) -> Iterator[tuple[int, list[StoredScenario]]]:
        """The converged scenarios of each chunk, in ``scenario_id`` order."""
        for meta_path in self._meta_parts:
            chunk = parse_part_key(meta_path)[2]
            meta = pq.read_table(meta_path, columns=["scenario_id", "pf_status", "state_id"])
            done = meta.filter(pc.equal(meta["pf_status"], pa.scalar("converged")))
            if done.num_rows == 0:
                yield chunk, []
                continue
            yield chunk, list(self._scenarios(meta_path.name, done))

    def _scenarios(self, name: str, done: pa.Table) -> Iterator[StoredScenario]:
        results = pq.read_table(self.root / "scenarios/node_results" / name)
        results = results.sort_by([("scenario_id", "ascending"), ("node_idx", "ascending")])
        sids = done.column("scenario_id").to_numpy()
        states = [str(s) for s in done.column("state_id").to_pylist()]
        n_nodes = self.stored.tables[NODES].num_rows
        if results.num_rows != sids.size * n_nodes:
            raise ValueError(f"node_results/{name}: {results.num_rows} rows for {sids.size} "
                             f"converged scenarios of {n_nodes} nodes")  # fmt: skip
        stored = results.column("scenario_id").to_numpy().reshape(-1, n_nodes)[:, 0]
        if not np.array_equal(np.sort(sids), stored):
            raise ValueError(f"node_results/{name}: not the converged scenarios of the chunk")
        v_all = (results["v_re"].to_numpy() + 1j * results["v_im"].to_numpy()).reshape(-1, n_nodes)
        row_of = {int(s): r for r, s in enumerate(stored.tolist())}
        loads = _by_scenario(self.root / "scenarios/loads" / name, ["p_w", "q_var"])
        der = _by_scenario(self.root / "scenarios/der" / name, ["p_w", "q_var", "p_avail_w"])
        for sid, state in sorted(zip(sids.tolist(), states, strict=True)):
            v = v_all[row_of[int(sid)]]
            _, plan = self.at_state(state)
            p, q = loads.get(int(sid), (np.zeros(0), np.zeros(0)))
            d = der.get(int(sid))
            yield StoredScenario(
                scenario_id=int(sid),
                variant_id=self.variant_id,
                state_id=state,
                v=np.asarray(v, dtype=np.complex128),
                i_pd=plan.currents(v),
                load_p_w=p,
                load_q_var=q,
                der_p_w=None if d is None else d[0],
                der_q_var=None if d is None else d[1],
                der_p_avail_w=None if d is None else d[2],
            )


def _by_scenario(path: Path, columns: list[str]) -> dict[int, tuple[NDArray[np.float64], ...]]:
    """``columns`` of each scenario's rows of a part (float64), in the stored row order."""
    if not path.is_file():
        return {}
    table = pq.read_table(path, columns=["scenario_id", *columns])  # no rows: no DER unit
    return {
        int(sid): tuple(rows.column(c).to_numpy().astype(np.float64) for c in columns)
        for sid, rows in rows_by_key(table, "scenario_id").items()
    }
