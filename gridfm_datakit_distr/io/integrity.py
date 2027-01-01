"""The states a dataset lacks: those its scenarios name and its state tables do not hold, which
``merge`` refuses and a resume of ``generate`` runs again (``solve.executor``)."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from gridfm_datakit_distr.io.model_parquet import ELEMENTS, YPRIM_STATE
from gridfm_datakit_distr.io.reader import read_table, read_table_or_none, stored_columns
from gridfm_datakit_distr.io.writer import part_key, read_states
from gridfm_datakit_distr.model.ids import split_scenario_id


def missing_states(root: Path, parts: dict[str, list[str]]) -> dict[str, list[str]]:
    """Per variant (its :func:`part_key`) that lacks states, those missing: the states named in
    ``scenarios/scenario_meta`` or ``opf/opf_meta.opf_state_id`` (a class-C OPF's) that
    ``states/states`` does not hold, of any variant; for a variant of ``parts`` without any, the
    states of ``states/states`` whose tap-dependent Yprims ``states/yprim_state`` does not hold,
    unless its ``variants/elements`` part, which tells them, is missing (``io.reader.missing_parts``
    names it). The states are compared, not the parts: a run can stop with one table merged per
    variant and the other not. ``parts``: variant -> the part keys of its chunks, as
    ``solve.executor.plan_units``."""
    stored = read_table_or_none(root / "states" / "states", columns=["state_id"])
    held = pa.array([], pa.string()) if stored is None else pc.unique(stored["state_id"])
    meta = read_table_or_none(root / "scenarios" / "scenario_meta", ["scenario_id", "state_id"])
    named = [(meta, "state_id")]
    opf = root / "opf" / "opf_meta"
    if "opf_state_id" in stored_columns(opf):  # schema 2.3.0; read that column alone
        named.append((read_table(opf, columns=["scenario_id", "opf_state_id"]), "opf_state_id"))
    lost: dict[str, set[str]] = {}
    for table, column in named:
        if table is None:
            continue
        ids = table[column]
        rows = table.filter(pc.and_(pc.is_valid(ids), pc.invert(pc.is_in(ids, value_set=held))))
        for r in rows.select(["scenario_id", column]).to_pylist():
            i, k, _ = split_scenario_id(r["scenario_id"])
            lost.setdefault(part_key(i, k), set()).add(r[column])
    found = {key: [f"states/states of state {s}" for s in sorted(lost[key])] for key in lost}
    for key, chunks in parts.items():
        path = root / ELEMENTS / f"part-{key}.parquet"
        if key in found or not path.is_file():
            continue
        dependent = pq.read_table(
            path,
            columns=["name", "element_class", "enabled"],
            filters=[("is_pd", "=", True), ("is_tap_dependent", "=", True)],
        ).to_pylist()
        columns = ["state_id", "capacitor_states"]
        states = read_states(root, "states/states", columns=columns, key=key) if dependent else None
        if states is None:
            continue
        yprims = read_states(root, YPRIM_STATE, columns=["state_id"], key=key)
        have = set() if yprims is None else set(pc.unique(yprims["state_id"]).to_pylist())
        enabled = {e["name"].lower(): e["element_class"] for e in dependent if e["enabled"]}
        # a transformer always has entries, as with_state_yprims assumes
        if yprims is not None and "transformer" not in enabled.values():
            have |= _zero_states(root, key, chunks, states, enabled.keys())
        missing = [
            f"{YPRIM_STATE} of state {s}" for s in states["state_id"].to_pylist() if s not in have
        ]
        if missing:
            found[key] = missing
    return found


def _zero_states(
    root: Path, key: str, chunks: list[str], states: pa.Table, enabled: Collection[str]
) -> set[str]:
    """The ``states`` of variant ``key`` that can have no rows in ``states/yprim_state``, which
    stores non-zero entries only, when its ``enabled`` tap-dependent elements are capacitors alone:

    - those with every capacitor open;
    - those whose part is there: a closed capacitor can be of 0 kvar, which no table tells. It is
      the part of a chunk with a scenario in the state, or the one merged per variant if that of
      ``states/states`` has the state. Rows lost from such a part go unnoticed."""
    zero = {
        r["state_id"]
        for r in states.to_pylist()
        if not any(
            f"capacitor.{name}" in enabled and any(steps)
            for name, steps in json.loads(r["capacitor_states"]).items()
        )
    }
    sources = [("states/states", key), *(("scenarios/scenario_meta", c) for c in chunks)]
    for table, part in sources:
        name = f"part-{part}.parquet"
        if not (root / YPRIM_STATE / name).is_file():
            continue  # no yprim part for this source: its states are not excused
        source_part = root / table / name
        if source_part.is_file():
            zero.update(pq.read_table(source_part, columns=["state_id"])["state_id"].to_pylist())
        else:
            # the two state tables lie differently (one consolidated, the other still in chunk
            # parts): read the source as it lies, so the mismatch does not crash the check
            found = read_states(root, table, columns=["state_id"], key=part)
            if found is not None:
                zero.update(str(s) for s in found["state_id"].to_pylist())
    return zero
