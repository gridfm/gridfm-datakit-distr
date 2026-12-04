"""gridfm-datakit's layout of the positive-sequence view of one network.

``views/posseq_export`` hands over the view one batch of solved scenarios at a time, with its
variant's static arrays (:class:`~gridfm_datakit_distr.views.posseq.VariantStatic`). datakit's
tables repeat the static columns in every scenario and carry the branch flows; they are composed
here for a whole batch at once, the flows from the voltages and the branch admittances with
datakit's formula (``S = V conj(Y V)`` on ``BASE_MVA``).

datakit's ``save.py`` (commit 1b974c0) writes ``<raw>/<table>.parquet/scenario_partition=<k>/``
Hive partitions with ``scenario`` inserted as the first column (0 .. n - 1, contiguous: graphkit
asserts it), ``k = scenario // 200``, and ``<raw>/n_scenarios.txt``; zstd, no dictionary, floats
``BYTE_STREAM_SPLIT``. Scenarios are numbered in the order they are added (``scenario_id``
order), one partition at a time, so memory stays bounded.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from gridfm_datakit_distr.io import datakit_columns as datakit
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.views.posseq import (
    ANGLE_LIMIT_DEG,
    BASE_MVA,
    SolvedBatch,
    VariantStatic,
)


def _wrap_deg(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Angles in [-180, 180) degrees, as datakit."""
    return np.asarray((a + 180.0) % 360.0 - 180.0, dtype=np.float64)


def compose_batch(
    static: VariantStatic, batch: SolvedBatch, scenario: NDArray[np.int64]
) -> dict[str, pa.Table]:
    """datakit's four tables (``bus``, ``branch``, ``gen``, ``y_bus``) of the scenarios of
    ``batch``, numbered ``scenario`` (one per scenario); empty if the batch is."""
    s = batch.scenario_id.size
    if s == 0:
        return {}
    n, m = static.n_buses, static.from_bus.size
    states = [static.states[sid] for sid in batch.state_id]
    sid = batch.scenario_id

    def per_bus(k: int) -> dict[str, NDArray[np.int64]]:
        """``scenario``, ``load_scenario_idx`` of ``k`` rows per scenario."""
        return {
            datakit.SCENARIO_COLUMN: np.repeat(scenario, k),
            "load_scenario_idx": np.repeat(sid, k),
        }

    def stack(name: str) -> NDArray[np.float64]:
        return np.concatenate([getattr(state, name) for state in states])

    vm = np.abs(batch.v)
    va = _wrap_deg(np.degrees(np.angle(batch.v)))
    pg, qg = np.zeros((s, n)), np.zeros((s, n))
    pg[:, 0], qg[:, 0] = batch.slack_va.real / 1e6, batch.slack_va.imag / 1e6
    types = np.zeros((n, 3), dtype=np.int8)  # PQ, PV, REF: the source is the reference
    types[1:, 0], types[0, 2] = 1, 1
    bus = {
        **per_bus(n),
        "bus": np.tile(np.arange(n, dtype=np.int64), s),
        "Pd": (batch.demand_va.real / 1e6).ravel(),
        "Qd": (batch.demand_va.imag / 1e6).ravel(),
        "Pg": pg.ravel(),
        "Qg": qg.ravel(),
        "Vm": vm.ravel(),
        "Va": va.ravel(),
        "PQ": np.tile(types[:, 0], s),
        "PV": np.tile(types[:, 1], s),
        "REF": np.tile(types[:, 2], s),
        "vn_kv": np.tile(static.v_ll_kv, s),
        "min_vm_pu": np.tile(static.min_vm_pu, s),
        "max_vm_pu": np.tile(static.max_vm_pu, s),
        "GS": stack("gs"),
        "BS": stack("bs"),
        "x_scenario_id": np.repeat(sid, n),
        "x_truth_Vm": np.abs(batch.truth).ravel(),
        "x_truth_Va": _wrap_deg(np.degrees(np.angle(batch.truth))).ravel(),
        "x_der_p_mw": batch.der_p_mw.ravel(),
        "x_der_q_mvar": batch.der_q_mvar.ravel(),
        "x_der_p_avail_mw": batch.der_p_avail_mw.ravel(),
    }
    # the flows of the stored Vm, Va (datakit's power balance reads them back)
    v = vm * np.exp(1j * np.radians(va))
    f, t = static.from_bus, static.to_bus
    yff, yft, ytf, ytt = (np.stack([state.y[k] for state in states]) for k in range(4))
    sf = v[:, f] * np.conj(yff * v[:, f] + yft * v[:, t]) * BASE_MVA
    st = v[:, t] * np.conj(ytt * v[:, t] + ytf * v[:, f]) * BASE_MVA
    branch = {
        **per_bus(m),
        "idx": np.tile(np.arange(m, dtype=np.int64), s),
        "from_bus": np.tile(f, s),
        "to_bus": np.tile(t, s),
        "pf": sf.real.ravel(),
        "qf": sf.imag.ravel(),
        "pt": st.real.ravel(),
        "qt": st.imag.ravel(),
        "r": stack("r"),
        "x": stack("x"),
        "b": stack("b"),
        "tap": stack("tap"),
        "shift": np.zeros(s * m),
        "ang_min": np.full(s * m, -ANGLE_LIMIT_DEG),
        "ang_max": np.full(s * m, ANGLE_LIMIT_DEG),
        "rate_a": np.tile(static.rate_mva, s),
        "br_status": np.ones(s * m, dtype=np.int8),
        "x_scenario_id": np.repeat(sid, m),
        "x_vector_shift_deg": np.tile(static.phi_deg, s),
    }
    for name, y in (("Yff", yff), ("Yft", yft), ("Ytf", ytf), ("Ytt", ytt)):
        branch[f"{name}_r"], branch[f"{name}_i"] = y.real.ravel(), y.imag.ravel()
    gen = {
        **per_bus(1),
        "idx": np.zeros(s, dtype=np.int64),
        "bus": np.zeros(s, dtype=np.int64),
        "p_mw": pg[:, 0],
        "q_mvar": qg[:, 0],
        "min_p_mw": np.full(s, -static.s_base_mva),
        "max_p_mw": np.full(s, static.s_base_mva),
        "min_q_mvar": np.full(s, -static.s_base_mva),
        "max_q_mvar": np.full(s, static.s_base_mva),
        "cp0_eur": np.zeros(s),
        "cp1_eur_per_mw": np.zeros(s),
        "cp2_eur_per_mw2": np.zeros(s),
        "in_service": np.ones(s, dtype=np.int8),
        "is_slack_gen": np.ones(s, dtype=np.int8),
        "x_scenario_id": sid,
    }
    nnz = np.array([state.ybus_row.size for state in states], dtype=np.int64)
    y_bus = {
        datakit.SCENARIO_COLUMN: np.repeat(scenario, nnz),
        "load_scenario_idx": np.repeat(sid, nnz),
        "index1": stack("ybus_row"),
        "index2": stack("ybus_col"),
        "G": stack("ybus_g"),
        "B": stack("ybus_b"),
        "x_scenario_id": np.repeat(sid, nnz),
    }
    key = pa.field(datakit.SCENARIO_COLUMN, pa.int64(), nullable=False)
    return {
        kind: pa.table(data, schema=pa.schema([key, *schema.DATAKIT_TABLES[kind]]))
        for kind, data in (("bus", bus), ("branch", branch), ("gen", gen), ("y_bus", y_bus))
    }


class PartitionWriter:
    """Writes datakit's partitions under ``raw_dir`` from batches added in ``scenario_id`` order
    (across chunks and variants): scenarios numbered 0 .. n - 1, every partition but the last
    full. Clears ``raw_dir`` first: an export without scenarios leaves none of an earlier one."""

    def __init__(self, raw_dir: Path) -> None:
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        self.raw_dir = raw_dir
        self.count = 0
        """Scenarios added."""
        self._last = -1
        self._buffer: dict[str, list[pa.Table]] = {kind: [] for kind in datakit.FILES}

    def add(self, static: VariantStatic, batch: SolvedBatch) -> None:
        sids = batch.scenario_id
        if sids.size and (sids[0] <= self._last or np.any(np.diff(sids) <= 0)):
            raise ValueError(f"{static.variant_id}: scenarios out of order")
        size = datakit.N_SCENARIO_PER_PARTITION
        start = 0
        while start < sids.size:
            stop = min(sids.size, start + size - self.count % size)  # up to the partition's end
            scenario = np.arange(self.count, self.count + stop - start, dtype=np.int64)
            for kind, table in compose_batch(static, batch.slice(start, stop), scenario).items():
                self._buffer[kind].append(table)
            self.count += stop - start
            self._last = int(sids[stop - 1])
            if self.count % size == 0:
                self._flush()
            start = stop

    def close(self) -> int:
        """Write the last partition and ``n_scenarios.txt``; returns the number of scenarios."""
        self._flush()
        if self.count:
            (self.raw_dir / "n_scenarios.txt").write_text(str(self.count), encoding="utf-8")
        return self.count

    def _flush(self) -> None:
        if not self._buffer["bus"]:
            return
        partition = (self.count - 1) // datakit.N_SCENARIO_PER_PARTITION
        for kind, tables in self._buffer.items():
            data = pa.concat_tables(tables)
            floats = [f.name for f in data.schema if pa.types.is_floating(f.type)]
            directory = (
                self.raw_dir / datakit.FILES[kind] / f"{datakit.PARTITION_COLUMN}={partition}"
            )
            directory.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                data, directory / "part-0.parquet", compression="zstd", use_dictionary=False,
                column_encoding=dict.fromkeys(floats, "BYTE_STREAM_SPLIT"),
            )  # fmt: skip
            tables.clear()
