"""The files of one QSTS trajectory: its output parts, its ``trajectories/paths`` row, its
``trajectories/events`` and ``trajectories/storage`` rows and, when missing, its variant's tables,
staged under unique names and published together.

A trajectory is the scheduling grain of a QSTS dataset: its parts are never run independently,
because each one continues the live control history of the previous one. One worker owns the live
and label contexts of the path (:class:`~gridfm_datakit_distr.solve.qsts.QstsRunner`) and streams
its outputs (:meth:`~gridfm_datakit_distr.solve.qsts.QstsRunner.iter_path`); at every output part
boundary it builds that part's tables and stages them (:meth:`DatasetWriter.stage_part`), so the
worker holds one part, the recent state models and the active input window, never the path. Once
the path has ended, its staged files are published (:func:`publish`); the caller then records all
its units in one manifest line (:meth:`Manifest.finish_many`). A failure removes the staged files.

The variant's own tables are shared by all its trajectories: any trajectory writes those that are
missing (equal contents, atomic renames; a run killed while publishing can leave some only), and
no trajectory's cleanup ever removes them, so a rerun of path 0 cannot delete what the other paths
need.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import pyarrow as pa

from gridfm_datakit_distr.extract.source import read_source
from gridfm_datakit_distr.io import schema
from gridfm_datakit_distr.io.manifest import Unit
from gridfm_datakit_distr.io.writer import VARIANT_PART_TABLES, DatasetWriter, part_key, publish
from gridfm_datakit_distr.model.seeds import trajectory_path_seed
from gridfm_datakit_distr.scenarios.drivers import CLIP_COUNTERS
from gridfm_datakit_distr.solve.qsts import PathLog, QstsOutput, QstsRunner
from gridfm_datakit_distr.solve.tables import chunk_tables, state_tables, variant_tables
from gridfm_datakit_distr.variants.generate import VariantResult

if TYPE_CHECKING:  # CasADi loads only with OPF labels
    from gridfm_datakit_distr.solve.opf_labeller import OPFRow
    from gridfm_datakit_distr.solve.qsts_opf import QstsOPF
    from gridfm_datakit_distr.solve.qsts_plan import WindowPlanner

INIT_METHOD = "compiled_state"
"""``trajectories/paths.init_method``: every path starts from the variant's compiled control state
with an empty control queue, then consumes its warm-up rows."""


@dataclass(slots=True)
class PathCounts:
    """The outcome counts of a path's outputs, accumulated part by part."""

    n_converged: int = 0
    n_failed: int = 0
    """Outputs that were reached but carry no PF label (diverged, label failure, verification)."""
    n_unreachable: int = 0
    first_failed_step: int | None = None
    """The first output step ``j`` without a PF label; None when every output has one."""

    def add(self, output: QstsOutput) -> None:
        if output.transition == "unreachable":
            self.n_unreachable += 1
        elif output.outcome.pf_status == "converged":
            self.n_converged += 1
            return
        else:
            self.n_failed += 1
        if self.first_failed_step is None:
            self.first_failed_step = output.point.j


def trajectory_of(runner: QstsRunner, units: Sequence[Unit]) -> int:
    """The trajectory ``r`` whose parts ``units`` are, in order; ``ValueError`` unless they are
    exactly its parts (a trajectory is never scheduled in subranges)."""
    plan = runner.plan
    r = units[0].first // plan.steps
    chunks = range(r * plan.parts_per_path, (r + 1) * plan.parts_per_path)
    expected = [(c, *plan.part_s_range(c)) for c in chunks]
    found = [(u.chunk, u.first, u.stop) for u in units]
    if found != expected:
        raise ValueError(f"units {found} are not the parts {expected} of trajectory {r}")
    return r


def write_trajectory(
    runner: QstsRunner,
    variant: VariantResult,
    units: Sequence[Unit],
    out: Path,
    opf: QstsOPF | None = None,
    *,
    planner: WindowPlanner | None = None,
) -> dict[str, float]:
    """Run the trajectory whose parts are ``units`` and publish its files (module docstring);
    raises on any failure, leaving none of its staged files. With ``opf``, each output gets its
    snapshot OPF row right after its frozen label solve, on the label context. With
    ``scenarios.plans``, plans and optionally replays each configured window once the baseline
    trajectory's parts are staged, publishing ``plans/*`` atomically with the trajectory. Returns
    the trajectory's timings (:data:`~gridfm_datakit_distr.io.manifest.TIMING_KEYS`)."""
    r = trajectory_of(runner, units)
    writer = DatasetWriter(out)
    i, k = units[0].network_idx, units[0].variant_idx
    plans_cfg = runner.scenarios.plans
    staged: list[tuple[Path, Path]] = []
    try:
        # each missing one: a run killed while publishing can leave some of them only
        own = part_key(i, k)
        missing = [n for n in VARIANT_PART_TABLES if not (out / n / f"part-{own}.parquet").exists()]
        if missing:
            source = read_source(runner.live.ctx, runner.model)
            for name, table in variant_tables(variant, source).items():
                if name in missing:
                    staged.append(writer.stage_part(name, own, table, schema.TABLES[name]))
        log, counts, write = PathLog(), PathCounts(), 0.0
        part: list[QstsOutput] = []
        rows: list[OPFRow] = []
        all_outputs: list[QstsOutput] = []
        runner.begin_unit()
        for output in runner.iter_path(r, log):
            counts.add(output)
            part.append(output)
            if plans_cfg is not None:
                all_outputs.append(planning_view(output))
            if opf is not None:  # before the next output: the label context still holds this one
                rows.append(opf.label(output))
            if output.point.offset + 1 == runner.plan.part_length(output.point.chunk):
                start = perf_counter()
                key = part_key(i, k, output.point.chunk)
                staged.extend(_stage_part(writer, runner, key, part))
                if opf is not None:
                    for name, table in opf.tables(rows).items():
                        staged.append(
                            writer.stage_part(name, key, table, schema.SCENARIO_TABLES[name])
                        )
                runner.begin_unit()  # the next part's states; the control history goes on
                part, rows = [], []
                write += perf_counter() - start
        start = perf_counter()
        key = part_key(i, k, units[0].chunk)
        for name, table in (("trajectories/paths", path_table(runner, r, log, counts)),
                            ("trajectories/events", events_table(runner, r, log)),
                            ("trajectories/storage", storage_table(runner, r, log))):  # fmt: skip
            staged.append(writer.stage_part(name, key, table, schema.TRAJECTORY_TABLES[name]))
        if plans_cfg is not None:
            assert opf is not None
            from gridfm_datakit_distr.solve.qsts_plan_run import stage_trajectory_plans

            staged.extend(
                stage_trajectory_plans(
                    writer, runner, opf, r, all_outputs, log, plans_cfg, i, k, planner=planner
                )
            )
        publish(staged)
        write += perf_counter() - start
    except BaseException:
        for source_path, _ in staged:
            with suppress(OSError):
                source_path.unlink(missing_ok=True)
        raise
    return {**runner.take_build_timings(), **log.timings, "write_s": write}


def planning_view(output: QstsOutput) -> QstsOutput:
    """``output`` as the windows of ``scenarios.plans`` read it, kept for the whole path: its
    inputs, state and status, without the live and label node voltages (V), which planning never
    reads and which would otherwise be held for every output of the path."""
    o = output.outcome
    return replace(output, live_v=None, outcome=replace(o, pf=replace(o.pf, v=None)))


def _stage_part(
    writer: DatasetWriter, runner: QstsRunner, key: str, part: Sequence[QstsOutput]
) -> Iterator[tuple[Path, Path]]:
    """Yield each staged file immediately so cleanup covers interrupted parts."""
    plan = runner.plan
    temporal = [
        {
            "trajectory_id": o.point.r,
            "step_idx": o.point.j,
            "elapsed_s": o.point.elapsed_s,
            "duration_s": plan.output_step_s,
            "transition_status": o.transition,
            "energy_source_j": None if o.energy_j is None else o.energy_j[0],
            "energy_losses_j": None if o.energy_j is None else o.energy_j[1],
        }
        for o in part
    ]
    for name, table in chunk_tables(runner, [o.outcome for o in part], temporal).items():
        yield writer.stage_part(name, key, table, schema.SCENARIO_TABLES[name])
    for name, table in state_tables(runner.new_states()).items():
        yield writer.stage_part(name, key, table, schema.TABLES[name])


def events_table(runner: QstsRunner, r: int, log: PathLog) -> pa.Table:
    """The ``trajectories/events`` rows of trajectory ``r`` once it has ended (none when nothing
    moved)."""
    path = {"network_id": runner.network_id, "variant_id": runner.variant_id, "trajectory_id": r}
    rows = [path | asdict(e) for e in log.events]
    return pa.Table.from_pylist(rows, schema=schema.TRAJECTORY_EVENTS)


def storage_table(runner: QstsRunner, r: int, log: PathLog) -> pa.Table:
    """The ``trajectories/storage`` rows of trajectory ``r`` once it has ended (none without
    storage units)."""
    path = {"network_id": runner.network_id, "variant_id": runner.variant_id, "trajectory_id": r}
    return pa.Table.from_pylist(
        [path | row for row in log.storage], schema=schema.TRAJECTORY_STORAGE
    )


def path_table(runner: QstsRunner, r: int, log: PathLog, counts: PathCounts) -> pa.Table:
    """The ``trajectories/paths`` row of trajectory ``r`` once it has ended."""
    plan = runner.plan
    drivers = log.drivers
    clipped = dict.fromkeys(CLIP_COUNTERS) if drivers is None else drivers.clipped
    row = {
        "network_id": runner.network_id,
        "variant_id": runner.variant_id,
        "trajectory_id": r,
        "start_index": plan.start_index(r),
        "warmup_steps": plan.warmup_steps,
        "steps": plan.steps,
        "input_step_s": plan.input_step_s,
        "output_step_s": plan.output_step_s,
        "control_step_s": plan.control_step_s,
        "calendar_origin": runner.scenarios.trajectories.calendar_origin,  # only when supplied
        "solar_day_of_year": None if drivers is None else drivers.solar_day,  # synthetic
        "source_digest": log.digest.hexdigest(),
        "mapping_digest": runner.mapping_digest(),
        "seed_fingerprint": trajectory_path_seed(runner.seed, runner.net, runner.k, r),
        "init_method": INIT_METHOD,
        "n_converged": counts.n_converged,
        "n_failed": counts.n_failed,
        "n_unreachable": counts.n_unreachable,
        "first_failed_step": counts.first_failed_step,
        "failure_reason": log.failure,
        "n_clipped_source_v": clipped["source_v_pu"],
        "n_clipped_source_u2": clipped["source_u2"],
        "n_clipped_cloudiness": clipped["cloudiness"],
        "n_clipped_wind": clipped["wind_capacity_factor"],
    }
    return pa.Table.from_pylist([row], schema=schema.TRAJECTORY_PATHS)
