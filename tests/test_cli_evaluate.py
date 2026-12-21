"""``gridfm_datakit_distr evaluate``: predictions in the layout of the label tables, scored
against a dataset; the label tables themselves score without error."""

from __future__ import annotations

import copy
import errno
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.evaluation import (
    OPFDispatch,
    OPFScenarioSpec,
    aggregate_opf,
    aggregate_pf,
    evaluate_opf_scenario,
    evaluate_pf_scenario,
    evaluate_predictions,
    make_splits,
    write_splits,
)
from gridfm_datakit_distr.evaluation import metrics as metrics_module
from gridfm_datakit_distr.evaluation import runner as runner_module
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import CONFIG, catalog

# PV and wind on some variants, none on others: seed 2 gives PV, wind and DG together on t/feeder
# and variants of t/reg without any unit (fixed_feasible OPF labels without opf_der rows)
EVAL_CONFIG: dict[str, Any] = {
    **copy.deepcopy(CONFIG),
    "pv": {"penetration": {"distribution": "choice", "values": [0.0, 1.0]}},
    "wind": {"penetration": {"distribution": "choice", "values": [0.0, 1.0]}},
    "dg": {},
    "settings": {"seed": 2, "chunk_size": 2, "num_processes": 1},
}


def generated(root: Path, config: dict[str, Any]) -> Path:
    cfg = GenerationConfig.model_validate(config)
    generate(cfg, root / "out", catalog=catalog(root), root=root)
    return root / "out"


@pytest.fixture(scope="module")
def pf_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return generated(tmp_path_factory.mktemp("eval_pf"), EVAL_CONFIG)


@pytest.fixture(scope="module")
def opf_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("casadi")
    return generated(tmp_path_factory.mktemp("eval_opf"), {**EVAL_CONFIG, "opf": {}})


def cli(*args: str | Path) -> Any:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    return CliRunner().invoke(app, ["evaluate", *map(str, args)])


def scored(*args: str | Path) -> dict[str, Any]:
    """The JSON report of ``evaluate ... --json`` (exit 0, nothing else on stdout)."""
    result = cli(*args, "--json")
    assert result.exit_code == 0, result.output
    out: dict[str, Any] = json.loads(result.stdout)
    return out


def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Equal metrics, NaN included."""
    return json.dumps(a) == json.dumps(b)


def node_results(root: Path) -> pa.Table:
    return pq.read_table(root / "scenarios" / "node_results")


def opf_der(root: Path) -> pa.Table:
    return pq.read_table(root / "opf" / "opf_der")


def write(table: pa.Table, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def labelled_ids(root: Path, task: str) -> list[int]:
    from gridfm_datakit_distr.opf.support import LABEL_STATUSES

    if task == "pf":
        meta = pq.read_table(root / "scenarios" / "scenario_meta").to_pylist()
        return sorted(r["scenario_id"] for r in meta if r["pf_status"] == "converged")
    meta = pq.read_table(root / "opf" / "opf_meta").to_pylist()
    return sorted(r["scenario_id"] for r in meta if r["opf_status"] in LABEL_STATUSES)


def copied(root: Path, name: str, tmp_path: Path) -> Path:
    """A temporary copy of the dataset ``root`` under ``tmp_path``, its stored labels free to
    mutate (the original keeps serving as predictions)."""
    out = tmp_path / name
    shutil.copytree(root, out)
    return out


def drop_label_rows(root: Path, table: str, sid: int, everything: bool) -> None:
    """Remove scenario ``sid``'s rows from the part of ``table`` that holds them in the copied
    dataset ``root``: all of them, or just one (a corrupted block)."""
    for part in sorted((root / table).glob("*.parquet")):
        t = pq.read_table(part)
        mine = np.flatnonzero(np.asarray(t["scenario_id"].to_numpy()) == sid)
        if mine.size == 0:
            continue
        drop = mine if everything else mine[:1]
        pq.write_table(t.take(np.delete(np.arange(t.num_rows), drop)), part)
        return
    raise AssertionError(f"no part of {table} holds scenario {sid}")


ERRORS = ("customer_vm_pu", "customer_v_complex_pu", "all_vm_pu", "all_v_complex_pu",
          "neutral_vm_pu", "neutral_v_complex_pu", "vuf")  # fmt: skip


# ----------------------------------------------------------------------------------- power flow


def test_the_pf_labels_score_themselves(pf_root: Path) -> None:
    """``scenarios/node_results`` as predictions: no error, and every violation detected (the
    fixture has scenarios with and without a voltage violation)."""
    report = scored(pf_root, pf_root / "scenarios" / "node_results")
    assert (report["task"], report["split"]) == ("pf", None)
    assert report["n_scenarios"] == len(labelled_ids(pf_root, "pf"))
    assert report["voltage_limits_pu"] == [0.94, 1.10]
    m = report["metrics"]
    for name in ERRORS:
        assert m[name]["count"] > 0, name
        assert m[name]["mae"] == m[name]["max"] == 0.0, name
    assert all(s["max"] == 0.0 for s in m["phase_vm_pu"].values())
    v = m["voltage_violations"]
    assert min(v["tp"], v["tn"]) > 0
    assert v["fp"] == v["fn"] == 0
    assert v["precision"] == v["recall"] == v["f1"] == 1.0
    assert m["any_violations"]["f1"] == 1.0


def test_perturbed_voltages_score_as_the_api_does(
    pf_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Voltages 2 % high, as float32 parts with rows shuffled, node_idx int64 and an extra column:
    the errors of ``evaluate_pf_scenario`` at each scenario's state model, read in several
    batches."""
    nodes = node_results(pf_root)
    rng = np.random.default_rng(0)
    order = rng.permutation(nodes.num_rows)
    v_re = (1.02 * nodes["v_re"].to_numpy()).astype(np.float32)
    v_im = (1.02 * nodes["v_im"].to_numpy()).astype(np.float32)
    table = pa.table({
        "extra": pa.array(np.arange(nodes.num_rows)),
        "scenario_id": nodes["scenario_id"],
        "node_idx": nodes["node_idx"].cast(pa.int64()),
        "v_re": pa.array(v_re), "v_im": pa.array(v_im),
    }).take(order)  # fmt: skip
    half = table.num_rows // 2
    write(table.slice(0, half), tmp_path / "pred" / "part-0.parquet")
    write(table.slice(half), tmp_path / "pred" / "part-1.parquet")
    (tmp_path / "pred" / "README.txt").write_text("not a part")
    report = scored(pf_root, tmp_path / "pred")

    reader = DatasetReader(pf_root)
    predicted = {}
    for row in pa.table({"s": nodes["scenario_id"], "n": nodes["node_idx"], "re": v_re,
                         "im": v_im}).to_pylist():  # fmt: skip
        predicted.setdefault(row["s"], {})[row["n"]] = complex(row["re"], row["im"])
    evaluations = []
    for sc in reader.scenarios(labelled_ids(pf_root, "pf")):
        v = np.array([predicted[sc.scenario_id][n] for n in range(len(predicted[sc.scenario_id]))])
        model = reader.state_model(sc)
        evaluations.append(evaluate_pf_scenario(sc, v, 0.94, 1.10, model_at_state=model))
    expected = aggregate_pf(evaluations).to_dict()
    assert same(report["metrics"], expected)
    m = report["metrics"]
    assert 0.01 < m["all_vm_pu"]["mae"] < 0.03  # 2 % of voltages near 1 pu
    assert m["all_vm_pu"]["mae"] == pytest.approx(m["all_v_complex_pu"]["mae"], rel=1e-6)
    monkeypatch.setattr(runner_module, "BATCH_SIZE", 3)
    batched = evaluate_predictions(pf_root, tmp_path / "pred")
    assert same(batched.metrics.to_dict(), expected)


def test_a_split_selects_the_scenarios(pf_root: Path, tmp_path: Path) -> None:
    """``--splits`` and ``--split``: the scenarios of the split, other predictions ignored; a
    selected scenario without predictions is refused; ``--split`` alone is that split of the
    ``in_distribution`` splits."""
    table = make_splits(pf_root)
    path = write_splits(table, tmp_path / "splits.parquet")
    test = table.filter(pc.equal(table["split"], "test"))["scenario_id"].to_pylist()
    assert 0 < len(test) < table.num_rows
    nodes_dir = pf_root / "scenarios" / "node_results"
    report = scored(pf_root, nodes_dir, "--splits", path, "--split", "test")
    assert (report["split"], report["n_scenarios"]) == ("test", len(test))
    assert same(scored(pf_root, nodes_dir, "--split", "test")["metrics"], report["metrics"])
    assert scored(pf_root, nodes_dir, "--splits", path)["n_scenarios"] == table.num_rows
    assert evaluate_predictions(pf_root, nodes_dir, splits=table, split="test").n_scenarios == len(
        test
    )

    nodes = node_results(pf_root)
    only_test = nodes.filter(pc.is_in(nodes["scenario_id"], pa.array(test, pa.int64())))
    pred = write(only_test, tmp_path / "test.parquet")
    assert scored(pf_root, pred, "--splits", path, "--split", "test")["n_scenarios"] == len(test)
    assert scored(pf_root, pred)["n_scenarios"] == len(test)  # no split: the scenarios predicted
    result = cli(pf_root, pred, "--splits", path, "--split", "train")
    assert result.exit_code == 2
    assert "no predictions for scenarios" in result.output
    one_short = only_test.filter(pc.not_equal(only_test["scenario_id"], test[0]))
    result = cli(pf_root, write(one_short, tmp_path / "short.parquet"), "--split", "test")
    assert result.exit_code == 2
    assert f"no predictions for scenarios [{test[0]}]" in result.output
    result = cli(pf_root, pred, "--split", "holdout")
    assert result.exit_code == 2
    assert "split must be one of" in result.output

    # a test scenario also in train: refused, the split asked for holding it or not
    row = table.filter(pc.equal(table["scenario_id"], test[0]))
    train = row.set_column(4, table.schema.field("split"), pa.array(["train"]))
    twice = write(pa.concat_tables([table, train]), tmp_path / "twice.parquet")
    for split in ("train", "val", "test"):
        result = cli(pf_root, nodes_dir, "--splits", twice, "--split", split)
        assert result.exit_code == 2
        assert "more than one split" in result.output


def noisy_parts(root: Path, out: Path) -> Path:
    """The PF labels with a noise of about 1 V, one voltage of them NaN: the rows of every scenario
    scattered over three parts."""
    nodes = node_results(root)
    rng = np.random.default_rng(4)
    noise = rng.standard_normal((2, nodes.num_rows))
    v_re = nodes["v_re"].to_numpy() + noise[0]
    v_re[nodes.num_rows // 2] = np.nan
    table = nodes.select(["scenario_id", "node_idx"])
    table = table.append_column("v_re", pa.array(v_re))
    table = table.append_column("v_im", pa.array(nodes["v_im"].to_numpy() + noise[1]))
    for i, part in enumerate(np.array_split(rng.permutation(nodes.num_rows), 3)):
        write(table.take(part), out / f"part-{i}.parquet")
    return out


def test_the_batches_and_the_memory_kept_do_not_change_the_metrics(
    pf_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scattered rows, scored over every scenario and over a split: the same numbers for any
    ``BATCH_SIZE``, and those of the API, the errors in memory or in temporary files (by their
    definition in ``test_evaluation_pf.py``)."""
    pred = noisy_parts(pf_root, tmp_path / "pred")
    rows = pq.read_table(pred).sort_by([("scenario_id", "ascending"), ("node_idx", "ascending")])
    table = make_splits(pf_root)
    reader = DatasetReader(pf_root)
    files = []
    temporary_file = tempfile.TemporaryFile
    monkeypatch.setattr(
        tempfile, "TemporaryFile", lambda **kw: files.append(temporary_file(**kw)) or files[-1]
    )
    for split in (None, "train", "test"):
        ids = labelled_ids(pf_root, "pf")
        if split is not None:
            ids = sorted(table.filter(pc.equal(table["split"], split))["scenario_id"].to_pylist())
        evaluations = []
        for sc in reader.scenarios(ids):
            mine = rows.filter(pc.equal(rows["scenario_id"], sc.scenario_id))
            v = mine["v_re"].to_numpy() + 1j * mine["v_im"].to_numpy()
            model = reader.state_model(sc)
            evaluations.append(evaluate_pf_scenario(sc, v, 0.94, 1.10, model_at_state=model))
        in_memory = aggregate_pf(evaluations).to_dict()
        assert not files
        assert in_memory["customer_v_complex_pu"]["count"] > 16
        for block in (16, metrics_module.BLOCK):
            with monkeypatch.context() as m:
                m.setattr(metrics_module, "BLOCK", block)
                expected = aggregate_pf(evaluations).to_dict()
                for batch_size in (1, 3, 256):
                    m.setattr(runner_module, "BATCH_SIZE", batch_size)
                    found = evaluate_predictions(pf_root, pred, split=split)
                    assert found.n_scenarios == len(ids)
                    assert same(found.metrics.to_dict(), expected)
            assert bool(files) == (block == 16)
            assert all(f.closed for f in files)
            files.clear()
            for name in (*ERRORS, "a", "b", "c"):
                s, t = (d["phase_vm_pu"][name] if name in "abc" else d[name]
                        for d in (expected, in_memory))  # fmt: skip
                assert [repr(s[k]) for k in ("count", "p99", "max")] == [
                    repr(t[k]) for k in ("count", "p99", "max")
                ]
                assert [s["mae"], s["rmse"]] == pytest.approx(
                    [t["mae"], t["rmse"]], rel=1e-13, nan_ok=True
                )


def test_the_errors_are_released_once_pooled(
    pf_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At most two scenarios' errors exist at any time: the one pooled and the next one."""
    errors: list[weakref.ref[np.ndarray]] = []
    alive = []

    def evaluate(*args: Any, **kwargs: Any) -> Any:
        e = evaluate_pf_scenario(*args, **kwargs)
        errors.append(weakref.ref(e.all_vm))
        alive.append(sum(ref() is not None for ref in errors))
        return e

    monkeypatch.setattr(runner_module, "evaluate_pf_scenario", evaluate)
    result = evaluate_predictions(pf_root, pf_root / "scenarios" / "node_results")
    assert result.n_scenarios == len(errors) > 10
    assert max(alive) <= 2


def test_the_rows_are_read_a_batch_at_a_time(
    pf_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No table holds the rows of more than ``BATCH_SIZE`` scenarios, the ids included; the ids are
    not read through the dataset, whose scanner queues the batches it reads ahead."""
    labels = pf_root / "scenarios" / "node_results"
    nodes = node_results(pf_root)
    rows = runner_module._predictions(labels, runner_module.PREDICTION_COLUMNS["pf"])
    read = []

    class Recorded:
        files = rows.files

        def to_table(self, **kwargs: Any) -> pa.Table:
            table = rows.to_table(**kwargs)
            read.append(table.num_rows)
            return table

    monkeypatch.setattr(runner_module, "_predictions", lambda *args: Recorded())
    monkeypatch.setattr(runner_module, "BATCH_SIZE", 3)
    evaluate_predictions(pf_root, labels)
    per_scenario = nodes.group_by("scenario_id").aggregate([("node_idx", "count")])
    assert sum(read) == nodes.num_rows
    assert max(read) <= 3 * pc.max(per_scenario["node_idx_count"]).as_py()


def test_a_batch_reads_the_row_groups_of_its_scenarios_alone(tmp_path: Path) -> None:
    """Predictions sorted by scenario, 100 scenarios per part: a batch of the second part's skips
    the others by their statistics."""
    columns = runner_module.PREDICTION_COLUMNS["pf"]
    for i in range(3):
        part = {"scenario_id": np.arange(100 * i, 100 * (i + 1)), "node_idx": np.zeros(100, int),
                "v_re": np.ones(100), "v_im": np.ones(100)}  # fmt: skip
        write(pa.table(part), tmp_path / f"part-{i}.parquet")
    rows = runner_module._predictions(tmp_path, columns)
    filters = []

    class Recorded:
        def to_table(self, filter: Any) -> pa.Table:
            filters.append(filter)
            return rows.to_table(filter=filter)

    batch = runner_module._batch(Recorded(), list(range(100, 200)), columns, tmp_path)
    assert sorted(batch.spans) == list(range(100, 200))
    assert [len(f.split_by_row_group(filters[0])) for f in rows.get_fragments()] == [0, 1, 0]


def test_the_ids_of_every_part_are_checked(pf_root: Path, tmp_path: Path) -> None:
    """A null ``scenario_id`` in the last part is refused, a split selecting other rows or not; a
    null voltage only if its scenario is scored; a row given again in another part, and scenarios
    without rows, are named."""
    nodes = node_results(pf_root).select(["scenario_id", "node_idx", "v_re", "v_im"])
    table = make_splits(pf_root)
    test = sorted(table.filter(pc.equal(table["split"], "test"))["scenario_id"].to_pylist())
    train = sorted(table.filter(pc.equal(table["split"], "train"))["scenario_id"].to_pylist())
    schema = pa.schema([f.with_nullable(True) for f in nodes.schema])
    nodes = nodes.cast(schema)

    def parts(name: str, extra: dict[str, Any]) -> Path:
        write(nodes, tmp_path / name / "part-0.parquet")
        write(pa.Table.from_pylist([extra], schema), tmp_path / name / "part-1.parquet")
        return tmp_path / name

    row = nodes.filter(pc.equal(nodes["scenario_id"], train[0])).slice(0, 1).to_pylist()[0]
    null_id = parts("null_id", {**row, "scenario_id": None})
    for split in (None, "test"):
        with pytest.raises(ValueError, match=r"null values in scenario_id$"):
            evaluate_predictions(pf_root, null_id, split=split)
    for name, extra, message in (
        ("null_v", {**row, "v_re": None}, "null values in v_re$"),
        ("twice", row, rf"duplicate rows for \(scenario_id, node_idx\) \[\({train[0]}, 0\)\]"),
    ):
        path = parts(name, extra)
        assert evaluate_predictions(pf_root, path, split="test").n_scenarios == len(test)
        with pytest.raises(ValueError, match=message):
            evaluate_predictions(pf_root, path, split="train")
    short = nodes.filter(pc.invert(pc.is_in(nodes["scenario_id"], pa.array(train[:2], pa.int64()))))
    path = write(short, tmp_path / "short.parquet")
    message = rf"no predictions for scenarios \[{train[0]}, {train[1]}\] \(2 of {len(train)}\)"
    with pytest.raises(ValueError, match=message):
        evaluate_predictions(pf_root, path, split="train")


def test_a_corrupted_stored_pf_label_is_refused(pf_root: Path, tmp_path: Path) -> None:
    """A converged scenario whose ``scenarios/node_results`` rows are corrupted or missing in a
    copy of the dataset is refused, not scored: the original labels, unmodified, are the
    predictions, so the failure comes from the stored label alone."""
    sid = labelled_ids(pf_root, "pf")[0]
    for everything in (False, True):
        root = copied(pf_root, f"pf_{everything}", tmp_path)
        drop_label_rows(root, "scenarios/node_results", sid, everything)
        with pytest.raises(ValueError, match=rf"scenarios/node_results: scenario {sid}"):
            evaluate_predictions(root, pf_root / "scenarios" / "node_results")


def test_json_and_out(pf_root: Path, tmp_path: Path) -> None:
    """``--json`` prints the report alone; ``--out`` writes it (the same JSON) and the text
    summary names the file."""
    nodes_dir = pf_root / "scenarios" / "node_results"
    out = tmp_path / "deep" / "metrics.json"
    result = cli(pf_root, nodes_dir, "--out", out)
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith(f"pf: {len(labelled_ids(pf_root, 'pf'))} scenarios of ")
    assert "  voltage_violations: tp " in result.stdout
    assert "  phase_vm_pu.a: count " in result.stdout
    assert result.stdout.rstrip().endswith(f"metrics: {out}")
    written = out.read_text()
    assert written.startswith("{\n ")  # indented
    result = cli(pf_root, nodes_dir, "--json", "--out", tmp_path / "again.json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == json.loads(written)
    assert (tmp_path / "again.json").read_text() == written


def bad_input(root: Path, tmp: Path) -> dict[str, tuple[list[Any], str]]:
    """Invocations refused with exit 2, and a part of their message."""
    nodes = node_results(root)
    sid = int(nodes["scenario_id"][0].as_py())
    first = nodes.filter(pc.equal(nodes["scenario_id"], sid))
    rest = nodes.filter(pc.not_equal(nodes["scenario_id"], sid))
    no_v_im = write(nodes.drop_columns(["v_im"]), tmp / "no_v_im.parquet")
    float_idx = nodes.set_column(1, "node_idx", nodes["node_idx"].cast(pa.float64()))
    int32_sid = first.set_column(0, "scenario_id", first["scenario_id"].cast(pa.int32()))
    null_v = nodes.set_column(
        2, "v_re", pa.array([None, *nodes["v_re"].to_pylist()[1:]], pa.float64())
    )
    unknown = (
        first.slice(0, 1)
        .set_column(1, "node_idx", pa.array([first.num_rows], pa.int32()))
        .cast(nodes.schema)
    )
    stranger = max(nodes["scenario_id"].to_pylist()) + 1  # no scenario of the dataset
    (tmp / "empty").mkdir()
    return {
        "no dataset": ([tmp / "nowhere", no_v_im], "is not a dataset"),
        "no predictions": ([root, tmp / "nowhere.parquet"], "no predictions at"),
        "no parts": ([root, tmp / "empty"], "no predictions at"),
        "task": ([root, no_v_im, "--task", "dc"], "task must be 'pf' or 'opf'"),
        "no splits": ([root, no_v_im, "--splits", tmp / "nowhere.parquet"], "no split table"),
        "column": ([root, no_v_im], "no column 'v_im'"),
        "float index": ([root, write(float_idx, tmp / "f.parquet")], "column 'node_idx' is double"),
        "int32 id": ([root, write(int32_sid, tmp / "i.parquet")], "column 'scenario_id' is int32"),
        "null": ([root, write(null_v, tmp / "null.parquet")], "null values in v_re"),
        "duplicate": (
            [root, write(pa.concat_tables([nodes, first.slice(0, 1)]), tmp / "dup.parquet")],
            f"duplicate rows for (scenario_id, node_idx) [({sid}, 0)]",
        ),
        "missing node": (
            [root, write(pa.concat_tables([rest, first.slice(1)]), tmp / "miss.parquet")],
            f"scenario {sid}: no prediction for node_idx [0]",
        ),
        "unknown node": (
            [root, write(pa.concat_tables([nodes, unknown]), tmp / "unknown.parquet")],
            f"scenario {sid}: unknown node_idx [{first.num_rows}]",
        ),
        "unknown scenario": (
            [
                root,
                write(
                    first.set_column(
                        0, "scenario_id", pa.array([stranger] * first.num_rows, pa.int64())
                    ),
                    tmp / "u.parquet",
                ),
            ],
            f"no pf label for scenarios [{stranger}]",
        ),
        "no OPF labels": (
            [root, write(opf_like(nodes), tmp / "opf.parquet"), "--task", "opf"],
            "no OPF labels (no opf/opf_meta)",
        ),
        "split table": (
            [root, root / "scenarios" / "node_results", "--splits", no_v_im],
            "does not match its schema",
        ),
    }


def opf_like(nodes: pa.Table) -> pa.Table:
    return pa.table({
        "scenario_id": nodes["scenario_id"], "element_idx": nodes["node_idx"],
        "p_w": nodes["v_re"], "q_var": nodes["v_im"],
    })  # fmt: skip


def test_invalid_inputs_exit_2(pf_root: Path, tmp_path: Path) -> None:
    cases = bad_input(pf_root, tmp_path)
    for case, (args, message) in cases.items():
        result = cli(*args)
        assert result.exit_code == 2, (case, result.output)
        assert message in result.output, (case, result.output)
        assert "Traceback" not in result.output, case


@pytest.mark.parametrize("code", ["ENOSPC", "EDQUOT", "EFBIG"])
def test_no_space_for_the_temporary_files_exits_1(
    code: str, pf_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk that fills up during the run: a short message that names the cause, the folder and
    ``TMPDIR``, no report, the file of ``--out`` as it was and no temporary file left."""
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    number = getattr(errno, code, None)
    if number is None:
        pytest.skip(f"this platform has no errno.{code}")
    # before Click 8.2 the runner puts stderr in stdout unless told not to; later it has no option
    mixes = "mix_stderr" in inspect.signature(CliRunner).parameters
    runner = CliRunner(mix_stderr=False) if mixes else CliRunner()
    files = []
    temporary_file = tempfile.TemporaryFile

    class Filling:
        """A temporary file that takes 200 bytes."""

        def __init__(self, **kwargs: Any) -> None:
            self.file = temporary_file(**kwargs)
            files.append(self)

        def write(self, data: bytes) -> int:
            if self.file.tell() + len(data) > 200:
                raise OSError(number, os.strerror(number))
            return self.file.write(data)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.file, name)

    folder = tmp_path / "temporary"
    folder.mkdir()
    out = tmp_path / "metrics.json"
    out.write_text("an earlier report")
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    monkeypatch.setattr(tempfile, "TemporaryFile", Filling)
    monkeypatch.setattr(metrics_module, "BLOCK", 16)
    labels = pf_root / "scenarios" / "node_results"
    result = runner.invoke(
        app, ["evaluate", str(pf_root), str(labels), "--json", "--out", str(out)]
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # handled: no traceback
    assert result.stdout == ""
    assert result.stderr.startswith("error: ")
    assert len(result.stderr.splitlines()) <= 2
    for part in (os.strerror(number), str(folder), "TMPDIR"):
        assert part in result.stderr
    assert out.read_text() == "an earlier report"
    assert files
    assert all(f.file.closed for f in files)
    assert list(folder.iterdir()) == []


def test_another_error_is_not_put_down_to_the_temporary_files(
    pf_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.EIO, os.strerror(errno.EIO), "part-0.parquet")

    monkeypatch.setattr(runner_module, "_batch", unreadable)
    result = cli(pf_root, pf_root / "scenarios" / "node_results")
    assert isinstance(result.exception, OSError)
    assert result.exception.errno == errno.EIO
    assert "TMPDIR" not in result.output


def test_the_runner_imports_no_engine_or_casadi(pf_root: Path) -> None:
    """The evaluation runs on the stored tables: importing OpenDSS or CasADi would fail."""
    code = (
        "import sys\n"
        "for name in ('casadi', 'opendssdirect', 'dss'):\n"
        "    sys.modules[name] = None  # an import of it raises\n"
        "from pathlib import Path\n"
        "from gridfm_datakit_distr.evaluation import evaluate_predictions\n"
        "root = Path(sys.argv[1])\n"
        "r = evaluate_predictions(root, root / sys.argv[2], sys.argv[3])\n"
        "assert r.n_scenarios > 0, r\n"
        "bad = [m for m in sys.modules if m.startswith('gridfm_datakit_distr.engine')]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(pf_root), "scenarios/node_results", "pf"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr


# ------------------------------------------------------------------------------------------ OPF


def test_the_opf_labels_score_themselves(opf_root: Path) -> None:
    """``opf/opf_der`` as predictions: every scenario with units feasible at the label's
    dispatch and objective; the fixture's scenarios mix PV, wind and DG units."""
    reader = DatasetReader(opf_root)
    labelled = labelled_ids(opf_root, "opf")
    with_units = sorted(set(opf_der(opf_root)["scenario_id"].to_pylist()))
    assert 0 < len(with_units) < len(labelled)
    specs = OPFScenarioSpec.from_dataset(reader, with_units)
    assert any(s.pv_names and s.wind_names and s.dg_names for s in specs.values())
    report = scored(opf_root, opf_root / "opf" / "opf_der", "--task", "opf")
    assert (report["task"], report["n_scenarios"]) == ("opf", len(with_units))
    m = report["metrics"]
    assert m["convergence_rate"] == m["feasibility_rate"] == 1.0
    for name in ("p_max_w", "q_max_var"):
        assert m[name]["max"] == 0.0, name
    assert max(abs(m["objective_gap_rel"]["min"]), abs(m["objective_gap_rel"]["max"])) < 1e-6
    assert m["voltage_excess_pu"]["max"] <= 1e-6


def test_scenarios_without_units_are_scored_when_selected(opf_root: Path, tmp_path: Path) -> None:
    """A labelled scenario without PV, wind or DG units has no rows: a split selects it and it is
    scored at its stored set-points (feasible, no dispatch error), also from an empty file."""
    labelled = labelled_ids(opf_root, "opf")
    with_units = set(opf_der(opf_root)["scenario_id"].to_pylist())
    without = [s for s in labelled if s not in with_units]
    assert without
    splits = write_splits(make_splits(opf_root, task="opf"), tmp_path / "opf_splits.parquet")
    report = scored(opf_root, opf_root / "opf" / "opf_der", "--task", "opf", "--splits", splits)
    assert report["n_scenarios"] == len(labelled)
    assert report["metrics"]["feasibility_rate"] == 1.0
    table = make_splits(opf_root, task="opf")
    only = table.filter(pc.is_in(table["scenario_id"], pa.array(without, pa.int64())))
    empty = write(opf_der(opf_root).slice(0, 0), tmp_path / "empty.parquet")
    result = evaluate_predictions(opf_root, empty, "opf", splits=only)
    assert result.n_scenarios == len(without)
    m = result.metrics.to_dict()
    assert m["feasibility_rate"] == 1.0
    assert m["p_mae_w"]["max"] == m["q_max_var"]["max"] == 0.0
    result = cli(opf_root, empty, "--task", "opf")  # nothing predicted, nothing selected
    assert result.exit_code == 2
    assert "no scenario to evaluate" in result.output


def test_the_opf_units_are_looked_up_a_batch_at_a_time(
    opf_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scenarios that need rows (those with units) are found ``BATCH_SIZE`` scenarios at a time:
    the same metrics, and the same refusal of a selected one without rows."""
    der = opf_der(opf_root)
    with_units = sorted(set(der["scenario_id"].to_pylist()))
    splits = make_splits(opf_root, task="opf")
    assert len(with_units) < splits.num_rows
    labels = opf_root / "opf" / "opf_der"
    expected = evaluate_predictions(opf_root, labels, "opf", splits=splits)
    last = with_units[-1]
    short = write(der.filter(pc.not_equal(der["scenario_id"], last)), tmp_path / "short.parquet")
    asked = []
    rows = DatasetReader.rows

    def recorded(self: DatasetReader, table: str, ids: Any, *args: Any) -> pa.Table:
        asked.append(len(ids))
        return rows(self, table, ids, *args)

    monkeypatch.setattr(DatasetReader, "rows", recorded)
    for batch_size in (1, 2, 3):
        monkeypatch.setattr(runner_module, "BATCH_SIZE", batch_size)
        asked.clear()
        found = evaluate_predictions(opf_root, labels, "opf", splits=splits)
        assert max(asked) == batch_size
        assert same(found.to_dict(), expected.to_dict())
        message = rf"no predictions for scenarios \[{last}\] \(1 of {len(with_units)}\)"
        with pytest.raises(ValueError, match=message):
            evaluate_predictions(opf_root, short, "opf", splits=splits)


def dispatch(
    spec: OPFScenarioSpec, element: dict[str, int], units: dict[int, tuple[float, float]]
) -> OPFDispatch:
    """The dispatch of ``units`` (element_idx -> p, q) in the spec's order."""

    def values(names: tuple[str, ...]) -> np.ndarray:
        return np.array([units[element[n]] for n in names], dtype=np.float64).reshape(-1, 2)

    pv, wind, dg = values(spec.pv_names), values(spec.wind_names), values(spec.dg_names)
    return OPFDispatch(
        pv_p_w=pv[:, 0], pv_q_var=pv[:, 1], dg_p_w=dg[:, 0], dg_q_var=dg[:, 1],
        wind_p_w=wind[:, 0], wind_q_var=wind[:, 1],
    )  # fmt: skip


def test_a_perturbed_dispatch_scores_as_the_api_does(
    opf_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each unit moved by an amount of its own element_idx (a swap of PV, wind and DG would show)
    and then beyond its ratings: the metrics of ``evaluate_opf_scenario`` on the dispatch in the
    spec's order, read in several batches; infeasible beyond the ratings."""
    monkeypatch.setattr(runner_module, "BATCH_SIZE", 3)
    der = opf_der(opf_root)
    reader = DatasetReader(opf_root)
    ids = sorted(set(der["scenario_id"].to_pylist()))
    specs = OPFScenarioSpec.from_dataset(reader, ids)
    for scale, shift in ((1.0, 10.0), (3.0, 0.0)):
        idx = der["element_idx"].to_numpy()
        p = scale * der["p_w"].to_numpy().astype(np.float64) + shift * idx
        q = der["q_var"].to_numpy().astype(np.float64) - shift * idx
        pred = write(
            pa.table({"scenario_id": der["scenario_id"], "element_idx": der["element_idx"],
                      "p_w": p, "q_var": q}).take(np.arange(der.num_rows)[::-1]),
            tmp_path / f"pred_{scale}.parquet",
        )  # fmt: skip
        units: dict[int, dict[int, tuple[float, float]]] = {}
        for s, i, a, b in zip(der["scenario_id"].to_pylist(), idx.tolist(), p, q, strict=True):
            units.setdefault(s, {})[i] = (a, b)
        evaluations = []
        for sc in reader.scenarios(ids):
            spec, model = specs[sc.scenario_id], reader.state_model(sc)
            element = {e.name: e.idx for e in model.elements}
            d = dispatch(spec, element, units[sc.scenario_id])
            evaluations.append(evaluate_opf_scenario(sc, spec, d, model_at_state=model))
        expected = aggregate_opf(evaluations).to_dict()
        report = scored(opf_root, pred, "--task", "opf")
        assert same(report["metrics"], expected), scale
        if shift:
            assert report["metrics"]["p_mae_w"]["min"] > 0
        else:
            assert report["metrics"]["feasibility_rate"] < 1.0
            assert report["metrics"]["control_bound_excess_pu"]["max"] > 0


def test_invalid_dispatches_exit_2(opf_root: Path, tmp_path: Path) -> None:
    der = opf_der(opf_root)
    sid = int(der["scenario_id"][0].as_py())
    mine = der.filter(pc.equal(der["scenario_id"], sid))
    rest = der.filter(pc.not_equal(der["scenario_id"], sid))
    idx = sorted(mine["element_idx"].to_pylist())
    load = next(i for i in range(max(idx) + 2) if i not in idx)  # an element that is no unit
    unknown = (
        mine.slice(0, 1).set_column(1, "element_idx", pa.array([load], pa.int32())).cast(der.schema)
    )
    first = int(mine["element_idx"][0].as_py())
    cases = {
        "missing unit": (pa.concat_tables([rest, mine.slice(1)]),
                         f"scenario {sid}: no prediction for element_idx [{first}]"),
        "unknown unit": (pa.concat_tables([der, unknown]),
                         f"scenario {sid}: unknown element_idx [{load}]"),
        "duplicate": (pa.concat_tables([der, mine.slice(0, 1)]),
                      f"duplicate rows for (scenario_id, element_idx) [({sid}, {first})]"),
        "missing scenario": (rest, f"no predictions for scenarios [{sid}]"),
    }  # fmt: skip
    splits = write_splits(make_splits(opf_root, task="opf"), tmp_path / "splits.parquet")
    for case, (table, message) in cases.items():
        pred = write(table, tmp_path / f"{case}.parquet")
        args = ["--splits", splits] if case == "missing scenario" else []
        result = cli(opf_root, pred, "--task", "opf", *args)
        assert result.exit_code == 2, (case, result.output)
        assert message in result.output, (case, result.output)


def test_a_corrupted_stored_opf_label_is_refused(opf_root: Path, tmp_path: Path) -> None:
    """A verified OPF label whose ``opf/opf_node_results`` rows are corrupted or entirely
    missing in a copy of the dataset is refused, not silently scored: the original
    ``opf/opf_der``, unmodified, are the predictions, so the failure comes from the stored
    label alone. The scenario picked has units."""
    sid = int(opf_der(opf_root)["scenario_id"][0].as_py())
    for everything in (False, True):
        root = copied(opf_root, f"opf_{everything}", tmp_path)
        drop_label_rows(root, "opf/opf_node_results", sid, everything)
        with pytest.raises(ValueError, match=rf"opf/opf_node_results: scenario {sid}"):
            evaluate_predictions(root, opf_root / "opf" / "opf_der", "opf")
        result = cli(root, opf_root / "opf" / "opf_der", "--task", "opf")
        assert result.exit_code == 2, result.output
        assert "opf/opf_node_results" in result.output
        assert f"scenario {sid}" in result.output


def test_the_opf_runner_imports_no_engine_or_casadi(opf_root: Path) -> None:
    code = (
        "import sys\n"
        "for name in ('casadi', 'opendssdirect', 'dss'):\n"
        "    sys.modules[name] = None  # an import of it raises\n"
        "from pathlib import Path\n"
        "from gridfm_datakit_distr.evaluation import evaluate_predictions\n"
        "root = Path(sys.argv[1])\n"
        "r = evaluate_predictions(root, root / 'opf' / 'opf_der', 'opf')\n"
        "assert r.metrics.feasibility_rate == 1.0, r\n"
        "bad = [m for m in sys.modules if m.startswith('gridfm_datakit_distr.engine')]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run([sys.executable, "-c", code, str(opf_root)], capture_output=True,
                          text=True, check=False)  # fmt: skip
    assert done.returncode == 0, done.stderr
