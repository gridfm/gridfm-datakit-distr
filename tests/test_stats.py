"""Tests for the dataset statistics."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.stats.physics import (
    ALPHA,
    STORED_BINS,
    Histogram,
    physics,
    report_text,
    write_report,
)
from gridfm_datakit_distr.stats.plots import write_plots
from tests.circuits import VARIANT_FEEDER
from tests.test_executor import catalog, config


def test_histogram_quantiles() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(1.0, 0.03, 20_000)
    h = Histogram(0.0, 2.0, 4000)
    h.add(values[:7000])
    h.add(values[7000:])
    width = 2.0 / 4000
    for q in (0.01, 0.5, 0.99):
        assert abs(h.quantile(q) - np.quantile(values, q)) <= width
    # stored: STORED_BINS bins over the same range, then below and above
    stored = h.stored_counts()
    assert stored[:STORED_BINS] == np.histogram(values, STORED_BINS, (0.0, 2.0))[0].tolist()
    assert stored[STORED_BINS:] == [0, 0]
    assert (h.n, h.minimum, h.maximum) == (20_000, values.min(), values.max())
    assert h.total / h.n == pytest.approx(values.mean())
    h.add(np.array([-1.0, 3.0, np.nan]))  # outside the range: counted, not binned; NaN ignored
    assert h.counts[-2:].tolist() == [1, 1]
    assert h.quantile(0.0) == -1.0
    assert h.quantile(1.0) == 3.0
    assert Histogram(0.0, 1.0, 10).summary() == {"n": 0}


def test_histogram_add_takes_boundary_and_extreme_values() -> None:
    """A value just below ``hi`` rounds up to bin ``bins`` (outside the bincount's shape) and a
    huge one overflows the int64 cast: neither may raise, warn or corrupt the counts."""
    h = Histogram(0.0, 1.0, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a RuntimeWarning fails the test
        h.add(np.array([np.nextafter(1.0, 0.0), 0.5, 1e20, np.nan]))
    assert h.counts.tolist() == [0, 1, 1, 0, 1]  # the bins, then below and above
    assert h.n == 3  # the NaN is ignored


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("stats")
    out = root / "out"
    generate(config(), out, catalog=catalog(root), root=root)
    return out


@pytest.mark.parametrize("table", ["scenario_meta", "node_results"])
def test_stats_refuses_a_missing_part(dataset: Path, tmp_path: Path, table: str) -> None:
    import shutil

    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    out = shutil.copytree(dataset, tmp_path / "copy")
    lost = f"scenarios/{table}/part-00000-0000-00000.parquet"
    (out / lost).unlink()
    result = CliRunner().invoke(app, ["stats", str(out)])
    assert result.exit_code == 2, result.output
    assert lost in result.output
    assert not (out / "stats" / "stats.json").exists()


def test_physics_against_a_direct_computation(dataset: Path) -> None:
    stats = physics(dataset, 0.94, 1.10)
    assert set(stats) == {"t/feeder", "t/reg"}
    feeder = stats["t/feeder"]
    assert "neutral_v" in feeder.histograms  # the four-wire feeder has neutral nodes
    assert "neutral_v" not in stats["t/reg"].histograms
    # direct computation from the tables of t/feeder
    nodes = pq.read_table(dataset / "variants" / "nodes").to_pylist()
    results = pq.read_table(dataset / "scenarios" / "node_results")
    meta = pq.read_table(dataset / "scenarios" / "scenario_meta").to_pylist()
    variant_of = {m["scenario_id"]: m["variant_id"] for m in meta}
    vm, vuf, neutral = [], [], []
    by_scenario: dict[int, list[complex]] = {}
    for sid, v_re, v_im in zip(
        results.column("scenario_id").to_pylist(),
        results.column("v_re").to_pylist(),
        results.column("v_im").to_pylist(),
        strict=True,
    ):
        by_scenario.setdefault(sid, []).append(complex(v_re, v_im))
    for sid, v in by_scenario.items():
        vid = variant_of[sid]
        if not vid.startswith("t/feeder/"):
            continue
        mine = [n for n in nodes if n["variant_id"] == vid]
        phase: dict[str, dict[str, complex]] = {}
        neutral_of = {n["bus"]: v[n["node_idx"]] for n in mine if n["conductor"] == "n"}
        for n in mine:
            value = v[n["node_idx"]]
            base = n["kv_base_ln"] * 1e3
            if n["conductor"] in "abc":  # phase to its bus's neutral (to ground without one)
                vm.append(abs(value - neutral_of.get(n["bus"], 0.0)) / base)
                phase.setdefault(n["bus"], {})[n["conductor"]] = value
            elif n["conductor"] == "n":
                neutral.append(abs(value) / base)
        for p in phase.values():
            if len(p) == 3:
                v1 = p["a"] + ALPHA * p["b"] + ALPHA**2 * p["c"]
                v2 = p["a"] + ALPHA**2 * p["b"] + ALPHA * p["c"]
                vuf.append(abs(v2) / abs(v1))
    h = feeder.histograms
    assert h["vm_a"].n + h["vm_b"].n + h["vm_c"].n == len(vm)
    assert max(h["vm_a"].maximum, h["vm_b"].maximum, h["vm_c"].maximum) == pytest.approx(max(vm))
    assert (h["vuf"].n, h["vuf"].maximum) == (len(vuf), pytest.approx(max(vuf)))
    assert (h["neutral_v"].n, h["neutral_v"].maximum) == (len(neutral), pytest.approx(max(neutral)))
    assert 0 < h["vuf"].maximum < 0.1
    assert max(neutral) > 1e-3  # the neutral shift makes phase-to-ground and -to-neutral differ


def _one_network(root: Path, files: dict[str, str]) -> Path:
    """A dataset of one test circuit, two scenarios, no perturbation."""
    from gridfm_datakit_distr.config.schema import GenerationConfig
    from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
    from tests.circuits import write_circuit

    write_circuit(root / "src" / "net", files)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    cat = Catalog(
        sources={"src": source},
        networks={"t/net": Network(id="t/net", source="src", master="net/master.dss")},
    )
    cfg = GenerationConfig.model_validate({
        "dataset_name": "d", "networks": {"include": ["t/net"]},
        "variants": {"n_variants": 1, "phase_reallocation_fraction": 0.0},
        "pv": {"penetration": 0.0}, "scenarios": {"n_scenarios_per_variant": 2},
        "settings": {"seed": 3, "num_processes": 1},
    })  # fmt: skip
    out = root / "out"
    generate(cfg, out, catalog=cat, root=root)
    return out


def test_a_zone_grounded_by_convention_has_no_false_voltage_violations(tmp_path: Path) -> None:
    """Behind a delta-delta transformer the voltage to ground is a numerical convention: there the
    statistics take the phase-to-phase voltages over √3 times the nominal, as the OPF does."""
    from tests.circuits import DELTA_DELTA

    # a load between two phases unbalances the zone: its conventional ground drifts
    files = {"master.dss": DELTA_DELTA["master.dss"].replace(
        "Set VoltageBases",
        "New Load.xab bus1=x.1.2 phases=1 kV=0.48 kW=40 kvar=10 model=1\nSet VoltageBases",
    )}  # fmt: skip
    out = _one_network(tmp_path, files)
    nodes = pq.read_table(out / "variants" / "nodes").to_pylist()
    assert {n["bus"] for n in nodes if n["ground_by_convention"]} == {"x"}
    results = pq.read_table(out / "scenarios" / "node_results").to_pylist()
    v = {(r["scenario_id"], r["node_idx"]): complex(r["v_re"], r["v_im"]) for r in results}
    x = {n["conductor"]: n for n in nodes if n["bus"] == "x"}
    expected = []
    for sid in {r["scenario_id"] for r in results}:
        for p, q in (("a", "b"), ("b", "c"), ("c", "a")):
            vpq = v[sid, x[p]["node_idx"]] - v[sid, x[q]["node_idx"]]
            expected.append(abs(vpq) / (np.sqrt(3.0) * x[p]["kv_base_ln"] * 1e3))
    stats = physics(out, 0.9, 1.1)["t/net"]
    lowest = min(stats.histograms[f"vm_{c}"].minimum for c in "abc")
    assert lowest == pytest.approx(min(expected))  # the LV bus is the lowest
    assert stats.violations["voltage"] == 0


def test_an_ungrounded_zone_counts_its_violations_phase_to_phase(tmp_path: Path) -> None:
    """Behind a delta-delta transformer a cable with capacitance on phase a alone pulls the
    zone's common mode to a: b and c stand at √3 times their nominal to ground, the labels the
    histograms keep. The violations, the statistics' and the power-flow metrics', are read on
    the pairs the OPF bounds, phase to phase there: none."""
    from gridfm_datakit_distr.evaluation import evaluate_pf_scenario
    from gridfm_datakit_distr.io.reader import DatasetReader
    from tests.circuits import DELTA_DELTA_ASYMMETRIC

    out = _one_network(tmp_path, DELTA_DELTA_ASYMMETRIC)
    stats = physics(out, 0.9, 1.1)["t/net"]
    assert max(stats.histograms[f"vm_{c}"].maximum for c in "bc") > 1.7
    assert stats.histograms["vm_a"].minimum < 0.01
    assert stats.violations["voltage"] == 0
    reader = DatasetReader(out)
    ids = [r["scenario_id"] for r in reader.meta.to_pylist() if r["pf_status"] == "converged"]
    assert ids
    for sc in reader.scenarios(ids):
        assert sc.v is not None
        e = evaluate_pf_scenario(sc, sc.v, 0.9, 1.1, model_at_state=reader.state_model(sc))
        assert e.actual["voltage"] is False


def test_a_rated_neutral_alone_counts_its_overloads(tmp_path: Path) -> None:
    """Phase conductors without ``normamps``, a neutral of 1 A: the statistics count its
    overloads and keep its loading, as the power-flow metrics do; no thermal rate."""
    from gridfm_datakit_distr.evaluation.runner import evaluate_predictions
    from tests.circuits import FOUR_WIRE

    original = FOUR_WIRE["master.dss"]
    lines = (
        "New Line.l1 bus1=src.1.2.3 bus2=b1.1.2.3 phases=3 r1=0.4 x1=0.2 "
        "r0=0.7 x0=0.5 c1=0 c0=0 length=0.2 units=km\n"
        "New Line.n bus1=src.4 bus2=b1.4 phases=1 r1=0.6 x1=0.35 r0=0.6 "
        "x0=0.35 c1=0 c0=0 normamps=1 length=0.2 units=km\n"
    )
    circuit = (
        original[: original.index("New Linecode")]
        + lines
        + original[original.index("New Load.house") :]
    )
    out = _one_network(tmp_path, {"master.dss": circuit})
    evaluation = evaluate_predictions(out, out / "scenarios/node_results")
    summary = physics(out, *evaluation.voltage_limits_pu)["t/net"].summary()
    assert evaluation.metrics.neutral_violations.tp == evaluation.n_scenarios == 2
    assert summary["violation_rates"].get("neutral") == 1.0
    assert "thermal" not in summary["violation_rates"]
    assert "neutral_loading" in summary["distributions"]


def test_a_dead_bus_has_no_unbalance_factor(tmp_path: Path) -> None:
    """A three-phase bus at 0 V (here written into the stored voltages) has no positive
    sequence: no VUF, no division by zero."""
    out = _one_network(tmp_path, VARIANT_FEEDER)
    nodes = pq.read_table(out / "variants" / "nodes").to_pylist()
    bus = next(n["bus"] for n in nodes if n["conductor"] == "c")
    dead = {n["node_idx"] for n in nodes if n["bus"] == bus}
    for part in (out / "scenarios" / "node_results").glob("*.parquet"):
        table = pq.read_table(part)
        idx = np.isin(table.column("node_idx").to_numpy(), sorted(dead))
        for name in ("v_re", "v_im"):
            column = np.where(idx, 0.0, table.column(name).to_numpy())
            table = table.set_column(table.schema.get_field_index(name), name, pa.array(column))
        pq.write_table(table, part)
    stats = physics(out, 0.94, 1.10)["t/net"]
    buses = {n["bus"] for n in nodes if n["conductor"] == "a"}
    assert stats.histograms["vuf"].n == 2 * (len(buses) - 1)


def test_loadings_from_recomputed_currents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The statistics recompute, from the stored tables, the currents the generation's runner
    computes as Yprim · V at each scenario's state."""
    from gridfm_datakit_distr.model.extraction import build_plan
    from gridfm_datakit_distr.solve import executor

    computed: dict[int, Any] = {}
    chunk_tables = executor.chunk_tables

    def spy(runner: Any, outcomes: Any) -> Any:
        for o in outcomes:
            if o.pf_status == "converged":
                computed[o.scenario_id] = build_plan(runner.state_model(o.state_id)).currents(o.v)
        return chunk_tables(runner, outcomes)

    monkeypatch.setattr(executor, "chunk_tables", spy)
    stored = tmp_path / "stored"
    data = config()
    networks = catalog(tmp_path)
    # the feeder's four-wire linecode declares an ampacity; the regulated network declares none
    master = tmp_path / "src" / "feeder" / "master.dss"
    lc4 = "New Linecode.lc4 nphases=4 units=km"
    master.write_text(VARIANT_FEEDER["master.dss"].replace(lc4, f"{lc4} normamps=200"))
    generate(data, stored, catalog=networks, root=tmp_path)
    stats = physics(stored, 0.94, 1.10)
    assert stats["t/feeder"].histograms["line_loading"].n > 0
    assert stats["t/feeder"].histograms["neutral_loading"].n > 0
    assert "line_loading" not in stats["t/reg"].histograms  # no load against a default ampacity
    # the statistics' currents equal the generation's
    from gridfm_datakit_distr.stats import physics as module

    meta = pq.read_table(stored / "scenarios" / "scenario_meta").to_pylist()
    first = next(m for m in meta if m["pf_status"] == "converged")
    m = module._variant(stored, 0, 0)
    plan, _ = module._plan(m, first["state_id"])
    nodes = pq.read_table(stored / "scenarios" / "node_results").to_pylist()
    sid = first["scenario_id"]
    v = np.array([complex(r["v_re"], r["v_im"]) for r in nodes if r["scenario_id"] == sid])
    stored_i = computed[sid]
    recomputed = plan.currents(v)
    assert np.abs(recomputed - stored_i).max() <= 1e-6 * np.abs(stored_i).max()


def test_violations_and_report(dataset: Path) -> None:
    every = physics(dataset, 1.5, 2.0)  # every voltage is below the band
    assert all(s.violations["voltage"] == s.scenarios for s in every.values())
    stats = physics(dataset, 0.94, 1.10)
    path = write_report(dataset, stats, 0.94, 1.10)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["voltage_limits_pu"] == [0.94, 1.10]
    feeder = data["networks"]["t/feeder"]
    assert {"vuf", "neutral_v", "vm_a"} <= set(feeder["distributions"])
    # no line declares an ampacity: no neutral rate; the transformer's kVA gives a thermal one
    assert set(feeder["violation_rates"]) == {"voltage", "thermal"}
    assert "t/reg:" in report_text(stats)
    figures = {p.name for p in write_plots(dataset, stats)}
    assert {"voltage.png", "vuf.png", "neutral_voltage.png"} <= figures


def test_the_report_keeps_count_arrays_on_one_line(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``stats.json`` parses to what ``json.dumps(indent=1)`` gives, in a few lines: each list of
    numbers (the histograms' counts) on one line, not one line per bin."""
    from gridfm_datakit_distr.stats import physics as module

    stats = physics(dataset, 0.94, 1.10)
    text = write_report(tmp_path, stats, 0.94, 1.10).read_text(encoding="utf-8")
    monkeypatch.setattr(module, "_json", lambda data: json.dumps(data, indent=1))
    old = write_report(tmp_path, stats, 0.94, 1.10).read_text(encoding="utf-8")
    assert json.dumps(json.loads(text)) == json.dumps(json.loads(old))  # NaN-safe equality
    assert len(old.splitlines()) > 2_000  # one line per bin
    assert len(text.splitlines()) < 200
    assert '"voltage_limits_pu": [0.94,1.1],' in text


def test_the_report_stores_merged_counts_and_the_fine_quantiles(
    dataset: Path, tmp_path: Path
) -> None:
    """``stats.json`` holds each histogram in :data:`STORED_BINS` bins; its summaries are the
    in-memory histograms', whose quantiles come from the finer bins."""
    stats = physics(dataset, 0.94, 1.10)
    data = json.loads(write_report(tmp_path, stats, 0.94, 1.10).read_text(encoding="utf-8"))
    assert data["ranges"]["vm"] == [0.0, 2.0, STORED_BINS]
    for nid, s in stats.items():
        stored = data["networks"][nid]
        assert stored["histograms"]
        for name, h in s.histograms.items():
            counts = stored["histograms"][name]
            assert len(counts) == STORED_BINS + 2
            assert sum(counts) == h.n
            assert counts[-2:] == h.counts[-2:].tolist()
            assert stored["distributions"][name] == h.summary()


def test_the_transformer_loading_is_the_opfs(tmp_path: Path) -> None:
    """The statistics' transformer loading of a scenario is the per-phase loading the OPF bounds
    (:func:`~gridfm_datakit_distr.opf.support.transformer_loading`)."""
    from gridfm_datakit_distr.opf.support import transformer_loading
    from gridfm_datakit_distr.stats import physics as module

    stored = tmp_path / "stored"
    generate(config(), stored, catalog=catalog(tmp_path), root=tmp_path)
    meta = pq.read_table(stored / "scenarios" / "scenario_meta").to_pylist()
    nodes = pq.read_table(stored / "scenarios" / "node_results").to_pylist()
    seen = 0
    for i in (0, 1):
        m = module._variant(stored, i, 0)
        vid = m.states.stored.variant_id
        first = next(m for m in meta if m["variant_id"] == vid and m["pf_status"] == "converged")
        plan, layout = module._plan(m, first["state_id"])
        sid = first["scenario_id"]
        v = np.array([complex(r["v_re"], r["v_im"]) for r in nodes if r["scenario_id"] == sid])
        s = module.NetworkStats("t")
        model, _ = m.states.at_state(first["state_id"])
        xf = module._transformer_loadings(model, v[None, :], "current")
        module._loadings(s, layout, plan.currents(v)[None, :], xf)
        expected = [
            transformer_loading(e, v)
            for e in model.elements
            if e.element_class == "transformer" and e.rating_va
        ]
        if expected:
            seen += 1
            assert s.histograms["transformer_loading"].maximum == pytest.approx(max(expected))
    assert seen


def test_the_statistics_read_a_delta_transformer_on_its_coils(tmp_path: Path) -> None:
    """Delta-delta with a phase-to-phase load: the statistics' loading is the coils' one."""
    from types import SimpleNamespace

    from gridfm_datakit_distr.model.extraction import build_plan
    from gridfm_datakit_distr.networks.catalog import Network
    from gridfm_datakit_distr.networks.prepare import prepare_network
    from gridfm_datakit_distr.opf.support import transformer_loading
    from gridfm_datakit_distr.stats import physics as module
    from tests.circuits import DELTA_DELTA, write_circuit

    load = "New Load.x bus1=x.1.2.3 phases=3 conn=delta kV=0.48 kW=60 kvar=20 model=1"
    one = "New Load.x bus1=x.1.2 phases=1 kV=0.48 kW=60 kvar=0 model=1 vminpu=0.5"
    write_circuit(tmp_path / "src", {"master.dss": DELTA_DELTA["master.dss"].replace(load, one)})
    prepared = prepare_network(Network(id="t/dd", source="src", master="master.dss"), root=tmp_path)
    ctx, model = prepared.ctx, prepared.model
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    plan = build_plan(model)
    m = SimpleNamespace(
        conductor=np.array([n.conductor for n in model.nodes]),
        element_class=np.array([e.element_class for e in model.elements]),
        rating_a=np.array([e.rating_a or np.nan for e in model.elements]),
    )
    layout = module._rows(m, plan, model)  # type: ignore[arg-type]
    (dd,) = [e for e in model.elements if e.element_class == "transformer"]
    for mode in ("current", "power", "both"):
        stats = module.NetworkStats("t/dd")
        xf = module._transformer_loadings(model, v[None, :], mode)
        module._loadings(stats, layout, plan.currents(v)[None, :], xf)
        assert stats.histograms["transformer_loading"].maximum == pytest.approx(
            transformer_loading(dd, v, mode)
        )


# ---------------------------------------------------------------------- OPF summary

STATUS = ["Solve_Succeeded"] * 4 + ["fixed_feasible"] * 2 + ["no_free_variable"] * 2
STATUS += ["Infeasible_Problem_Detected"] * 2
OPF_ROWS = {  # per network, in scenario order
    "opf_status": STATUS,
    "opf_class": ["A", "A", "B", "B", "A", "A", "B", "B", "B", "B"],
    "verified": [True, True, True, False, True, True, None, None, None, None],
    "controls_hold": [True, False, True, None, True, True, None, None, None, None],
    "t_solve_s": [0.1, 0.2, 0.3, 0.4, 0.01, 0.01, None, None, 5.0, 5.0],
    # round-off at 6.4e-4 W; the unverified dispatch and the infeasible rows' iterates are no
    # label: not counted (a dataset of an earlier version stored them)
    "curtailment_w": [0.0, 1500.0, 6.4e-4, 2500.0, 0.0, 0.0, None, None, 9000.0, 3000.0],
    "n_vmin_active": [0, 1, 0, 0, 0, 0, None, None, None, None],
    "n_vmax_active": [2, 0, 1, 3, 0, 0, None, None, None, None],
    "n_rating_active": [0, 0, 0, 1, 0, 0, None, None, None, None],
}
OPF_SUMMARY = {
    "statuses": {
        "Infeasible_Problem_Detected": 2, "Solve_Succeeded": 4, "fixed_feasible": 2,
        "no_free_variable": 2,
    },
    "classes": {"A": 4, "B": 6},
    "verified": {"true": 5, "false": 1},
    "controls_hold": {"true": 4, "false": 1},
    "solve_ms": {"median": pytest.approx(250.0), "p95": pytest.approx(385.0)},
    "curtailment": {"n_scenarios": 1, "total_w": pytest.approx(1500.0), "max_w": 1500.0},
    "active_constraints": {"vmin": 1, "vmax": 2, "rating": 0},  # of the labels alone
}  # fmt: skip
OPF_LINE = (
    "Infeasible_Problem_Detected 2, Solve_Succeeded 4, fixed_feasible 2, no_free_variable 2; "
    "class A 4, B 6; verified 5 true, 1 false; controls_hold 4/5; active vmin 1, vmax 2, "
    "rating 0; curtailed 1 (1.5 kW total, 1.5 kW max); solve 250.0 ms median, 385.0 ms p95"
)


def opf_meta(dataset: Path) -> pa.Table:
    """``opf/opf_meta`` rows for the scenarios of ``dataset``: :data:`OPF_ROWS` per network."""
    from gridfm_datakit_distr.io import schema

    meta = pq.read_table(dataset / "scenarios" / "scenario_meta").to_pylist()
    rows = []
    for network_id in sorted({m["network_id"] for m in meta}):
        ids = sorted(m["scenario_id"] for m in meta if m["network_id"] == network_id)
        assert len(ids) == len(STATUS)
        for i, sid in enumerate(ids):
            rows.append({
                "scenario_id": sid, "cost_preset": "economic", "source_c1": 1.0,
                "source_c2": 0.0, **{k: v[i] for k, v in OPF_ROWS.items()},
            })  # fmt: skip
    return pa.Table.from_pylist(rows, schema=schema.OPF_META)


def with_opf(dataset: Path, out: Path, table: pa.Table) -> Path:
    """A copy of ``dataset`` with ``table`` as its ``opf/opf_meta``."""
    import shutil

    shutil.copytree(dataset, out)
    (out / "opf" / "opf_meta").mkdir(parents=True)
    pq.write_table(table, out / "opf" / "opf_meta" / "part-00000-0000.parquet")
    return out


def test_a_dataset_without_opf_labels_has_no_opf_summary(dataset: Path, tmp_path: Path) -> None:
    from collections import Counter

    from gridfm_datakit_distr.stats.compute import Summary, summary, summary_text

    assert summary(dataset).opf == {}
    s = Summary(
        name="d", schema_version="0.7.0", units=Counter(done=2),
        scenarios={"t/a": Counter(converged=3, not_converged=1)}, solve_ms={"t/a": (1.25, 2.5)},
        bytes_by_dir={"scenarios": 2_000_000, "variants": 500_000},
    )  # fmt: skip
    assert summary_text(s) == (  # the text of a dataset without OPF labels, as before them
        "dataset d (schema 0.7.0)\nunits: done 2\nscenarios: 4 (converged 3, not_converged 1)\n"
        "  t/a: converged 3, not_converged 1; solve 1.2 ms median, 2.5 ms p95\n"
        "size: 2.5 MB (scenarios 2.0, variants 0.5)\n"
    )
    out = tmp_path / "copy"
    import shutil

    shutil.copytree(dataset, out)
    path = write_report(out, physics(out, 0.94, 1.10), 0.94, 1.10)
    assert "opf" not in json.loads(path.read_text(encoding="utf-8"))


def test_the_opf_summary_of_a_synthetic_opf_meta(dataset: Path, tmp_path: Path) -> None:
    """Statuses, classes, verification, active bounds, curtailment and Ipopt's solve times per
    network, from ``opf/opf_meta`` alone: no CasADi in the process."""
    import subprocess
    import sys

    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app
    from gridfm_datakit_distr.stats.compute import summary, summary_text

    out = with_opf(dataset, tmp_path / "opf", opf_meta(dataset))
    s = summary(out)
    assert set(s.opf) == {"t/feeder", "t/reg"}
    assert all(o.to_dict() == OPF_SUMMARY for o in s.opf.values())
    text = summary_text(s)
    assert (
        "opf: 20 (Infeasible_Problem_Detected 4, Solve_Succeeded 8, fixed_feasible 4, "
        "no_free_variable 4)\n"
    ) in text
    assert f"  t/feeder: {OPF_LINE}\n" in text
    assert f"  t/reg: {OPF_LINE}\n" in text

    result = CliRunner().invoke(app, ["stats", str(out)])
    assert result.exit_code == 0, result.output
    assert f"  t/reg: {OPF_LINE}\n" in result.output
    report = json.loads((out / "stats" / "stats.json").read_text(encoding="utf-8"))
    assert report["opf"] == {"t/feeder": OPF_SUMMARY, "t/reg": OPF_SUMMARY}

    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from gridfm_datakit_distr.stats.compute import summary\n"
        "from gridfm_datakit_distr.stats.physics import write_report\n"
        "assert summary(Path(sys.argv[1])).opf\n"
        "print('casadi' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(out)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "False"


def test_an_empty_opf_summary_prints() -> None:
    from collections import Counter

    from gridfm_datakit_distr.stats.compute import OPFSummary, Summary, summary_text

    s = Summary(name="d", schema_version="1.0.0", units=Counter(), scenarios={})
    s.opf["t/a"] = OPFSummary()
    assert "active vmin 0, vmax 0, rating 0; curtailed 0" in summary_text(s)


def test_an_earlier_opf_meta_without_optional_columns(dataset: Path, tmp_path: Path) -> None:
    """A column an earlier dataset lacks counts as null."""
    from gridfm_datakit_distr.stats.compute import summary

    dropped = ["opf_class", "controls_hold", "n_vmax_active", "n_rating_active"]
    out = with_opf(dataset, tmp_path / "old", opf_meta(dataset).drop_columns(dropped))
    o = summary(out).opf["t/feeder"].to_dict()
    assert o["classes"] == {}
    assert o["controls_hold"] == {"true": 0, "false": 0}
    assert o["active_constraints"] == {"vmin": 1, "vmax": 0, "rating": 0}
    assert o["verified"] == OPF_SUMMARY["verified"]


def test_the_opf_summary_of_a_generated_dataset(tmp_path: Path) -> None:
    """``stats`` on a dataset with OPF labels: the summary counts ``opf/opf_meta``'s rows."""
    from collections import Counter

    pytest.importorskip("casadi")
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app
    from tests.circuits import opf_catalog
    from tests.test_opf_labels import config as opf_config

    out = tmp_path / "out"
    cfg = opf_config(**{"scenarios.n_scenarios_per_variant": 4})
    generate(cfg, out, catalog=opf_catalog(tmp_path), root=tmp_path)
    result = CliRunner().invoke(app, ["stats", str(out)])
    assert result.exit_code == 0, result.output
    rows = pq.read_table(out / "opf" / "opf_meta").to_pylist()
    meta = pq.read_table(out / "scenarios" / "scenario_meta").to_pylist()
    network_of = {m["scenario_id"]: m["network_id"] for m in meta}
    total = Counter(r["opf_status"] for r in rows)
    expected = ", ".join(f"{k} {v}" for k, v in sorted(total.items()))
    assert f"opf: {len(rows)} ({expected})\n" in result.output
    report = json.loads((out / "stats" / "stats.json").read_text(encoding="utf-8"))
    assert set(report["opf"]) == set(network_of.values()) == {"t/lv", "t/mvlv", "t/other"}
    for network_id, o in report["opf"].items():
        mine = [r for r in rows if network_of[r["scenario_id"]] == network_id]
        assert o["statuses"] == dict(sorted(Counter(r["opf_status"] for r in mine).items()))
        assert o["verified"]["true"] == sum(r["verified"] is True for r in mine)
    assert report["opf"]["t/other"]["statuses"] == {"not_supported": 4}
    for network_id, o in report["opf"].items():  # Ipopt's times, when it solved
        assert (o["solve_ms"] is None) == ("Solve_Succeeded" not in o["statuses"]), network_id
    assert any(o["solve_ms"] is not None for o in report["opf"].values())


def test_the_rated_elements_of_each_network(dataset: Path, tmp_path: Path) -> None:
    """Each network's rated lines and transformers, from ``variants/elements``, are those the OPF
    bounds on the models the reader rebuilds (no ampacity declared on these feeders: none of
    their lines is rated), in the summary's text and in ``stats.json``."""
    import shutil

    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app
    from gridfm_datakit_distr.io.reader import DatasetReader
    from gridfm_datakit_distr.model.classes import LINE_CLASSES
    from gridfm_datakit_distr.opf.support import rated_lines, rated_transformers
    from gridfm_datakit_distr.stats.compute import summary, summary_text

    reader = DatasetReader(dataset)
    found: dict[str, dict[str, set[str]]] = {}
    for vid in sorted(set(reader.meta.column("variant_id").to_pylist())):
        model = reader.variant(vid).model
        sets = found.setdefault(vid.rsplit("/", 1)[0], {k: set() for k in ("l", "lr", "t", "tr")})
        sets["l"] |= {e.name for e in model.elements
                      if e.enabled and e.element_class in LINE_CLASSES}  # fmt: skip
        sets["lr"] |= {e.name for e in rated_lines(model)}
        sets["t"] |= {e.name for e in model.elements
                      if e.enabled and e.element_class == "transformer"}  # fmt: skip
        sets["tr"] |= {e.name for e in rated_transformers(model)}
    expected = {
        nid: {"n_lines_rated": len(c["lr"]), "n_lines_total": len(c["l"]),
              "n_transformers_rated": len(c["tr"]), "n_transformers_total": len(c["t"])}
        for nid, c in found.items()
    }  # fmt: skip
    s = summary(dataset)
    assert s.rated == expected
    assert all(c["n_lines_total"] > c["n_lines_rated"] == 0 for c in s.rated.values())
    assert s.rated["t/reg"]["n_transformers_total"] > 0
    lines = summary_text(s).splitlines()
    for nid, c in expected.items():
        (line,) = [x for x in lines if x.startswith(f"  {nid}: converged")]
        transformers = f"{c['n_transformers_rated']}/{c['n_transformers_total']}"
        assert line.endswith(f"; rated lines 0/{c['n_lines_total']}, transformers {transformers}")
    out = tmp_path / "copy"
    shutil.copytree(dataset, out)
    result = CliRunner().invoke(app, ["stats", str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads((out / "stats" / "stats.json").read_text(encoding="utf-8"))
    assert report["rated_elements"] == expected
    assert set(report["networks"]) == set(expected)  # as before: the additions are their own key
