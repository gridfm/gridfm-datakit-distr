"""Power-flow evaluation metrics against the labels of a generated dataset."""

from __future__ import annotations

import json
import math
import tempfile
import tracemalloc
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.evaluation import (
    ConfusionCounts,
    ErrorSummary,
    PFScenarioEvaluation,
    aggregate_pf,
    evaluate_pf_scenario,
)
from gridfm_datakit_distr.evaluation import metrics as metrics_module
from gridfm_datakit_distr.io.reader import DatasetReader, ScenarioData, VariantTables
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element
from gridfm_datakit_distr.model.pairs import pair_nominal_v, phase_neutral_pairs
from gridfm_datakit_distr.opf.support import transformer_loading
from gridfm_datakit_distr.solve.executor import generate
from tests.test_executor import catalog, config

ALPHA = np.exp(2j * np.pi / 3)
WIDE = (0.1, 3.0)
"""Voltage limits no scenario reaches: violations of the other categories alone."""


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``t/feeder``: four-wire, a rated transformer; ``t/reg``: three-wire, regulators (rated,
    tap-dependent)."""
    root = tmp_path_factory.mktemp("evaluation_pf")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def scenarios(root: Path, network: str) -> list[ScenarioData]:
    reader = DatasetReader(root)
    ids = [
        r["scenario_id"]
        for r in reader.meta.to_pylist()
        if r["pf_status"] == "converged" and r["variant_id"].startswith(f"{network}/")
    ]
    assert ids
    return list(reader.scenarios(ids))


def state_model(root: Path, sc: ScenarioData) -> ElectricalModel:
    return VariantTables(root, sc.variant.part_key).model(sc.state_id)


def evaluate(
    root: Path,
    sc: ScenarioData,
    v_pred: np.ndarray,
    limits: tuple[float, float] = (0.95, 1.05),
    model: ElectricalModel | None = None,
) -> PFScenarioEvaluation:
    model = model if model is not None else state_model(root, sc)
    return evaluate_pf_scenario(sc, v_pred, *limits, model_at_state=model)


def all_scenarios(root: Path) -> list[ScenarioData]:
    return scenarios(root, "t/feeder") + scenarios(root, "t/reg")


def pair_vm(model: ElectricalModel, v: np.ndarray) -> np.ndarray:
    pairs = phase_neutral_pairs(model)
    to = np.where(pairs[:, 1] == GROUND, 0.0, v[np.maximum(pairs[:, 1], 0)])
    return np.abs(v[pairs[:, 0]] - to) / pair_nominal_v(model, pairs)


def summaries(e: PFScenarioEvaluation) -> list[np.ndarray]:
    return [
        e.customer_vm, e.customer_v_complex, e.all_vm, e.all_v_complex, *e.phase_vm.values(),
        e.neutral_vm, e.neutral_v_complex, e.vuf,
    ]  # fmt: skip


def test_the_label_as_prediction_has_no_error(dataset: Path) -> None:
    evaluations = []
    for sc in all_scenarios(dataset):
        assert sc.v is not None
        e = evaluate(dataset, sc, sc.v.copy(), limits=(1.0, 1.0))  # every pair off 1 pu
        assert all(np.all(a == 0.0) for a in summaries(e))
        assert e.predicted == e.actual
        evaluations.append(e)
    metrics = aggregate_pf(evaluations)
    assert metrics.n_scenarios == len(evaluations)
    for s in (metrics.customer_vm_pu, metrics.all_v_complex_pu, metrics.neutral_vm_pu, metrics.vuf,
              *metrics.phase_vm_pu.values()):  # fmt: skip
        assert s.count > 0
        assert (s.mae, s.rmse, s.p99, s.max) == (0.0, 0.0, 0.0, 0.0)
    voltage = metrics.voltage_violations
    assert voltage == ConfusionCounts(tp=len(evaluations))
    assert (voltage.precision, voltage.recall, voltage.f1) == (1.0, 1.0, 1.0)
    thermal = metrics.thermal_violations
    assert thermal.fp == thermal.fn == 0
    assert thermal.tp + thermal.tn == len(evaluations)  # every network has a rated transformer
    assert metrics.neutral_violations == ConfusionCounts()  # no rated line


def test_a_scaled_prediction_has_the_analytical_errors(dataset: Path) -> None:
    for sc in all_scenarios(dataset):
        assert sc.v is not None
        model = state_model(dataset, sc)
        e = evaluate(dataset, sc, 1.02 * sc.v, model=model)
        expected = 0.02 * pair_vm(model, sc.v)  # | |1.02 V| - |V| | / V_nom
        np.testing.assert_allclose(e.all_vm, expected, rtol=1e-12)
        np.testing.assert_allclose(e.all_v_complex, expected, rtol=1e-12)
        assert 0 < e.customer_vm.size < e.all_vm.size
        assert np.isin(e.customer_vm, e.all_vm).all()
        for c in ("a", "b", "c"):
            assert e.phase_vm[c].size
        assert sum(a.size for a in e.phase_vm.values()) == e.all_vm.size  # no split phase here
        assert np.max(e.vuf) <= 1e-12  # the ratio does not change with the scale
        neutral = [n.idx for n in model.nodes if n.conductor == "n"]
        nominal = np.array([model.nodes[k].nominal_v_ln for k in neutral])
        np.testing.assert_allclose(e.neutral_vm, 0.02 * np.abs(sc.v[neutral]) / nominal,
                                   rtol=1e-9, atol=1e-15)  # fmt: skip
    metrics = aggregate_pf([evaluate(dataset, sc, 1.02 * sc.v) for sc in all_scenarios(dataset)])
    assert 0.02 * 0.9 < metrics.customer_vm_pu.mae < 0.02 * 1.1  # 0.02 at 1 pu


def test_customer_pairs_are_the_phases_of_the_loads(dataset: Path) -> None:
    sc = scenarios(dataset, "t/reg")[0]
    assert sc.v is not None
    model = state_model(dataset, sc)
    loads = {
        n for e in model.elements if e.enabled and e.element_class == "load"
        for n in e.local_nodes() if n != GROUND
    }  # fmt: skip
    e = evaluate(dataset, sc, 1.02 * sc.v, model=model)
    pairs = phase_neutral_pairs(model)
    assert e.customer_vm.size == np.isin(pairs[:, 0], list(loads)).sum() == len(loads)


def test_a_negative_sequence_moves_the_vuf_of_its_bus_only(dataset: Path) -> None:
    sc = scenarios(dataset, "t/reg")[0]
    assert sc.v is not None
    model = state_model(dataset, sc)
    abc = [next(n.idx for n in model.nodes if n.bus == "a" and n.conductor == c) for c in "abc"]
    va, vb, vc = sc.v[abc]
    v1 = (va + ALPHA * vb + ALPHA**2 * vc) / 3
    v2 = (va + ALPHA**2 * vb + ALPHA * vc) / 3
    d = 0.01 * abs(v1)  # a negative-sequence set d (1, a, a^2): V2 + d, V1 unchanged
    v_pred = sc.v.copy()
    v_pred[abc] += d * np.array([1.0, ALPHA, ALPHA**2])
    e = evaluate(dataset, sc, v_pred, model=model)
    expected = abs(abs(v2 + d) - abs(v2)) / abs(v1)
    assert expected > 1e-4
    moved = e.vuf[e.vuf > 1e-12]
    assert moved.size == 1
    assert moved[0] == pytest.approx(expected, rel=1e-9)


def test_neutral_errors_on_four_wires_and_none_on_three(dataset: Path) -> None:
    sc = scenarios(dataset, "t/feeder")[0]
    assert sc.v is not None
    model = state_model(dataset, sc)
    k = next(n.idx for n in model.nodes if n.conductor == "n" and n.bus == "b2")
    v_pred = sc.v.copy()
    v_pred[k] += 1.0  # V
    e = evaluate(dataset, sc, v_pred, model=model)
    nominal = model.nodes[k].nominal_v_ln
    assert nominal == pytest.approx(400 / np.sqrt(3))
    assert np.count_nonzero(e.neutral_v_complex) == 1
    assert e.neutral_v_complex.max() == pytest.approx(1.0 / nominal, rel=1e-12)
    assert e.neutral_vm.max() == pytest.approx(abs(abs(sc.v[k] + 1) - abs(sc.v[k])) / nominal)
    three = [evaluate(dataset, s, 1.02 * s.v) for s in scenarios(dataset, "t/reg")]
    assert all(t.neutral_vm.size == t.neutral_v_complex.size == 0 for t in three)
    metrics = aggregate_pf(three)  # no warning (warnings are errors)
    assert metrics.neutral_vm_pu.count == 0
    assert math.isnan(metrics.neutral_vm_pu.mae)
    assert math.isnan(metrics.neutral_v_complex_pu.max)


def test_a_tap_dependent_variant_needs_the_state_model(dataset: Path) -> None:
    sc = scenarios(dataset, "t/reg")[0]
    assert sc.v is not None
    with pytest.raises(ValueError, match="model_at_state"):
        evaluate_pf_scenario(sc, sc.v, 0.95, 1.05)
    feeder = scenarios(dataset, "t/feeder")[0]
    assert feeder.v is not None
    plain = evaluate_pf_scenario(feeder, feeder.v, 0.95, 1.05)  # every Yprim in the variant's
    assert plain.predicted == evaluate(dataset, feeder, feeder.v).predicted


def test_the_layout_is_computed_once_per_model(
    dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gridfm_datakit_distr.evaluation import metrics

    calls = []
    layout = metrics._layout
    monkeypatch.setattr(metrics, "_layout", lambda m: calls.append(m) or layout(m))
    sc = scenarios(dataset, "t/feeder")[0]
    model = state_model(dataset, sc)
    first = evaluate(dataset, sc, sc.v, model=model)
    again = evaluate(dataset, sc, sc.v, model=model)
    assert len(calls) == 1
    assert np.array_equal(first.all_vm, again.all_vm)
    evaluate(dataset, sc, sc.v, model=state_model(dataset, sc))  # an equal model, another object
    assert len(calls) == 2


def test_inputs_are_checked(dataset: Path) -> None:
    sc = scenarios(dataset, "t/feeder")[0]
    other = scenarios(dataset, "t/reg")[0]
    assert sc.v is not None
    with pytest.raises(ValueError, match="shape"):
        evaluate(dataset, sc, sc.v[:-1])
    with pytest.raises(ValueError, match="no power-flow label"):
        evaluate(dataset, replace(sc, v=None), sc.v)
    with pytest.raises(ValueError, match="is not the model"):
        evaluate(dataset, sc, sc.v, model=state_model(dataset, other))


def rated(
    model: ElectricalModel, amps: dict[str, float] | None = None, va: dict[str, float] | None = None
) -> ElectricalModel:
    """``model`` with these ratings only (A of lines and switches, VA of transformers: its
    windings' ratings scaled with it)."""
    amps, va = amps or {}, va or {}

    def scaled(e: Element, x: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if x is None or e.name not in va or not e.rating_va:
            return None
        return tuple(r * va[e.name] / e.rating_va for r in x)

    elements = [
        replace(e, rating_a=amps.get(e.name), rating_va=va.get(e.name),
                winding_rating_va=scaled(e, e.winding_rating_va),
                winding_rating_a=scaled(e, e.winding_rating_a))
        for e in model.elements
    ]  # fmt: skip
    return ElectricalModel(model.network_id, model.variant_id, model.nodes, elements)


def currents(model: ElectricalModel, name: str, v: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """|I| (A) of element ``name`` per local position and each position's conductor."""
    e = next(x for x in model.elements if x.name == name)
    assert e.yprim is not None
    local = np.array([0.0 if n == GROUND else v[n] for n in e.local_nodes()])
    labels = ["0" if n == GROUND else model.nodes[n].conductor for n in e.local_nodes()]
    return np.abs(e.yprim @ local), labels


def four_cases(
    root: Path, sc: ScenarioData, hot: np.ndarray, model: ElectricalModel
) -> list[PFScenarioEvaluation]:
    """(prediction, label): (hot, hot), (hot, cold), (cold, hot), (cold, cold) and another
    (hot, hot): TP 2, FP 1, FN 1, TN 1. ``cold`` is the scenario's label."""
    assert sc.v is not None
    cold = sc.v
    pairs = [(hot, hot), (hot, cold), (cold, hot), (cold, cold), (hot, hot)]
    return [evaluate(root, replace(sc, v=label), pred, WIDE, model) for pred, label in pairs]


def check_counts(evaluations: list[PFScenarioEvaluation], category: str) -> None:
    counts = aggregate_pf(evaluations).__getattribute__(f"{category}_violations")
    assert counts == ConfusionCounts(tp=2, fp=1, fn=1, tn=1)
    assert counts.precision == pytest.approx(2 / 3)
    assert counts.recall == pytest.approx(2 / 3)
    assert counts.f1 == pytest.approx(2 / 3)


def test_voltage_violations_are_counted(dataset: Path) -> None:
    sc = scenarios(dataset, "t/feeder")[0]
    assert sc.v is not None
    model = rated(state_model(dataset, sc))  # nothing rated
    cold, hot = sc.v, 1.3 * sc.v
    pairs = [(hot, hot), (hot, cold), (cold, hot), (cold, cold), (hot, hot)]
    evaluations = [
        evaluate(dataset, replace(sc, v=label), pred, (0.8, 1.2), model) for pred, label in pairs
    ]
    assert all(e.predicted["thermal"] is None and e.predicted["neutral"] is None
               for e in evaluations)  # fmt: skip
    check_counts(evaluations, "voltage")
    check_counts(evaluations, "any")
    metrics = aggregate_pf(evaluations)
    assert metrics.thermal_violations == metrics.neutral_violations == ConfusionCounts()


def test_transformer_overloads_are_counted(dataset: Path) -> None:
    sc = scenarios(dataset, "t/feeder")[0]
    assert sc.v is not None
    base = state_model(dataset, sc)
    t = next(e for e in base.elements if e.name == "Transformer.t")
    assert t.rating_va == 400e3
    loading = transformer_loading(t, sc.v)  # coil currents: linear in the voltages
    model = rated(base, va={"Transformer.t": 400e3 * loading / 0.6})  # 0.6 at the label
    evaluations = four_cases(dataset, sc, 2.0 * sc.v, model)  # 1.2 at twice the voltages
    check_counts(evaluations, "thermal")
    check_counts(evaluations, "any")
    assert all(e.predicted["neutral"] is None for e in evaluations)


def test_a_non_finite_prediction_counts_as_a_violation(dataset: Path) -> None:
    """A NaN voltage is within no limit and a NaN loading within no rating: a model that emits
    NaN cannot score true negatives."""
    sc = scenarios(dataset, "t/feeder")[0]
    assert sc.v is not None
    model = state_model(dataset, sc)  # the transformer is rated
    nan = np.full(sc.v.shape, complex(np.nan, np.nan))
    e = evaluate(dataset, sc, nan, WIDE, model)
    assert e.predicted["voltage"] is True
    assert e.predicted["thermal"] is True
    assert e.predicted["any"] is True
    assert e.actual["voltage"] is False  # the label, within the wide limits


def test_line_and_neutral_overloads_are_counted(dataset: Path) -> None:
    """The switch has no mutual impedance: a voltage added at one node of its far end raises
    the current of that conductor alone."""
    sc = scenarios(dataset, "t/feeder")[0]
    assert sc.v is not None
    base = state_model(dataset, sc)
    amps, labels = currents(base, "Line.sw", sc.v)
    rating = 2.0 * amps.max()
    model = rated(base, amps={"Line.sw": rating})
    sw = next(e for e in model.elements if e.name == "Line.sw")
    far = sw.terminals[1]
    by_conductor = {model.nodes[n].conductor: n for n in far}

    def hot(conductor: str) -> np.ndarray:
        assert sc.v is not None
        v = sc.v.copy()
        v[by_conductor[conductor]] += 1.0  # V; current per volt from the Yprim
        per_volt = currents(model, "Line.sw", v)[0] - amps
        v[by_conductor[conductor]] += 2.0 * rating / np.max(per_volt) - 1.0
        return v

    phase, neutral = hot("a"), hot("n")
    i_phase, _ = currents(model, "Line.sw", phase)
    i_neutral, _ = currents(model, "Line.sw", neutral)
    is_n = np.array(labels) == "n"
    assert i_phase[~is_n].max() > rating >= i_phase[is_n].max()  # preconditions
    assert i_neutral[is_n].max() > rating >= i_neutral[~is_n].max()
    line = four_cases(dataset, sc, phase, model)
    check_counts(line, "thermal")
    assert all(e.predicted["neutral"] is False and e.actual["neutral"] is False for e in line)
    check_counts(four_cases(dataset, sc, neutral, model), "neutral")


def test_without_positives_the_scores_are_nan() -> None:
    counts = ConfusionCounts.of(False, False) + ConfusionCounts.of(False, False)
    assert counts == ConfusionCounts(tn=2)
    assert math.isnan(counts.precision)
    assert math.isnan(counts.recall)
    assert math.isnan(counts.f1)
    only_fp = ConfusionCounts.of(True, False)
    assert only_fp.precision == 0.0
    assert math.isnan(only_fp.recall)
    assert only_fp.f1 == 0.0


def test_error_summary() -> None:
    s = ErrorSummary.of(np.array([-3.0, 4.0]))
    assert (s.count, s.mae, s.max, s.p99) == (2, 3.5, 4.0, 4.0)
    assert s.rmse == pytest.approx(np.sqrt(12.5))
    empty = ErrorSummary.of(np.zeros(0))
    assert empty.count == 0
    assert all(math.isnan(x) for x in (empty.mae, empty.rmse, empty.p99, empty.max))
    assert ErrorSummary.of(np.arange(1, 101)).p99 == 99.0
    unbounded = ErrorSummary.of(np.array([1.0, np.inf, np.inf]))  # no warning
    # infinite errors are counted apart: the finite aggregates cover the finite errors alone
    assert unbounded.n_nonfinite == 2
    assert unbounded.count == 3
    assert unbounded.p99 == 1.0
    assert unbounded.mae == 1.0
    assert unbounded.max == np.inf


# ------------------------------------------------------------------------------- pooling in blocks

FACTOR = {
    "customer_vm": 1.0, "customer_v_complex": 2.0, "all_vm": 3.0, "all_v_complex": 4.0, "a": 5.0,
    "b": 6.0, "c": 7.0, "neutral_vm": 8.0, "neutral_v_complex": 9.0, "vuf": 10.0,
}  # fmt: skip
"""Each metric's errors as a multiple of the same numbers: a swap of two metrics shows."""


def with_errors(x: np.ndarray) -> PFScenarioEvaluation:
    """A scenario whose errors are ``x`` times each metric's :data:`FACTOR`."""
    e = {name: f * x for name, f in FACTOR.items()}
    phase = {c: e.pop(c) for c in "abc"}
    flags = dict.fromkeys(("voltage", "thermal", "neutral", "any"), True)
    return PFScenarioEvaluation(0, phase_vm=phase, predicted=flags, actual=flags, **e)


def pooled(scenarios: list[np.ndarray]) -> dict[str, ErrorSummary]:
    """:func:`aggregate_pf` of one scenario per array, by the names of :data:`FACTOR`."""
    m = aggregate_pf(with_errors(x) for x in scenarios)
    assert m.n_scenarios == m.any_violations.tp == len(scenarios)
    return {n: m.phase_vm_pu[n] if n in "abc" else getattr(m, f"{n}_pu", m.vuf) for n in FACTOR}


def check_summary(s: ErrorSummary, errors: np.ndarray) -> None:
    """``s`` is the summary of ``errors``, from its definition on the whole array in memory and
    NumPy's quantile: count, p99 and maximum exactly, the means to round-off."""
    assert s.count == errors.size
    if errors.size == 0:
        assert all(math.isnan(x) for x in (s.mae, s.rmse, s.p99, s.max))
        return
    p99 = np.quantile(errors, 0.99, method="inverted_cdf")
    np.testing.assert_array_equal([s.p99, s.max], [p99, errors.max()])
    means = [errors.mean(), np.sqrt(np.mean(errors**2))]
    np.testing.assert_allclose([s.mae, s.rmse], means, rtol=1e-13, atol=0)


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The temporary files opened during the test."""
    files: list[Any] = []
    temporary_file = tempfile.TemporaryFile

    def record(*args: Any, **kwargs: Any) -> Any:
        files.append(temporary_file(*args, **kwargs))
        return files[-1]

    monkeypatch.setattr(tempfile, "TemporaryFile", record)
    return files


def test_p99_is_the_exact_order_statistic() -> None:
    """The smallest value with at least 99 % of the values at or below it, as NumPy's
    ``inverted_cdf``, at every count around a change of rank."""
    rng = np.random.default_rng(3)
    for n in [*range(1, 403), 9_999, 10_000, 10_001]:
        x = rng.lognormal(-6.0, 2.0, n)
        s = ErrorSummary.of(x)
        assert s.p99 == np.quantile(x, 0.99, method="inverted_cdf") == np.sort(x)[-(n // 100) - 1]
        assert (s.mae, s.rmse) == (x.mean(), np.sqrt(np.mean(x**2)))  # in one block: to the bit


SAMPLES = {
    "lognormal": lambda rng, n: rng.lognormal(-6.0, 2.0, n),
    "zeros": lambda rng, n: np.zeros(n),
    "ties": lambda rng, n: rng.integers(0, 3, n) / 8.0,
    "neighbours": lambda rng, n: 1.0 + rng.integers(0, 50, n) * 2.0**-52,  # differ in the last bits
    "subnormal to huge": lambda rng, n: 10.0 ** rng.uniform(-320, 150, n),
}


@pytest.mark.parametrize("block", [1, 7, 64, 1 << 17])
@pytest.mark.parametrize("sample", SAMPLES)
def test_pooled_errors_are_those_of_the_concatenation(
    sample: str, block: int, opened: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios of any size, empty ones included, on both sides of the memory kept per metric."""
    monkeypatch.setattr(metrics_module, "BLOCK", block, raising=False)
    rng = np.random.default_rng(5)
    for n in (0, 1, 63, 64, 65, 99, 100, 101, 200, 201):
        x = SAMPLES[sample](rng, n)
        cuts = np.sort(rng.integers(0, n + 1, 5))
        found = pooled(np.split(x, cuts))
        for name, factor in FACTOR.items():
            check_summary(found[name], factor * x)
    assert bool(opened) == (block < 201)
    assert all(f.closed for f in opened)


@pytest.mark.parametrize("block", [16, 1 << 17])
def test_non_finite_errors_are_pooled(block: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A NaN makes every statistic but the count NaN, wherever it is; infinite errors are
    counted in ``n_nonfinite`` and excluded from the finite aggregates, with ``max`` inf. No
    warning."""
    monkeypatch.setattr(metrics_module, "BLOCK", block, raising=False)
    x = np.random.default_rng(1).random(200)
    for at in (0, 100, 199):
        bad = x.copy()
        bad[at] = np.nan
        s = pooled(np.split(bad, [50, 120]))["all_vm"]
        assert s.count == 200
        assert all(math.isnan(v) for v in (s.mae, s.rmse, s.p99, s.max))
    for n_inf in (1, 2, 3, 200):
        unbounded = x.copy()
        unbounded[:n_inf] = np.inf
        finite = unbounded[np.isfinite(unbounded)]
        for name, s in pooled(np.split(unbounded, [1, 50, 120])).items():
            factor = FACTOR[name]
            assert s.count == 200
            assert s.n_nonfinite == n_inf
            assert s.max == np.inf
            if finite.size:
                # the finite aggregates cover the finite errors alone
                assert s.mae == pytest.approx(factor * finite.mean(), rel=1e-13)
                assert s.rmse == pytest.approx(factor * np.sqrt(np.mean(finite**2)), rel=1e-13)
                k = (99 * finite.size - 1) // 100
                assert s.p99 == pytest.approx(factor * np.partition(finite, k)[k], rel=1e-13)
            else:
                assert s.mae == s.rmse == s.p99 == np.inf


def test_nothing_to_pool_is_nan() -> None:
    for scenarios in ([], [np.zeros(0)], [np.zeros(0)] * 3):
        for s in pooled(scenarios).values():
            check_summary(s, np.zeros(0))


def test_pooling_keeps_a_bounded_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The peak of the memory allocated while the scenarios are generated and pooled is that of the
    blocks: below a tenth of the errors, and the same for eight times the scenarios."""
    monkeypatch.setattr(metrics_module, "BLOCK", 1 << 10, raising=False)
    size = 1000  # errors per scenario and metric

    def peak(n: int) -> int:
        rng = np.random.default_rng(0)
        tracemalloc.start()
        try:
            m = aggregate_pf(with_errors(rng.random(size)) for _ in range(n))
            assert m.all_vm_pu.count == n * size
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    few, many = peak(60), peak(480)
    assert many < 480 * size * len(FACTOR) * 8 / 10
    assert many < 1.1 * few


def test_temporary_files_are_closed_on_an_error(
    opened: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(metrics_module, "BLOCK", 8, raising=False)

    def failing() -> Iterator[PFScenarioEvaluation]:
        yield with_errors(np.ones(100))
        assert len(opened) == len(FACTOR)
        assert not any(f.closed for f in opened)
        raise ValueError("a bad scenario")

    with pytest.raises(ValueError, match="a bad scenario"):
        aggregate_pf(failing())
    assert all(f.closed for f in opened)


def test_metrics_serialise_to_json(dataset: Path) -> None:
    rng = np.random.default_rng(7)
    evaluations = []
    for sc in all_scenarios(dataset):
        assert sc.v is not None
        noise = 0.5 * (rng.standard_normal(sc.v.size) + 1j * rng.standard_normal(sc.v.size))
        evaluations.append(evaluate(dataset, sc, sc.v + noise))
    data = json.loads(json.dumps(aggregate_pf(evaluations).to_dict()))
    assert data["n_scenarios"] == len(evaluations)
    assert set(data["phase_vm_pu"]) == {"a", "b", "c"}
    assert data["customer_vm_pu"]["count"] > 0
    assert 0 < data["all_v_complex_pu"]["mae"] < 0.01
    assert set(data["voltage_violations"]) == {"tp", "fp", "fn", "tn", "precision", "recall", "f1"}
    empty = aggregate_pf([]).to_dict()
    assert empty["n_scenarios"] == 0
    assert empty["any_violations"]["tp"] == 0
