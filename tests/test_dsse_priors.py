"""Service pseudo-measurement priors: exact moments, floors, fallbacks, appending to a layout, and
no leakage of validation or test scenarios into the fit."""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray

from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.splits import SPLIT_SCHEMA
from gridfm_datakit_distr.measurements.operators import compile_operators, evaluate_channels
from gridfm_datakit_distr.measurements.placement import (
    build_measurement_layout,
    enumerate_service_points,
)
from gridfm_datakit_distr.measurements.types import MeasurementLayout, ObservationSet, ServicePoint
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.state_estimation.priors import (
    PseudoMeasurementModel,
    ServicePrior,
    augment_with_priors,
    fit_service_priors,
    fit_service_priors_from_samples,
)
from tests.test_executor import catalog, config

KV_LN = 0.23
NET = "three"
TINY = 1e-9
"""A floor no sample standard deviation here comes near: the sample one is returned."""


def series_yprim(z: complex) -> NDArray[np.complex128]:
    y = np.linalg.inv(z * np.eye(2, dtype=np.complex128))
    return np.block([[y, -y], [-y, y]]).astype(np.complex128)


def customers(names: Sequence[str] = ("a", "b", "c"), network_id: str = NET) -> ElectricalModel:
    """One source phase feeding, per name, a phase-neutral service line to one single-phase
    load: service ``svc:{name}.1->{name}.4``."""
    nodes = [Node(0, "src", "a", "src.1", KV_LN, is_source=True)]
    elements: list[Element] = []
    for name in names:
        p = len(nodes)
        nodes += [
            Node(p, name, "a", f"{name}.1", KV_LN),
            Node(p + 1, name, "n", f"{name}.4", KV_LN),
        ]
        terminals = [[0, GROUND], [p, p + 1]]
        elements.append(
            Element(
                len(elements), f"Line.{name}", "line", True, terminals, series_yprim(0.5 + 0.2j)
            )
        )
        elements.append(
            Element(len(elements), f"Load.{name}", "load", False, [[p, p + 1]], n_phases=1,
                    is_delta=False)
        )  # fmt: skip
    return ElectricalModel(network_id, f"{network_id}/base", nodes, elements)


def voltages(
    model: ElectricalModel, rng: np.random.Generator, scale: float = 5.0, drop: float = 0.0
) -> NDArray[np.complex128]:
    """Node voltages near 230 V at the source, ``230 - drop`` on the customers' phases, 0 V on
    the neutrals (V), each with noise of standard deviation ``scale`` per component."""
    nominal = np.array(
        [230.0 if n.is_source else 0.0 if n.conductor == "n" else 230.0 - drop for n in model.nodes]
    )
    noise = rng.normal(scale=scale, size=(2, model.n_nodes))
    return (nominal + noise[0] + 1j * noise[1]).astype(np.complex128)


def drawn(model: ElectricalModel, v: NDArray[np.complex128]) -> dict[str, complex]:
    """The power drawn at each service point, ``-(V[p] - V[q]) * conj((Y @ V)[p])``, by hand."""
    injected = model.ybus() @ v
    services, _ = enumerate_service_points(model)
    return {
        s.service_id: complex(
            -(v[s.node_p] - (0.0 if s.node_q == GROUND else v[s.node_q]))
            * np.conj(injected[s.node_p])
        )
        for s in services
    }


def fit(
    samples: list[NDArray[np.complex128]], model: ElectricalModel, **kwargs: Any
) -> PseudoMeasurementModel:
    return fit_service_priors_from_samples(
        [(model.network_id, model, v) for v in samples], **kwargs
    )


# ------------------------------------------------------------------------------------ the fit


@pytest.mark.parametrize(("drop", "scale"), [(0.0, 5.0), (10.0, 1e-5)])
def test_the_moments_are_the_sample_mean_and_standard_deviation(drop: float, scale: float) -> None:
    """Per service and pooled: NumPy's mean and ``std(ddof=1)``, also for a draw of kW with a
    spread a million times smaller (the second case), where ``E[x^2] - E[x]^2`` keeps about
    four digits of it."""
    model = customers()
    rng = np.random.default_rng(7)
    samples = [voltages(model, rng, scale, drop) for _ in range(400)]
    priors = fit(samples, model, p_std_floor_w=TINY, q_std_floor_var=TINY)
    powers = [drawn(model, v) for v in samples]
    ids = sorted(powers[0])
    assert [key for key, _ in priors.per_service] == [(NET, i) for i in ids]
    for sid in ids:
        s = np.array([p[sid] for p in powers])
        prior = priors.lookup(NET, sid)
        assert prior is not None
        assert not prior.is_fallback
        assert prior.n_samples == len(samples)
        for got, want in (
            ((prior.p_mean_w, prior.p_std_w), (s.real.mean(), s.real.std(ddof=1))),
            ((prior.q_mean_var, prior.q_std_var), (s.imag.mean(), s.imag.std(ddof=1))),
        ):
            np.testing.assert_allclose(got, want, rtol=1e-9)
    pooled = np.array([p[sid] for p in powers for sid in ids])
    fallback = priors.population_fallback
    assert fallback is not None
    assert fallback.is_fallback
    assert fallback.n_samples == pooled.size
    np.testing.assert_allclose(
        (fallback.p_mean_w, fallback.p_std_w, fallback.q_mean_var, fallback.q_std_var),
        (pooled.real.mean(), pooled.real.std(ddof=1), pooled.imag.mean(), pooled.imag.std(ddof=1)),
        rtol=1e-9,
    )
    provenance = priors.provenance
    assert (provenance.n_train_scenarios, provenance.n_train_networks) == (len(samples), 1)
    assert provenance.n_services_fitted == len(ids)


def test_a_constant_or_single_observation_has_the_floor() -> None:
    model = customers()
    v = voltages(model, np.random.default_rng(1))
    want = drawn(model, v)
    for samples in ([v] * 5, [v]):
        priors = fit(samples, model, p_std_floor_w=500.0, q_std_floor_var=250.0)
        for (_, sid), prior in priors.per_service:
            assert (prior.p_std_w, prior.q_std_var) == (500.0, 250.0)
            assert prior.n_samples == len(samples)
            assert (prior.p_mean_w, prior.q_mean_var) == pytest.approx(
                (want[sid].real, want[sid].imag), rel=1e-12
            )
    one = customers(("a",))
    single = fit([v[: one.n_nodes]], one, p_std_floor_w=500.0, q_std_floor_var=250.0)
    assert single.population_fallback is not None
    assert (single.population_fallback.p_std_w, single.population_fallback.q_std_var) == (
        500.0,
        250.0,
    )


def test_an_unseen_service_gets_the_fallback_or_nothing() -> None:
    model = customers(("a", "b"))
    rng = np.random.default_rng(3)
    samples = [voltages(model, rng) for _ in range(20)]
    population = fit(samples, model)
    fallback = population.population_fallback
    assert fallback is not None
    assert fallback.is_fallback
    assert population.lookup(NET, "svc:zz.1->zz.4") is fallback
    assert population.lookup("other", "svc:a.1->a.4") is fallback  # keyed by network too
    fitted = population.lookup(NET, "svc:a.1->a.4")
    assert fitted is not None
    assert not fitted.is_fallback
    unavailable = fit(samples, model, fallback_policy="unavailable")
    assert unavailable.population_fallback is None
    assert unavailable.lookup(NET, "svc:zz.1->zz.4") is None
    assert unavailable.lookup(NET, "svc:a.1->a.4") == fitted


def test_the_model_round_trips_through_plain_data() -> None:
    model = customers()
    rng = np.random.default_rng(5)
    for policy in ("population", "unavailable"):
        priors = fit([voltages(model, rng) for _ in range(6)], model, fallback_policy=policy)
        for data in (priors.to_dict(), json.loads(json.dumps(priors.to_dict()))):
            back = PseudoMeasurementModel.from_dict(data)
            assert back == priors
            assert back.digest() == priors.digest()
    assert len(priors.digest()) == 64


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"p_std_floor_w": 0.0}, "p_std_floor_w"),
        ({"q_std_floor_var": float("nan")}, "q_std_floor_var"),
        ({"q_std_floor_var": -1.0}, "q_std_floor_var"),
        ({"fallback_policy": "zero"}, "fallback_policy"),
    ],
)
def test_invalid_settings_are_refused(kwargs: dict[str, object], match: str) -> None:
    model = customers(("a",))
    with pytest.raises(ValueError, match=match):
        fit([voltages(model, np.random.default_rng(0))], model, **kwargs)


def test_nothing_to_fit_is_refused() -> None:
    with pytest.raises(ValueError, match="no training observation"):
        fit_service_priors_from_samples([])
    no_service = customers(())  # a source and no unit: no service point
    with pytest.raises(ValueError, match="no training observation"):
        fit([np.array([230.0 + 0j])], no_service)
    model = customers(("a",))
    with pytest.raises(ValueError, match="holds a model of"):
        fit_service_priors_from_samples(
            [("other", model, voltages(model, np.random.default_rng(0)))]
        )


def test_an_invalid_prior_is_refused() -> None:
    with pytest.raises(ValueError, match="p_std_w"):
        ServicePrior(0.0, 0.0, 0.0, 1.0, 1)
    with pytest.raises(ValueError, match="n_samples"):
        ServicePrior(0.0, 1.0, 0.0, 1.0, 0)
    with pytest.raises(ValueError, match="finite"):
        ServicePrior(float("inf"), 1.0, 0.0, 1.0, 1)


# ------------------------------------------------------------------------------ augmentation


def observed(
    layout: MeasurementLayout, z: NDArray[np.float64], present: Sequence[bool]
) -> ObservationSet:
    mask = np.array(present, dtype=np.bool_)
    return ObservationSet(
        layout_digest=layout.digest(),
        channel_ids=layout.channel_ids,
        z=np.where(mask, z, 0.0),
        sigma=np.where(mask, 1.0, 0.0),
        present=mask,
        sensor_online=np.ones(mask.size, dtype=np.bool_),
    )


Metered = tuple[
    ElectricalModel, list[ServicePoint], MeasurementLayout, NDArray[np.complex128],
    PseudoMeasurementModel,
]  # fmt: skip


@pytest.fixture
def metered() -> Metered:
    """Services a, b, c; a and b metered (voltage, P, Q); priors of all three."""
    model = customers()
    services, _ = enumerate_service_points(model)
    layout = build_measurement_layout(model, services=services[:2])
    rng = np.random.default_rng(11)
    priors = fit([voltages(model, rng) for _ in range(30)], model)
    return model, services, layout, voltages(model, rng), priors


def test_priors_fill_the_unmetered_and_dropped_out_services(metered: Metered) -> None:
    model, services, layout, v, priors = metered
    z = evaluate_channels(model, layout, v)
    assert [c.kind for c in layout.channels] == ["v_mag", "p_service", "q_service"] * 2
    obs = observed(layout, z, [True, True, True, True, False, False])  # b's power dropped out
    out = augment_with_priors(layout, obs, services, priors, network_id=NET)
    m = len(layout.channels)
    assert out.layout.channels[:m] == layout.channels
    assert out.layout.sensors[: len(layout.sensors)] == layout.sensors
    for name in ("z", "sigma", "present", "sensor_online"):
        assert np.array_equal(getattr(out.observation, name)[:m], getattr(obs, name))
    added = out.layout.channels[m:]
    assert [c.channel_id for c in added] == [
        f"pseudo:{s}/{k}"
        for s in ("svc:b.1->b.4", "svc:c.1->c.4")
        for k in ("p_pseudo", "q_pseudo")
    ]
    assert all(c.is_prior and c.kind in {"p_pseudo", "q_pseudo"} for c in added)
    sigma = out.observation.sigma[m:]
    assert np.all(np.isfinite(sigma) & (sigma > 0))
    assert out.observation.present[m:].all()
    assert out.observation.sensor_online[m:].all()
    for service, at in ((services[1], m), (services[2], m + 2)):
        prior = priors.lookup(NET, service.service_id)
        assert prior is not None
        assert out.observation.z[at : at + 2].tolist() == [prior.p_mean_w, prior.q_mean_var]
        assert out.observation.sigma[at : at + 2].tolist() == [prior.p_std_w, prior.q_std_var]
    assert (out.n_added_services, out.n_fallback_services, out.unavailable_service_ids) == (
        2,
        0,
        (),
    )
    assert out.observation.layout_digest == out.layout.digest()
    assert out.observation.channel_ids == out.layout.channel_ids
    h = compile_operators(model, out.layout).evaluate(v)  # the pseudo channels read the meter's
    np.testing.assert_allclose(h[m : m + 2], z[4:6], rtol=1e-12)


def test_every_service_or_one_component_alone(metered: Metered) -> None:
    model, services, layout, v, priors = metered
    z = evaluate_channels(model, layout, v)
    full = observed(layout, z, [True] * 6)
    every = augment_with_priors(
        layout, full, services, priors, network_id=NET, unmetered_only=False
    )
    assert every.n_added_services == 3
    assert len(every.layout.channels) == 6 + 6
    none_missing = augment_with_priors(layout, full, services[:2], priors, network_id=NET)
    assert none_missing.n_added_services == 0
    assert none_missing.layout == layout
    assert none_missing.observation.layout_digest == layout.digest()
    q_lost = observed(layout, z, [True, True, False, True, True, True])  # a's Q alone dropped out
    partial = augment_with_priors(layout, q_lost, services[:2], priors, network_id=NET)
    assert [c.channel_id for c in partial.layout.channels[6:]] == ["pseudo:svc:a.1->a.4/q_pseudo"]


def test_an_unfitted_service_gets_the_fallback_or_is_named(metered: Metered) -> None:
    model, services, layout, v, priors = metered
    obs = observed(layout, evaluate_channels(model, layout, v), [True] * 6)
    without_c = tuple((k, p) for k, p in priors.per_service if k[1] != "svc:c.1->c.4")
    population = dataclasses.replace(priors, per_service=without_c)
    out = augment_with_priors(layout, obs, services, population, network_id=NET)
    assert (out.n_added_services, out.n_fallback_services) == (1, 1)
    assert population.population_fallback is not None
    assert out.observation.z[6:].tolist() == [
        population.population_fallback.p_mean_w,
        population.population_fallback.q_mean_var,
    ]
    unavailable = dataclasses.replace(
        population,
        population_fallback=None,
        provenance=dataclasses.replace(priors.provenance, fallback_policy="unavailable"),
    )
    out = augment_with_priors(layout, obs, services, unavailable, network_id=NET)
    assert (out.n_added_services, out.unavailable_service_ids) == (0, ("svc:c.1->c.4",))
    assert out.layout == layout


def test_a_mismatched_observation_or_network_is_refused(metered: Metered) -> None:
    model, services, layout, v, priors = metered
    obs = observed(layout, evaluate_channels(model, layout, v), [True] * 6)
    with pytest.raises(ValueError, match="applied to a layout"):
        augment_with_priors(layout, obs, services, priors, network_id="other")
    other = build_measurement_layout(model, services=services)
    with pytest.raises(ValueError, match="does not belong"):
        augment_with_priors(other, obs, services, priors, network_id=NET)


# ------------------------------------------------------------------- no leakage, on a dataset

SPLIT_OF_S = {0: "train", 1: "train", 2: "train", 3: "val", 4: "test"}
"""The split of scenario ``s`` of every variant (5 scenarios each)."""


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dsse_priors")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def splits_of(reader: DatasetReader, split_of_s: dict[int, str] = SPLIT_OF_S) -> pa.Table:
    names = {int(n["network_idx"]): str(n["network_id"]) for n in reader.manifest.networks}
    rows = []
    for sid in sorted(reader.meta["scenario_id"].to_pylist()):
        i, k, s = split_scenario_id(sid)
        rows.append({"network_id": names[i], "variant_idx": k, "s": s, "scenario_id": sid,
                     "split": split_of_s[s]})  # fmt: skip
    return pa.Table.from_pylist(rows, schema=SPLIT_SCHEMA)


def ids_of(splits: pa.Table, *names: str) -> list[int]:
    return [r["scenario_id"] for r in splits.to_pylist() if r["split"] in names]


def scale_voltages(root: Path, ids: list[int], factor: float) -> None:
    """Multiply the stored node voltages of scenarios ``ids`` by ``factor``, in place."""
    for part in sorted((root / "scenarios" / "node_results").glob("*.parquet")):
        table = pq.read_table(part)
        hit = np.isin(table["scenario_id"].to_numpy(), ids)
        if not hit.any():
            continue
        for name in ("v_re", "v_im"):
            x = table[name].to_numpy().copy()
            x[hit] *= factor
            i = table.schema.get_field_index(name)
            table = table.set_column(i, table.schema.field(name), pa.array(x))
        pq.write_table(table, part)


def test_the_priors_ignore_every_validation_and_test_scenario(
    dataset: Path, tmp_path: Path
) -> None:
    reader = DatasetReader(dataset)
    assert set(reader.meta["pf_status"].to_pylist()) == {"converged"}
    splits = splits_of(reader)
    priors = fit_service_priors(reader, splits)
    assert priors.provenance.n_train_scenarios == len(ids_of(splits, "train")) == 12
    assert priors.provenance.n_train_networks == 2
    assert fit_service_priors(reader, splits, batch_size=1) == priors

    held_out = ids_of(splits, "val", "test")
    mutated = tmp_path / "mutated"
    shutil.copytree(dataset, mutated)
    scale_voltages(mutated, held_out, -5.0)
    after = fit_service_priors(DatasetReader(mutated), splits)
    assert after == priors
    assert after.digest() == priors.digest()
    relabelled = splits_of(reader, {**SPLIT_OF_S, 3: "test", 4: "val"})
    assert fit_service_priors(reader, relabelled).digest() == priors.digest()

    # the controls: the same change to one training scenario, or one more of them, does show
    sid = ids_of(splits, "train")[0]
    leaked = tmp_path / "leaked"
    shutil.copytree(dataset, leaked)
    scale_voltages(leaked, [sid], -5.0)
    assert fit_service_priors(DatasetReader(leaked), splits) != priors
    wider = fit_service_priors(reader, splits_of(reader, {**SPLIT_OF_S, 3: "train"}))
    assert wider.provenance.splits_digest != priors.provenance.splits_digest


def test_the_dataset_fit_is_the_in_memory_fit_of_its_training_scenarios(dataset: Path) -> None:
    reader = DatasetReader(dataset)
    splits = splits_of(reader)
    priors = fit_service_priors(reader, splits, fallback_policy="unavailable")
    names = {int(n["network_idx"]): str(n["network_id"]) for n in reader.manifest.networks}
    samples = []
    for sc in reader.scenarios(sorted(ids_of(splits, "train"))):
        assert sc.v is not None
        samples.append((names[split_scenario_id(sc.scenario_id)[0]], reader.state_model(sc), sc.v))
    in_memory = fit_service_priors_from_samples(
        samples, fallback_policy="unavailable", splits_digest=priors.provenance.splits_digest
    )
    assert in_memory == priors
    assert {n for (n, _), _ in priors.per_service} == {"t/feeder", "t/reg"}


def test_an_invalid_dataset_fit_is_refused(dataset: Path) -> None:
    reader = DatasetReader(dataset)
    splits = splits_of(reader)
    with pytest.raises(ValueError, match="train_split"):
        fit_service_priors(reader, splits, train_split="training")
    with pytest.raises(ValueError, match="batch_size"):
        fit_service_priors(reader, splits, batch_size=0)
    with pytest.raises(ValueError, match="p_std_floor_w"):
        fit_service_priors(reader, splits, p_std_floor_w=-1.0)
    no_train = splits_of(reader, dict.fromkeys(SPLIT_OF_S, "test"))
    with pytest.raises(ValueError, match="no training observation"):
        fit_service_priors(reader, no_train)
