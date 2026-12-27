"""Tests for the state-estimation view: the allow-list of what an estimator sees, its bundle read
without the dataset, and the invariance of every sample to order, batching, workers, merges and
the dataset's private data."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import shutil
import subprocess
import sys
import textwrap
import types
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.merge import merge
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.splits import make_splits
from gridfm_datakit_distr.measurements.types import SampleKey
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.views.state_estimation import (
    ASSUMPTIONS,
    BUNDLE_FORMAT_VERSION,
    DIGEST_KEYS,
    MANIFEST_FILE,
    OBSERVATIONS_FILE,
    RealizationDigest,
    StateEstimationDataset,
    StateEstimationSample,
    export_dsse_bundle,
    iter_estimates_parquet,
    load_dsse_bundle,
    read_estimates_parquet,
    to_pyg_data,
    write_estimates_parquet,
)
from tests.circuits import write_circuit
from tests.test_executor import CONFIG, catalog
from tests.test_measurement_dataset import LV_REGULATED, NETWORK, STUDY, generation_config

FORBIDDEN = (
    "p0_pu", "q0_pu", "e_s_pu", "source_e", "v_true", "clean_values", "noise_values", "s_drawn",
    "seed", "opf", "bad_data_mask", "simulation",
)  # fmt: skip
"""Names of truth, seeds and private fields: none may name anything an estimator receives."""
ALLOWED_FIELDS = (
    "key", "network", "layout", "observation", "prior_flags", "reference", "assumptions",
)  # fmt: skip


def lv_dataset(root: Path) -> Path:
    """A dataset of the LV feeder behind an on-load tap changer: several network states per
    variant."""
    write_circuit(root / "src" / "lvreg", LV_REGULATED)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    network = Network(id=NETWORK, source="src", master="lvreg/master.dss")
    cat = Catalog(sources={"src": source}, networks={NETWORK: network})
    generate(generation_config("t/*", controls={"tap_jitter_steps": 1}), root / "out",
             catalog=cat, root=root)  # fmt: skip
    return root / "out"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return lv_dataset(tmp_path_factory.mktemp("se_view"))


@pytest.fixture(scope="module")
def bundle(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return export_dsse_bundle(
        StateEstimationDataset(dataset, STUDY), tmp_path_factory.mktemp("se_bundle") / "b"
    )


def arrays_of(samples: list[Any]) -> dict[str, Any]:
    """Every numeric array of ``samples``, by ``<position>/<name>`` (numpy alone: it also runs
    in a fresh interpreter)."""
    out = {}
    for i, s in enumerate(samples):
        net, obs = s.network, s.observation
        out |= {f"{i}/{name}": getattr(obs, name) for name in ("z", "sigma", "present",
                                                              "sensor_online")}  # fmt: skip
        out |= {f"{i}/{name}": getattr(net, name) for name in ("base_v", "nominal_v",
                "source_nodes", "grounded_nodes", "pd_element_indices")}  # fmt: skip
        out[f"{i}/prior_flags"] = s.prior_flags
        out |= {f"{i}/y_{p}": getattr(net.y_state, p) for p in ("data", "indices", "indptr")}
        out |= {f"{i}/yprim{j}": y for j, y in enumerate(net.pd_yprims)}
    return out


def fingerprint(sample: StateEstimationSample) -> str:
    """SHA-256 of everything an estimator receives in ``sample``."""
    digest = hashlib.sha256()
    net = sample.network
    names = (net.node_buses, net.node_conductors, net.node_opendss_names, net.pd_element_names,
             net.pd_element_classes, net.pd_terminals, net.allowed_device_branches,
             net.unit_connections)  # fmt: skip
    text = (repr(sample.key), sample.layout.digest(), sample.reference, sample.assumptions, names)
    digest.update(repr(text).encode())
    for name, array in sorted(arrays_of([sample]).items()):
        digest.update(f"{name}:{array.dtype}:{array.shape}".encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def fingerprints(root: str, batch_size: int, shuffle_seed: int | None) -> dict[str, str]:
    """``repr(key) -> fingerprint`` of a dataset's samples, read by a worker of its own."""
    data = StateEstimationDataset(root, STUDY, batch_size=batch_size)
    samples = data.observations(shuffle=shuffle_seed is not None, shuffle_seed=shuffle_seed or 0)
    return {repr(s.key): fingerprint(s) for s in samples}


def walk(value: Any, path: str = "sample") -> Iterator[tuple[str, Any]]:
    """Every object reachable from ``value`` through dataclass fields and containers."""
    yield path, value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            yield from walk(getattr(value, f.name), f"{path}.{f.name}")
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from walk(v, f"{path}[{k!r}]")
    elif isinstance(value, list | tuple):
        for i, v in enumerate(value):
            yield from walk(v, f"{path}[{i}]")


def json_keys(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from json_keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from json_keys(v)


def files_of(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_sample_holds_the_allow_list_alone(dataset: Path) -> None:
    data = StateEstimationDataset(dataset, STUDY)
    samples = list(data.observations())
    assert len(samples) == data.study_report().n_eligible == len(data.scenario_ids) > 0
    assert tuple(f.name for f in dataclasses.fields(StateEstimationSample)) == ALLOWED_FIELDS
    for sample in samples:
        assert sample.assumptions == ASSUMPTIONS
        assert sample.reference == "source_phase_a"
        assert sample.prior_flags.tolist() == [c.is_prior for c in sample.layout.channels]
        for path, value in walk(sample):
            leaf = path.rsplit(".", 1)[-1]
            assert not any(word in leaf for word in FORBIDDEN), path
            assert not isinstance(value, DatasetReader | Path), path
            if isinstance(value, np.ndarray):
                assert not value.flags.writeable, path
        assert str(dataset) not in repr(sample)


def test_each_tap_state_has_its_own_admittances(dataset: Path) -> None:
    samples = list(StateEstimationDataset(dataset, STUDY).observations())
    by_state = {(s.layout.variant_id, s.layout.state_id): s for s in samples}
    for s in samples:  # the samples of a state share its network data
        assert s.network is by_state[(s.layout.variant_id, s.layout.state_id)].network
    variant = samples[0].layout.variant_id
    states = [s for (v, _), s in by_state.items() if v == variant]
    assert len(states) >= 2
    a, b = states[0].network, states[1].network
    assert (a.y_state != b.y_state).nnz > 0
    assert any(not np.array_equal(x, y) for x, y in zip(a.pd_yprims, b.pd_yprims, strict=True))
    assert a.pd_element_names == b.pd_element_names


def mutate(root: Path, table: str, columns: dict[str, Any]) -> None:
    """Rewrite ``columns`` of every part of ``table``: ``f(column) -> column``."""
    for part in sorted((root / table).glob("part-*.parquet")):
        data = pq.read_table(part)
        for name, f in columns.items():
            at = data.schema.get_field_index(name)
            field = data.schema.field(at)
            data = data.set_column(at, field, f(data[name]).cast(field.type))
        pq.write_table(data, part)


def scaled(factor: float, offset: float = 0.0) -> Any:
    return lambda c: pc.add(pc.multiply(pc.cast(c, pa.float64()), factor), offset)


def test_private_data_does_not_reach_the_estimator(dataset: Path, tmp_path: Path) -> None:
    """Unit powers, source voltages, seeds and solver diagnostics changed in a copy of the
    dataset: the samples and the bundle stay byte for byte the same. A changed stored voltage
    (what the meters read) changes them: the comparison can fail."""
    original = StateEstimationDataset(dataset, STUDY)
    before = {repr(s.key): fingerprint(s) for s in original.observations()}
    reference = export_dsse_bundle(original, tmp_path / "reference")
    copy = tmp_path / "copy"
    shutil.copytree(dataset, copy)
    mutate(copy, "scenarios/loads", {"p_w": scaled(1.7, 3.0), "q_var": scaled(-0.5)})
    mutate(copy, "scenarios/der", {name: scaled(0.3, 1.0) for name in ("p_w", "q_var",
           "p_avail_w", "s_rated_va")})  # fmt: skip
    mutate(copy, "scenarios/scenario_meta", {
        "seed": lambda c: pc.bit_wise_xor(c, pa.scalar(12345, c.type)), "source_v_pu": scaled(1.05),
        "source_u2": scaled(0.0, 0.02), "source_u2_angle_rad": scaled(0.0, 1.0),
        "profile_time_s": scaled(2.0, 60.0), "der_penetration": scaled(0.0, 0.9),
        "pf_iterations": lambda c: pc.add(c, 7), "residual_rel": scaled(10.0),
        "t_solve_s": scaled(3.0), "pf_message": lambda c: pa.array(["x"] * len(c), c.type),
    })  # fmt: skip
    mutated = StateEstimationDataset(copy, STUDY)
    records = {r.key: r for r in original.reference_records()}
    changed = [r for r in mutated.reference_records() if r.s_drawn != records[r.key].s_drawn]
    assert changed  # the truth moved
    assert {repr(s.key): fingerprint(s) for s in mutated.observations()} == before
    assert files_of(export_dsse_bundle(mutated, tmp_path / "mutated")) == files_of(reference)
    measured = tmp_path / "measured"
    shutil.copytree(dataset, measured)
    mutate(measured, "scenarios/node_results", {"v_re": scaled(1.001)})
    control = export_dsse_bundle(StateEstimationDataset(measured, STUDY), tmp_path / "control")
    assert files_of(control)[OBSERVATIONS_FILE] != files_of(reference)[OBSERVATIONS_FILE]


def test_the_bundle_names_no_truth(bundle: Path, dataset: Path) -> None:
    files = files_of(bundle)
    assert MANIFEST_FILE in files
    assert OBSERVATIONS_FILE in files
    assert not [name for name in files if name.endswith(".tmp")]
    names: list[str] = []
    for name, content in files.items():
        assert str(dataset).encode() not in content, name  # no path to the dataset
        if name.endswith(".json"):
            names += json_keys(json.loads(content))
        elif name.endswith(".parquet"):
            schema = pq.read_schema(bundle / name)
            names += schema.names + [k.decode() for k in (schema.metadata or {})]
        elif name.endswith(".npz"):
            with np.load(bundle / name, allow_pickle=False) as arrays:
                names += arrays.files
    assert names
    leaks = sorted({n for n in names if any(word in n.lower() for word in FORBIDDEN)})
    assert not leaks
    manifest = json.loads(files[MANIFEST_FILE])
    assert manifest["bundle_format_version"] == BUNDLE_FORMAT_VERSION
    assert manifest["public_study_digest"] == STUDY.public_study_digest()
    assert (
        manifest["realization_digest"] == StateEstimationDataset(dataset, STUDY).realization_digest
    )
    assert manifest["n_samples"] == pq.ParquetFile(bundle / OBSERVATIONS_FILE).metadata.num_rows > 0
    assert "sample_keys" not in manifest  # the keys are in the observations alone
    for private in (STUDY.study_digest(), STUDY.placement_digest()):  # digests over the seed
        assert not [name for name, content in files.items() if private.encode() in content]


def test_the_seed_changes_the_private_digest_alone(dataset: Path, tmp_path: Path) -> None:
    """The bundle names the study by a digest without the seed: a low-entropy seed cannot be
    found by trial from it. The private report still tells the two studies apart, and the
    bundles' realization digests (their observations differ)."""
    reseeded = STUDY.with_updates(seed=STUDY.seed + 1)
    manifests, reports = [], []
    for name, study in (("a", STUDY), ("b", reseeded)):
        data = StateEstimationDataset(dataset, study)
        out = export_dsse_bundle(data, tmp_path / name)
        manifests.append(json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8")))
        reports.append(data.study_report())
    assert reports[0].study_digest != reports[1].study_digest
    assert reports[0].placement_digest != reports[1].placement_digest
    assert manifests[0]["public_study_digest"] == manifests[1]["public_study_digest"]
    assert manifests[0]["study_report"] == manifests[1]["study_report"]
    assert manifests[0]["realization_digest"] != manifests[1]["realization_digest"]
    for manifest in manifests:
        assert not {"seed", "study_digest", "placement_digest"} & set(manifest["study_report"])


def test_a_bundle_loads_in_a_fresh_process_without_the_dataset(
    dataset: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "dataset"
    shutil.copytree(dataset, copy)
    data = StateEstimationDataset(copy, STUDY)
    samples = list(data.observations())
    out = export_dsse_bundle(data, tmp_path / "bundle")
    del data
    shutil.move(copy, tmp_path / "gone")  # the dataset is no longer where it was
    source = textwrap.dedent(inspect.getsource(arrays_of))
    code = (
        "from __future__ import annotations\n"
        + source
        + textwrap.dedent("""
        import json, sys
        import numpy as np
        from gridfm_datakit_distr.views.state_estimation import load_dsse_bundle
        _, samples = load_dsse_bundle(sys.argv[1])
        np.savez(sys.argv[2], **arrays_of(samples))
        print(json.dumps({"keys": [repr(s.key) for s in samples],
                          "layouts": [s.layout.digest() for s in samples],
                          "engine": sorted({"opendssdirect", "casadi"} & set(sys.modules))}))
    """)
    )
    found = subprocess.run(
        [sys.executable, "-c", code, str(out), str(tmp_path / "arrays.npz")],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert found.returncode == 0, found.stderr
    loaded = json.loads(found.stdout)
    assert loaded["keys"] == [repr(s.key) for s in samples]
    assert loaded["layouts"] == [s.layout.digest() for s in samples]
    assert loaded["engine"] == []
    expected = arrays_of(samples)
    with np.load(tmp_path / "arrays.npz") as arrays:
        assert sorted(arrays.files) == sorted(expected)
        for name, array in expected.items():
            assert arrays[name].dtype == array.dtype, name
            assert arrays[name].tobytes() == np.ascontiguousarray(array).tobytes(), name
    _, again = load_dsse_bundle(out)  # in this process too, field by field
    assert [fingerprint(s) for s in again] == [fingerprint(s) for s in samples]


def test_order_batches_and_workers_do_not_change_a_sample(dataset: Path) -> None:
    data = StateEstimationDataset(dataset, STUDY, batch_size=5)
    serial = [(repr(s.key), fingerprint(s)) for s in data.observations()]
    expected = dict(serial)
    order = [k for k, _ in serial]
    for seed in (1, 2):
        samples = data.observations(shuffle=True, shuffle_seed=seed)
        shuffled = [(repr(s.key), fingerprint(s)) for s in samples]
        assert dict(shuffled) == expected
        assert [k for k, _ in shuffled] != order
        again = [repr(s.key) for s in data.observations(shuffle=True, shuffle_seed=seed)]
        assert again == [k for k, _ in shuffled]
    for size in (1, 3, 16):
        batches = list(data.iter_batches(batch_size=size))
        assert [len(b) for b in batches[:-1]] == [size] * (len(batches) - 1)
        assert [(repr(s.key), fingerprint(s)) for b in batches for s in b] == serial
    jobs = [(str(dataset), 1, None), (str(dataset), 3, 7), (str(dataset), 16, 11)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert all(r == expected for r in pool.map(fingerprints, *zip(*jobs, strict=True)))
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        assert all(r == expected for r in pool.map(fingerprints, *zip(*jobs, strict=True)))


def test_a_merge_keeps_every_sample(tmp_path: Path) -> None:
    """Merged with another network, a network's scenarios are renumbered; its samples, found by
    key, stay bit for bit the same."""
    cat = catalog(tmp_path)
    inputs = []
    for name, network in (("a", "t/reg"), ("b", "t/feeder")):
        config = {**CONFIG, "dataset_name": name, "networks": {"include": [network]}}
        generate(GenerationConfig.model_validate(config), tmp_path / name, catalog=cat,
                 root=tmp_path)  # fmt: skip
        inputs.append(tmp_path / name)
    merge(inputs, tmp_path / "merged")
    study = STUDY.with_updates(services={"share": 0.5})
    merged = StateEstimationDataset(tmp_path / "merged", study)
    found = {s.key: fingerprint(s) for s in merged.observations()}
    ids = {r.key: r.scenario_id for r in merged.reference_records()}
    renumbered = 0
    for root in inputs:
        part = StateEstimationDataset(root, study)
        assert part.dataset_digest != merged.dataset_digest  # its estimates name its dataset
        mine = {s.key: fingerprint(s) for s in part.observations()}
        assert mine
        assert all(found[k] == f for k, f in mine.items())
        renumbered += sum(ids[r.key] != r.scenario_id for r in part.reference_records())
    assert renumbered
    assert len(found) == merged.study_report().n_eligible


def test_splits_select_the_samples(dataset: Path) -> None:
    table = make_splits(dataset, allow_empty=True)
    train = StateEstimationDataset(dataset, STUDY, table, split="train")
    every = StateEstimationDataset(dataset, STUDY)
    assert set(train.scenario_ids) < set(every.scenario_ids)
    assert {s.key for s in train.observations()} < {s.key for s in every.observations()}
    report = train.study_report()
    assert (report.split, report.n_total) == ("train", len(train.scenario_ids))
    assert (
        report.split_digest
        == StateEstimationDataset(dataset, STUDY, table, split="train").split_digest
    )
    val = StateEstimationDataset(dataset, STUDY, table, split="val")
    assert report.split_digest not in (None, val.split_digest)
    assert every.study_report().split_digest is None


def test_a_bundle_is_never_overwritten(dataset: Path, tmp_path: Path) -> None:
    data = StateEstimationDataset(dataset, STUDY)
    (tmp_path / "empty").mkdir()
    out = export_dsse_bundle(data, tmp_path / "empty")  # an empty directory will do
    before = files_of(out)
    with pytest.raises(FileExistsError, match="never overwritten"):
        export_dsse_bundle(data, out)
    assert files_of(out) == before
    (tmp_path / "file").write_text("x")
    with pytest.raises(FileExistsError):
        export_dsse_bundle(data, tmp_path / "file")


def test_a_bundle_of_another_format_or_layout_is_refused(bundle: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(bundle, copy)
    manifest = json.loads((copy / MANIFEST_FILE).read_text())
    (copy / MANIFEST_FILE).write_text(json.dumps({**manifest, "bundle_format_version": "0.9"}))
    with pytest.raises(ValueError, match=r"bundle format '0\.9'"):
        load_dsse_bundle(copy)
    (copy / MANIFEST_FILE).write_text(json.dumps(manifest))
    stem, entry = next(iter(manifest["network_state_files"].items()))
    layout_file = copy / "states" / f"{stem}.layout.json"
    meta = json.loads(layout_file.read_text())
    meta["layout"]["channels"][0]["sign"] = -1.0
    layout_file.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        load_dsse_bundle(copy)
    entry["layout_sha256"] = hashlib.sha256(layout_file.read_bytes()).hexdigest()
    (copy / MANIFEST_FILE).write_text(json.dumps(manifest))  # a manifest made to match
    with pytest.raises(ValueError, match="does not match its digest"):
        load_dsse_bundle(copy)


def test_estimates_round_trip_and_stale_ones_are_refused(bundle: Path, tmp_path: Path) -> None:
    manifest, samples = load_dsse_bundle(bundle)
    rng = np.random.default_rng(0)
    rows = [
        (s.key, "ok", rng.normal(size=s.network.n_nodes) + 1j * rng.normal(size=s.network.n_nodes),
         float(i))
        for i, s in enumerate(samples)
    ]  # fmt: skip
    rows[1] = (rows[1][0], "not_converged", None, None)
    path = write_estimates_parquet(iter(rows), tmp_path / "est.parquet", bundle_manifest=manifest)
    assert not list(tmp_path.glob(".*.tmp"))
    digests = {"expected_public_study_digest": manifest["public_study_digest"],
               "expected_dataset_digest": manifest["dataset_manifest_digest"]}  # fmt: skip
    realization = {"expected_realization_digest": manifest["realization_digest"]}
    back = read_estimates_parquet(path, **digests, **realization)
    assert [(k, st, t) for k, st, _, t in back] == [(k, st, t) for k, st, _, t in rows]
    for (_, _, v, _), (_, _, w, _) in zip(back, rows, strict=True):
        assert (v is None and w is None) or (
            v is not None and w is not None and v.tobytes() == w.tobytes()
        )
    for name in [*digests, *realization]:
        with pytest.raises(ValueError, match="another study, dataset or realization"):
            read_estimates_parquet(path, **{name: "0" * 64})
    plain = write_estimates_parquet(rows, tmp_path / "plain.parquet")
    assert len(read_estimates_parquet(plain, **digests)) == len(rows)  # no digests to check
    with pytest.raises(ValueError, match="without a realization_digest"):
        read_estimates_parquet(plain, **realization)  # but its observations must be named
    key = SampleKey(NETWORK, 0, 0, "stream", 0, 0)
    one = write_estimates_parquet([(key, "ok", np.array([1 + 2j, 3 - 4j]), None)], tmp_path / "o")
    table = pq.read_table(one)
    for name, value in (("node_idx", [[1, 0]]), ("v_re", [[3.0, 1.0]]), ("v_im", [[-4.0, 2.0]])):
        at = table.schema.get_field_index(name)
        table = table.set_column(
            at, table.schema.field(at), pa.array(value, table.schema.field(at).type)
        )
    pq.write_table(table, tmp_path / "permuted.parquet")
    ((_, _, v, _),) = read_estimates_parquet(tmp_path / "permuted.parquet")
    assert v is not None
    assert v.tolist() == [1 + 2j, 3 - 4j]
    at = table.schema.get_field_index("node_idx")
    table = table.set_column(at, table.schema.field(at), pa.array([[0, 0]], pa.list_(pa.int32())))
    pq.write_table(table, tmp_path / "twice.parquet")
    with pytest.raises(ValueError, match=r"each node 0\.\.n-1 once"):
        read_estimates_parquet(tmp_path / "twice.parquet")


def test_the_realization_digest_names_the_observations(dataset: Path, bundle: Path) -> None:
    """One digest per realization: the same study gives it again, after a shuffled pass too,
    and it is a function of what the bundle holds alone (its samples give it again). Another
    seed, under the same seedless study digest, gives another."""
    data = StateEstimationDataset(dataset, STUDY, batch_size=3, cache_size=1)
    list(data.observations(shuffle=True, shuffle_seed=5))  # a shuffled pass names no order
    digest = data.realization_digest
    assert digest == StateEstimationDataset(dataset, STUDY).realization_digest
    _, samples = load_dsse_bundle(bundle)
    again = RealizationDigest()
    for sample in samples:
        again.add(sample.key, sample.reference, sample.observation)
    assert again.hexdigest() == digest
    reseeded = STUDY.with_updates(seed=STUDY.seed + 1)
    assert reseeded.public_study_digest() == STUDY.public_study_digest()
    assert StateEstimationDataset(dataset, reseeded).realization_digest != digest


def test_estimates_of_another_realization_are_refused(
    dataset: Path, bundle: Path, tmp_path: Path
) -> None:
    """Estimates made from one run of a study are refused for a run under another seed, which
    the seedless study digest does not tell apart; at the call, before a row is read."""
    manifest, samples = load_dsse_bundle(bundle)
    rows = [(s.key, "ok", np.ones(s.network.n_nodes, np.complex128), None) for s in samples]
    path = write_estimates_parquet(rows, tmp_path / "e.parquet", bundle_manifest=manifest)
    data = StateEstimationDataset(dataset, STUDY)
    expected = {
        "expected_public_study_digest": STUDY.public_study_digest(),
        "expected_dataset_digest": data.dataset_digest,
        "expected_realization_digest": data.realization_digest,
    }
    assert [k for k, *_ in read_estimates_parquet(path, **expected)] == [s.key for s in samples]
    other = StateEstimationDataset(dataset, STUDY.with_updates(seed=STUDY.seed + 1))
    assert other.config.public_study_digest() == expected["expected_public_study_digest"]
    stale = {**expected, "expected_realization_digest": other.realization_digest}
    for read in (read_estimates_parquet, iter_estimates_parquet):
        with pytest.raises(ValueError, match="another study, dataset or realization"):
            read(path, **stale)
    partial = {k: manifest[k] for k in DIGEST_KEYS if k != "realization_digest"}
    with pytest.raises(ValueError, match="has no realization_digest"):
        write_estimates_parquet(rows, tmp_path / "x.parquet", bundle_manifest=partial)
    assert not (tmp_path / "x.parquet").exists()


def test_the_report_does_not_depend_on_the_pass(dataset: Path) -> None:
    """The report keeps counts of each variant's first network state, not the state: a cache
    of one state, a shuffled order and small batches give the same report."""
    reports = []
    for cache_size, batch_size, shuffle in ((1, 2, True), (64, 64, False)):
        data = StateEstimationDataset(dataset, STUDY, batch_size=batch_size, cache_size=cache_size)
        list(data.observations(shuffle=shuffle, shuffle_seed=3))
        reports.append(data.study_report())
    assert reports[0] == reports[1]
    assert sum(reports[0].installed_services_by_network.values()) > 0
    assert reports[0].exclusions_by_reason == reports[1].exclusions_by_reason


def test_the_pyg_form_holds_estimator_inputs_alone(
    bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, samples = load_dsse_bundle(bundle)
    sample = samples[0]
    monkeypatch.setitem(sys.modules, "torch", None)  # not installed
    with pytest.raises(ImportError, match="pip install torch torch-geometric"):
        to_pyg_data(sample)

    class Data:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    torch = types.SimpleNamespace(
        float64=np.float64, long=np.int64, bool=np.bool_, as_tensor=np.asarray
    )
    geometric = types.ModuleType("torch_geometric.data")
    geometric.Data = Data  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_geometric", types.ModuleType("torch_geometric"))
    monkeypatch.setitem(sys.modules, "torch_geometric.data", geometric)
    data = to_pyg_data(sample)
    net, obs = sample.network, sample.observation
    tensors = ["x", "edge_index", "edge_attr", "z", "sigma", "present", "sensor_online"]
    assert sorted(vars(data)) == sorted([*tensors, "prior_flags", "sample_key"])
    assert data.sample_key == sample.key
    assert data.x.shape == (net.n_nodes, 10)
    np.testing.assert_array_equal(data.x[:, 0], net.nominal_v)
    assert (data.x[:, 2:8].sum(axis=1) == 1).all()  # one conductor class each
    assert data.x[net.source_nodes, 8].all()
    assert data.x[:, 8].sum() == net.source_nodes.size
    coo = net.y_state.tocoo()
    np.testing.assert_array_equal(data.edge_index, np.vstack([coo.row, coo.col]))
    np.testing.assert_array_equal(data.edge_attr[:, 0] + 1j * data.edge_attr[:, 1], coo.data)
    for name in ("z", "sigma", "present", "sensor_online"):
        np.testing.assert_array_equal(getattr(data, name), getattr(obs, name))
