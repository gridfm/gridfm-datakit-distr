"""Tests for the measurements of a dataset's stored states: streaming, caching, ineligible
scenarios, refused datasets, and the operators against OpenDSS."""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig
from gridfm_datakit_distr.io.reader import DatasetReader
from gridfm_datakit_distr.io.splits import SPLITS, make_splits
from gridfm_datakit_distr.measurements.config import MeasurementConfig
from gridfm_datakit_distr.measurements.dataset import (
    MeasurementStreamer,
    ScenarioMeasurementRecord,
    check_measurement_schema,
)
from gridfm_datakit_distr.measurements.operators import (
    align_reference_frame,
    compile_operators,
    reconcile_service_power,
)
from gridfm_datakit_distr.measurements.types import (
    ChannelSpec,
    MeasurementLayout,
    SampleKey,
    SensorSpec,
)
from gridfm_datakit_distr.model.electrical import ElectricalModel
from gridfm_datakit_distr.model.ids import split_scenario_id
from gridfm_datakit_distr.networks.catalog import ArchivesSource, Catalog, Network
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.state_estimation.wls import solve_wls_dense
from tests.circuits import VARIANT_FEEDER, write_circuit

NETWORK = "t/lvreg"
LV_REGULATED = {
    "master.dss": VARIANT_FEEDER["master.dss"].replace(
        "Rneut=1 Xneut=0\n",
        "Rneut=1 Xneut=0\n"
        # ganged taps on the 0.4 kV winding: 120 V on the relay is 230.9 V phase to neutral
        "New RegControl.ct transformer=t winding=2 vreg=122 band=2 ptratio=1.9245\n",
    )
}
"""The four-wire LV feeder of the variant tests behind an on-load tap changer."""
STUDY = MeasurementConfig.model_validate(
    {"study": "stream", "services": {"share": 1.0}, "noise": {"sensor_dropout": 0.2}}
)
SERVICE_REL = 1e-6
"""Nodal power operator against the units' own powers: the stored power flow's residual."""


def generation_config(network_id: str, **scenarios: Any) -> GenerationConfig:
    return GenerationConfig.model_validate(
        {
            "dataset_name": "d",
            "networks": {"include": [network_id]},
            "variants": {"n_variants": 2},
            "pv": {"penetration": 0.5},
            "scenarios": {"n_scenarios_per_variant": 6, **scenarios},
            "settings": {"seed": 11, "chunk_size": 3, "num_processes": 1},
        }
    )


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("measurements")
    write_circuit(root / "src" / "lvreg", LV_REGULATED)
    source = ArchivesSource(
        kind="archives", id="src", title="test", homepage="-", license="CC0-1.0",
        citation="-", archives={},
    )  # fmt: skip
    network = Network(id=NETWORK, source="src", master="lvreg/master.dss")
    catalog = Catalog(sources={"src": source}, networks={NETWORK: network})
    config = generation_config("t/*", controls={"tap_jitter_steps": 1})
    generate(config, root / "out", catalog=catalog, root=root)
    return root / "out"


def copy_of(dataset: Path, tmp_path: Path) -> Path:
    copy = tmp_path / "d"
    shutil.copytree(dataset, copy)
    return copy


def check_services(reader: DatasetReader, record: ScenarioMeasurementRecord) -> int:
    """Each service meter's clean power against its units' (:func:`reconcile_service_power`);
    returns how many services have DER."""
    assert record.bundle is not None
    assert record.simulation is not None
    assert record.v_true is not None
    assert record.s_drawn is not None
    model = reader.model_at(record.variant_id, record.state_id)
    clean = dict(zip(record.bundle.layout.channel_ids, record.simulation.clean_values, strict=True))
    for service in record.bundle.services:
        meter = f"service_meter@{service.service_id}"
        expected = reconcile_service_power(model, service, record.s_drawn, record.v_true)
        got = complex(clean[f"{meter}/p_service"], clean[f"{meter}/q_service"])
        assert abs(got - expected) <= SERVICE_REL * abs(expected), (meter, got, expected)
    return sum(service.has_der for service in record.bundle.services)


def test_every_stored_state_is_measured(dataset: Path) -> None:
    """Every scenario, by id, batch after batch: its key, its observations of the clean readings
    at the stored voltages in the study's frame, the service powers of its units, and the
    stream's counts."""
    reader = DatasetReader(dataset)
    streamer = MeasurementStreamer(reader, STUDY)
    records = list(streamer.stream(batch_size=4))
    assert [r.scenario_id for r in records] == sorted(reader.meta["scenario_id"].to_pylist())
    assert all(r.eligible and r.skip_reason is None for r in records)
    with_der = 0
    for r in records:
        assert r.bundle is not None
        assert r.observation is not None
        assert r.simulation is not None
        assert r.v_true is not None
        _, k, s = split_scenario_id(r.scenario_id)
        assert r.key == SampleKey(NETWORK, k, s, "stream", 0, 0)
        layout = r.bundle.layout
        assert (layout.variant_id, layout.state_id) == (r.variant_id, r.state_id)
        assert r.observation.layout_digest == layout.digest()
        assert r.observation.channel_ids == layout.channel_ids
        assert [h.element_name for h in r.bundle.heads] == ["Transformer.t"]
        assert len(r.bundle.services) == r.bundle.eligible_services > 0
        clean, present = r.simulation.clean_values, r.observation.present
        np.testing.assert_allclose(
            r.observation.z[present], (clean + r.simulation.noise_values)[present], rtol=1e-15
        )
        model = reader.model_at(r.variant_id, r.state_id)
        in_frame = align_reference_frame(model, r.v_true, STUDY.reference)
        np.testing.assert_allclose(clean, r.bundle.operators.evaluate(in_frame), rtol=0, atol=0)
        # magnitudes and powers alone: the turn changes them by round-off, which a nodal
        # current (a small difference of large terms) amplifies
        np.testing.assert_allclose(clean, r.bundle.operators.evaluate(r.v_true), rtol=1e-10)
        with_der += check_services(reader, r)
        assert not r.v_true.flags.writeable
        with pytest.raises(TypeError):
            r.s_drawn[0] = 0j  # type: ignore[index]
    assert with_der  # PV export is read too
    summary = streamer.summary
    assert summary.scenarios == summary.eligible == len(records)
    assert not summary.skipped
    outages = [out for r in records if r.simulation for _, out in r.simulation.sensor_dropped]
    assert summary.sensors_installed == len(outages)
    assert summary.sensors_online == outages.count(False)
    assert 0 < summary.sensors_online < summary.sensors_installed
    assert summary.channels_present == sum(
        int(r.observation.present.sum()) for r in records if r.observation
    )


def test_each_tap_state_compiles_apart(dataset: Path) -> None:
    """One cache entry per network state; the scenarios of a state share it; two tap positions
    of a variant give one placement but other head currents and powers at the same voltages."""
    reader = DatasetReader(dataset)
    streamer = MeasurementStreamer(reader, STUDY)
    records = list(streamer.stream())
    digest = STUDY.placement_digest()
    states = {(r.variant_id, r.state_id) for r in records}
    assert {key for key, _ in streamer.cache.items()} == {(v, s, digest) for v, s in states}
    by_state: dict[tuple[str, str | None], Any] = {}
    for r in records:
        assert r.bundle is by_state.setdefault((r.variant_id, r.state_id), r.bundle)
    variant = records[0].variant_id
    (state_a, a), (state_b, b), *_ = [(s, x) for (v, s), x in by_state.items() if v == variant]
    assert state_a != state_b
    assert a.layout.channels == b.layout.channels
    v = records[0].v_true
    assert v is not None
    h_a, h_b = a.operators.evaluate(v), b.operators.evaluate(v)
    head = [i for i, c in enumerate(a.layout.channels) if c.sensor_id.startswith("head_scada@")]
    kinds = {a.layout.channels[i].kind for i in head}
    assert kinds == {"v_mag", "i_mag", "p_terminal", "q_terminal"}
    for i in head:
        channel = a.layout.channels[i]
        if channel.kind != "v_mag" and abs(h_a[i]) > 1.0:
            assert abs(h_a[i] - h_b[i]) > 1e-3 * abs(h_a[i]), channel.channel_id
    model = reader.model_at(variant, state_a)
    with pytest.raises(ValueError, match="variant index 1 is not that of"):
        streamer.compile_state(model, variant_idx=1, state_id=state_a)


def every_terminal_current(model: ElectricalModel) -> MeasurementLayout:
    """A line sensor on each enabled line and transformer reading the current phasor of every
    conductor of every terminal."""
    sensors, channels = [], []
    for e in model.pd_elements():
        if e.element_class not in ("line", "transformer"):
            continue
        sensor = f"line_sensor@{e.name}"
        mine = [
            ChannelSpec(
                f"{sensor}/{kind}/t{t}c{k}",
                sensor,
                kind,
                "A",
                reference="source_phase_a",
                element_idx=e.idx,
                terminal=t,
                conductor_pos=k,
            )
            for t in range(e.n_terminals)
            for k in range(e.n_conductors)
            for kind in ("i_re", "i_im")
        ]
        sensors.append(SensorSpec(sensor, "line_sensor", e.name, tuple(c.channel_id for c in mine)))
        channels += mine
    return MeasurementLayout(
        model.network_id, model.variant_id, None, "source_phase_a", tuple(sensors), tuple(channels)
    )


def test_a_delta_winding_ground_pad_gets_no_head_current_channel(tmp_path: Path) -> None:
    """The head is a Delta-Wye transformer: its delta terminal's fourth conductor position is a
    pad tied to ground with a Yprim row of zeros, 0 A at every state (a magnitude without
    derivative there). No channel reads it; the three phase currents are read and nonzero."""
    from gridfm_datakit_distr.measurements.placement import (
        build_measurement_layout,
        select_feeder_heads,
    )
    from gridfm_datakit_distr.model.electrical import GROUND
    from gridfm_datakit_distr.networks.prepare import prepare_network

    write_circuit(tmp_path / "src", LV_REGULATED)
    prepared = prepare_network(
        Network(id=NETWORK, source="src", master="master.dss"), root=tmp_path
    )
    model, ctx = prepared.model, prepared.ctx
    heads, _ = select_feeder_heads(model)
    (head,) = heads
    assert model.elements[head.element_idx].terminals[head.terminal][-1] == GROUND
    layout = build_measurement_layout(model, heads=heads, head_channels=("i_mag",))
    assert [c.conductor_pos for c in layout.channels] == [0, 1, 2]
    v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
    assert (compile_operators(model, layout).evaluate(v) > 0.0).all()


def test_terminal_currents_match_opendss(tmp_path: Path) -> None:
    """Line and transformer terminal currents of the compiled operators against
    ``CktElement.Currents()`` of the solved circuit, at the base state and after the tap
    moved: to 1e-9 of the largest current of each element."""
    from gridfm_datakit_distr.engine.context import complex_from_interleaved
    from gridfm_datakit_distr.networks.prepare import prepare_network
    from gridfm_datakit_distr.scenarios.controls import model_at_state

    write_circuit(tmp_path / "src", LV_REGULATED)
    prepared = prepare_network(
        Network(id=NETWORK, source="src", master="master.dss"), root=tmp_path
    )
    ctx = prepared.ctx

    def errors(model: ElectricalModel) -> dict[str, float]:
        """Per element: the largest current error over its largest current."""
        layout = every_terminal_current(model)
        v = ctx.ynode_voltages()[ctx.ynode_positions(n.opendss_node for n in model.nodes)]
        h = compile_operators(model, layout).evaluate(v)
        current = h[0::2] + 1j * h[1::2]
        out, start = {}, 0
        for sensor in layout.sensors:
            ctx.activate_element(sensor.location_id)
            engine = complex_from_interleaved(ctx.api.CktElement.Currents())
            ours = current[start : start + engine.size]
            start += engine.size
            out[sensor.location_id] = float(np.abs(ours - engine).max() / np.abs(engine).max())
        assert start == current.size
        return out

    base = errors(prepared.model)
    assert sorted(base) == ["Line.a", "Line.b", "Line.lat", "Transformer.t"]
    assert max(base.values()) < 1e-9, base
    ctx.command("Set ControlMode=OFF")
    ctx.command("Edit Transformer.t wdg=2 tap=1.025")
    assert ctx.solve().converged
    moved = model_at_state(prepared.model, ctx)
    at_tap = errors(moved)
    assert max(at_tap.values()) < 1e-9, at_tap
    # negative control: the tap moved, and the base state's transformer admittance misreads it
    assert errors(prepared.model)["Transformer.t"] > 1e-4


def unlabel(root: Path, statuses: dict[int, str]) -> None:
    """Give scenarios ``statuses`` without a state or stored voltages, as a power flow without
    a label stores them (an OPF class C scenario's state is its OPF's alone)."""
    ids = pa.array(list(statuses), type=pa.int64())
    for part in sorted((root / "scenarios" / "scenario_meta").glob("part-*.parquet")):
        meta = pq.read_table(part)
        hit = pc.is_in(meta["scenario_id"], ids)
        if not pc.any(hit).as_py():
            continue
        stored = zip(meta["scenario_id"].to_pylist(), meta["pf_status"].to_pylist(), strict=True)
        status = [statuses.get(sid, st) for sid, st in stored]
        for name, column in (
            ("pf_status", pa.array(status, pa.string())),
            ("state_id", pc.if_else(hit, pa.scalar(None, pa.string()), meta["state_id"])),
        ):
            at = meta.schema.get_field_index(name)
            meta = meta.set_column(at, meta.schema.field(at), column)
        pq.write_table(meta, part)
    for part in sorted((root / "scenarios" / "node_results").glob("part-*.parquet")):
        nodes = pq.read_table(part)
        pq.write_table(nodes.filter(pc.invert(pc.is_in(nodes["scenario_id"], ids))), part)


def test_scenarios_without_a_label_are_reported_not_dropped(dataset: Path, tmp_path: Path) -> None:
    copy = copy_of(dataset, tmp_path)
    ids = DatasetReader(copy).meta["scenario_id"].to_pylist()
    failed = {ids[1]: "not_converged", ids[-1]: "error"}
    unlabel(copy, failed)
    streamer = MeasurementStreamer(DatasetReader(copy), STUDY)
    records = {r.scenario_id: r for r in streamer.stream()}
    assert sorted(records) == sorted(ids)
    for sid, status in failed.items():
        r = records[sid]
        assert (r.eligible, r.skip_reason, r.pf_status, r.state_id) == (
            False,
            "pf_not_converged",
            status,
            None,
        )
        assert r.bundle is r.observation is r.simulation is r.v_true is r.s_drawn is None
    assert dict(streamer.summary.skipped) == {"pf_not_converged": 2}
    kept = [r.scenario_id for r in streamer.stream(include_ineligible=False)]
    assert kept == sorted(set(ids) - set(failed))
    assert (streamer.summary.scenarios, streamer.summary.eligible) == (len(ids), len(ids) - 2)


def test_a_lost_unit_row_is_refused(dataset: Path, tmp_path: Path) -> None:
    """A missing ``scenarios/loads`` part or missing rows in it would read as loads drawing
    nothing: the reader's error stops the stream."""
    copy = copy_of(dataset, tmp_path)
    part = sorted((copy / "scenarios" / "loads").glob("*.parquet"))[0]
    pq.write_table(pq.read_table(part).slice(0, 0), part)
    streamer = MeasurementStreamer(DatasetReader(copy), STUDY)
    with pytest.raises(ValueError, match=r"has no scenarios/loads row for \d+ load unit"):
        list(streamer.stream())
    part.unlink()
    with pytest.raises(ValueError, match=rf"incomplete: scenarios/loads/{part.name} is missing"):
        list(MeasurementStreamer(DatasetReader(copy), STUDY).stream())


def test_an_earlier_schema_is_refused(dataset: Path, tmp_path: Path) -> None:
    """A 2.3.0 dataset reads, but stores no output of a network's own PV systems and storage
    units: no measurements of it."""
    copy = copy_of(dataset, tmp_path)
    path = copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["schema_version"] = "2.3.0"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    reader = DatasetReader(copy)
    with pytest.raises(ValueError, match=r"schema 2\.x at least 2\.4\.0, not '2\.3\.0'"):
        MeasurementStreamer(reader, STUDY)


@pytest.mark.parametrize("version", ["1.0.0", "2.3.9", "3.0.0", "2.4", "2.x.0", ""])
def test_unsupported_schema_versions(version: str) -> None:
    with pytest.raises(ValueError, match=r"measurements need a dataset of schema 2\.x"):
        check_measurement_schema(version)


@pytest.mark.parametrize("version", ["2.4.0", "2.5.0", "2.10.1"])
def test_supported_schema_versions(version: str) -> None:
    check_measurement_schema(version)


def test_scenarios_are_selected_by_split_or_id(dataset: Path) -> None:
    reader = DatasetReader(dataset)
    streamer = MeasurementStreamer(reader, STUDY)
    table = make_splits(dataset, allow_empty=True)
    for split in SPLITS:
        mine = table.filter(pc.equal(table["split"], split))["scenario_id"].to_pylist()
        got = [r.scenario_id for r in streamer.stream(splits=table, split=split)]
        assert got == sorted(mine)
    ids = reader.meta["scenario_id"].to_pylist()
    picked = [ids[3], ids[0], ids[7]]
    assert [r.scenario_id for r in streamer.stream(scenario_ids=picked)] == picked
    with pytest.raises(ValueError, match="not both"):
        list(streamer.stream(splits=table, scenario_ids=picked))
    with pytest.raises(ValueError, match="batch_size"):
        list(streamer.stream(batch_size=0))


@pytest.mark.parametrize("policy", ["fail", "fallback_unsynchronized"])
def test_a_lost_phasor_reference(dataset: Path, policy: str) -> None:
    """Every synchronized voltage phasor out: ``fail`` makes the scenario ineligible (its
    observations kept for audit), ``fallback_unsynchronized`` keeps it on no time reference."""
    study = STUDY.with_updates(
        reference="synchronized",
        head={"synchronized_phasor": True},
        noise={"sensor_dropout": 1.0, "phasor_loss_policy": policy},
    )
    streamer = MeasurementStreamer(DatasetReader(dataset), study)
    records = list(streamer.stream())
    assert records
    for r in records:
        assert r.observation is not None
        assert r.simulation is not None
        assert r.simulation.phasor_reference_lost
        assert r.bundle is not None
        assert {c.kind for c in r.bundle.layout.channels} >= {"v_re", "v_im", "i_re", "i_im"}
        if policy == "fail":
            assert (r.eligible, r.skip_reason) == (False, "phasor_reference_lost")
        else:
            assert (r.eligible, r.simulation.effective_reference) == (True, "unsynchronized")
    if policy == "fail":
        assert streamer.summary.skipped == {"phasor_reference_lost": len(records)}


# ------------------------------------------------------------- angle reference

PHASORS = STUDY.with_updates(
    head={"synchronized_phasor": True},
    services={"share": 1.0, "synchronized_phasor": True},
    noise={"sensor_dropout": 0.0},
)
"""Voltage and current phasors at the head, voltage phasors at every service."""
PHASOR_KINDS = frozenset({"v_re", "v_im", "i_re", "i_im"})
FIT_V = 1e-6
"""Largest error (V) of an estimate from clean readings: the solver's round-off."""


def clean_estimate_error(
    reader: DatasetReader, record: ScenarioMeasurementRecord, reference: str
) -> float | None:
    """Max ``|V_est - V_true|`` (V) of the dense WLS fed the clean readings of the present
    channels, the stored voltages turned into ``reference``; None without an estimate (a sample
    the estimator cannot observe)."""
    obs, simulation, bundle = record.observation, record.simulation, record.bundle
    assert obs is not None
    assert simulation is not None
    assert bundle is not None
    assert record.v_true is not None
    clean = replace(obs, z=np.where(obs.present, simulation.clean_values, 0.0))
    result = solve_wls_dense(bundle.network_data, bundle.layout, clean, reference=reference)
    if result.v_est is None:
        return None
    model = reader.model_at(record.variant_id, record.state_id)
    truth = align_reference_frame(model, record.v_true, reference)
    return float(np.abs(result.v_est - truth).max())


@pytest.mark.parametrize(
    "reference", ["synchronized", "source_phase_a", "source_phase_b", "source_phase_c"]
)
def test_phasors_are_read_in_the_declared_frame(dataset: Path, reference: str) -> None:
    """Clean phasors of each frame: the constrained WLS recovers the stored voltages, turned so
    that the reference source phase is real and positive (synchronized: as stored), to
    round-off. The stored source phase a is not at angle 0: every source frame needs the turn."""
    reader = DatasetReader(dataset)
    records = list(MeasurementStreamer(reader, PHASORS.with_updates(reference=reference)).stream())
    assert records
    assert all(r.eligible for r in records)
    errors = [clean_estimate_error(reader, r, reference) for r in records]
    assert all(e is not None and e <= FIT_V for e in errors), errors


def test_phasors_after_dropouts_stay_in_the_declared_frame(dataset: Path) -> None:
    """Sensors out: every sample the estimator can still observe is fitted to round-off."""
    reader = DatasetReader(dataset)
    study = PHASORS.with_updates(reference="source_phase_b", noise={"sensor_dropout": 0.4})
    with_dropouts = 0
    for r in MeasurementStreamer(reader, study).stream():
        assert r.observation is not None
        error = clean_estimate_error(reader, r, "source_phase_b")
        assert error is None or error <= FIT_V
        with_dropouts += error is not None and not r.observation.present.all()
    assert with_dropouts > 0


def test_a_fallback_keeps_no_reading_of_the_lost_frame(dataset: Path) -> None:
    """The head's synchronized phasors out, services on: the sample falls back to no time
    reference with magnitudes and powers alone, which read the same in the frame its estimator
    pins (source phase a) as in the absolute one."""
    reader = DatasetReader(dataset)
    study = STUDY.with_updates(
        reference="synchronized",
        head={"synchronized_phasor": True},
        noise={"sensor_dropout": 0.5, "phasor_loss_policy": "fallback_unsynchronized"},
    )
    fallen = 0
    for r in MeasurementStreamer(reader, study).stream():
        obs, simulation, bundle = r.observation, r.simulation, r.bundle
        assert obs is not None
        assert simulation is not None
        assert bundle is not None
        assert r.v_true is not None
        if simulation.effective_reference != "unsynchronized":
            continue
        fallen += 1
        assert r.eligible
        on = obs.present
        kinds = {c.kind for c, present in zip(bundle.layout.channels, on, strict=True) if present}
        assert kinds
        assert not kinds & PHASOR_KINDS
        model = reader.model_at(r.variant_id, r.state_id)
        pinned = bundle.operators.evaluate(align_reference_frame(model, r.v_true, "source_phase_a"))
        np.testing.assert_allclose(pinned[on], simulation.clean_values[on], rtol=1e-10)
    assert fallen > 0


def test_an_undefined_reference_angle_is_reported_not_measured(
    dataset: Path, tmp_path: Path
) -> None:
    """A scenario whose reference source phase reads 0 V has no angle reference: ineligible
    (``ambiguous_reference``), nothing measured. A synchronized study measures it."""
    copy = copy_of(dataset, tmp_path)
    reader = DatasetReader(copy)
    sid = int(reader.meta["scenario_id"].to_pylist()[2])
    model = reader.state_model(next(iter(reader.scenarios([sid]))))
    (k,) = [n.idx for n in model.nodes if n.is_source and n.conductor == "b"]
    for part in sorted((copy / "scenarios" / "node_results").glob("part-*.parquet")):
        nodes = pq.read_table(part)
        at_sid = pc.equal(nodes["scenario_id"], pa.scalar(sid))
        hit = pc.and_(at_sid, pc.equal(nodes["node_idx"], pa.scalar(k)))
        for name in ("v_re", "v_im"):
            at = nodes.schema.get_field_index(name)
            column = pc.if_else(hit, pa.scalar(0.0), nodes[name])
            nodes = nodes.set_column(at, nodes.schema.field(at), column)
        pq.write_table(nodes, part)
    study = PHASORS.with_updates(reference="source_phase_b")
    streamer = MeasurementStreamer(DatasetReader(copy), study)
    records = {r.scenario_id: r for r in streamer.stream()}
    r = records.pop(sid)
    assert (r.eligible, r.skip_reason) == (False, "ambiguous_reference")
    assert r.bundle is r.observation is r.simulation is None
    assert all(other.eligible for other in records.values())
    assert dict(streamer.summary.skipped) == {"ambiguous_reference": 1}
    synchronized = PHASORS.with_updates(reference="synchronized")
    (again,) = MeasurementStreamer(DatasetReader(copy), synchronized).stream(scenario_ids=[sid])
    assert again.eligible


@pytest.mark.network_data
@pytest.mark.parametrize(
    ("network_id", "head"),
    [("ieee13", "Transformer.sub"), ("csiro_enwl/n02_f5", "Line.line0")],
)
def test_catalog_networks_stream(
    network_master: Callable[[str], Path], tmp_path: Path, network_id: str, head: str
) -> None:
    """Small datasets of IEEE 13 and a CSIRO feeder: every scenario measured at the default
    study, its head found, ~30 % of its services metered, their powers reconciled."""
    network_master(network_id)  # skips without the cache
    generate(generation_config(network_id, n_scenarios_per_variant=3), tmp_path / "out")
    reader = DatasetReader(tmp_path / "out")
    streamer = MeasurementStreamer(reader, MeasurementConfig(study="default"))
    records = list(streamer.stream())
    assert records
    assert all(r.eligible for r in records)
    for r in records:
        assert r.bundle is not None
        assert [h.element_name for h in r.bundle.heads] == [head]
        assert len(r.bundle.services) == math.floor(0.3 * r.bundle.eligible_services + 0.5) > 0
        check_services(reader, r)
