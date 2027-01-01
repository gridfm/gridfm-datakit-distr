"""Tests for the dataset diversity, fidelity, temporal and topology statistics."""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.solve.executor import generate
from gridfm_datakit_distr.stats import (
    compare_datasets,
    diversity,
    diversity_text,
    jensen_shannon_divergence,
    normalized_shannon_entropy,
    shannon_entropy,
    topology_summary,
    wasserstein_1d_hist,
)
from gridfm_datakit_distr.stats.diversity import PF_STATE, _active_set, _Moments
from gridfm_datakit_distr.stats.entropy import histogram_entropy, value_histogram
from gridfm_datakit_distr.stats.fidelity import compare_histograms
from gridfm_datakit_distr.stats.physics import STORED_BINS, Histogram, physics, write_report
from gridfm_datakit_distr.stats.temporal import acf
from gridfm_datakit_distr.stats.topology import line_r_over_x, network_topology
from tests.test_stats import opf_meta, with_opf

# ------------------------------------------------------------------------------------- entropy


@pytest.mark.parametrize("b", [2, 7, 200])
def test_normalized_entropy_of_uniform_delta_and_two_bins(b: int) -> None:
    assert normalized_shannon_entropy(np.full(b, 5, dtype=np.int64)) == pytest.approx(1.0)
    delta = np.zeros(b, dtype=np.int64)
    delta[b // 2] = 9
    assert normalized_shannon_entropy(delta) == 0.0
    two = np.zeros(b, dtype=np.int64)
    two[:2] = 3
    assert normalized_shannon_entropy(two) == pytest.approx(math.log(2) / math.log(b))


def test_entropy_edge_cases() -> None:
    assert math.isnan(normalized_shannon_entropy([0, 0, 0]))  # no count
    assert math.isnan(normalized_shannon_entropy([4]))  # B = 1
    assert math.isnan(normalized_shannon_entropy([]))
    assert math.isnan(shannon_entropy([0, 0]))
    assert shannon_entropy([1, 1, 1, 1]) == pytest.approx(math.log(4))
    # bins not listed count 0: two equal of 8
    assert normalized_shannon_entropy([1, 1], n_bins=8) == pytest.approx(math.log(2) / math.log(8))
    with pytest.raises(ValueError, match="counts for"):
        normalized_shannon_entropy([1, 1, 1], n_bins=2)
    with pytest.raises(ValueError, match="non-negative"):
        normalized_shannon_entropy([1, -1])


def test_histogram_entropy_excludes_the_tails() -> None:
    h = Histogram(0.0, 1.0, 4 * STORED_BINS)
    h.add(np.array([-5.0, 0.1, 0.9, 7.0]))  # two in range, in two stored bins
    assert histogram_entropy(h) == pytest.approx(math.log(2) / math.log(STORED_BINS))
    assert math.isnan(histogram_entropy(Histogram(0.0, 1.0, STORED_BINS)))


def test_value_histogram_includes_its_maximum_and_a_constant_is_one_bin() -> None:
    rng = np.random.default_rng(1)
    v = rng.uniform(3.0, 8.0, 100_000)
    h = value_histogram(v)
    assert h.counts[-2:].tolist() == [0, 0]  # the min and max in range
    assert histogram_entropy(h) == pytest.approx(1.0, abs=1e-3)  # uniform: near 1
    assert histogram_entropy(value_histogram(np.full(10, 2.5))) == 0.0
    assert value_histogram(np.array([np.nan])).n == 0


# ------------------------------------------------------------------------------------ fidelity


def test_jensen_shannon_divergence() -> None:
    a, b = np.array([1, 2, 3, 0]), np.array([0, 1, 1, 6])
    assert jensen_shannon_divergence(a, a * 7) == 0.0  # equal distributions
    assert jensen_shannon_divergence([1, 0, 0], [0, 0, 2]) == pytest.approx(1.0)  # disjoint
    expected = jensenshannon(a / a.sum(), b / b.sum(), base=2) ** 2
    assert jensen_shannon_divergence(a, b) == pytest.approx(expected)
    assert jensen_shannon_divergence(a, b) == pytest.approx(jensen_shannon_divergence(b, a))
    assert math.isnan(jensen_shannon_divergence([0, 0], [1, 1]))
    with pytest.raises(ValueError, match="bins"):
        jensen_shannon_divergence([1], [1, 2])


def test_wasserstein_of_histograms() -> None:
    # all the mass one bin apart: the bin width
    assert wasserstein_1d_hist([4, 0, 0, 0], [0, 4, 0, 0], 0.0, 2.0) == pytest.approx(0.5)
    assert wasserstein_1d_hist([1, 2, 3], [1, 2, 3], -1.0, 1.0) == 0.0
    assert math.isnan(wasserstein_1d_hist([0, 0], [1, 0], 0.0, 1.0))
    rng = np.random.default_rng(2)
    x, y = rng.normal(1.0, 0.03, 50_000), rng.normal(1.02, 0.05, 50_000)
    ca = np.histogram(x, 400, (0.8, 1.2))[0]
    cb = np.histogram(y, 400, (0.8, 1.2))[0]
    # binned within a bin width of the samples' distance
    assert wasserstein_1d_hist(ca, cb, 0.8, 1.2) == pytest.approx(
        wasserstein_distance(x, y), abs=0.4 / 400
    )


def test_comparison_across_different_ranges() -> None:
    """Two histograms over their own ranges compare on the union of them: a shift is the
    distance, and the same values give zero."""
    rng = np.random.default_rng(3)
    x = rng.normal(10.0, 1.0, 40_000)
    same = compare_histograms("x", value_histogram(x), value_histogram(x))
    assert (same.wasserstein_1d, same.jsd, same.entropy_delta) == (0.0, 0.0, 0.0)
    shifted = compare_histograms("x", value_histogram(x), value_histogram(x + 2.0))
    assert shifted.wasserstein_1d == pytest.approx(2.0, abs=0.05)
    assert 0 < shifted.jsd < 1
    assert shifted.n_a == shifted.n_b == x.size
    apart = compare_histograms("x", value_histogram(x), value_histogram(x + 100.0))
    assert apart.jsd == pytest.approx(1.0)


# ------------------------------------------------------------------------- correlation and acf


def test_streamed_moments_give_the_correlation() -> None:
    rng = np.random.default_rng(4)
    common = rng.normal(size=(300, 1))
    x = 5e3 + 100.0 * (common + 0.5 * rng.normal(size=(300, 4)))  # large mean, small spread
    x = np.hstack([x, np.full((300, 1), 7.0)])  # a constant load: no correlation
    m = _Moments(x[:50].mean(axis=0))
    for chunk in np.array_split(x, 7):
        m.add(chunk)
    corr = m.correlation()
    assert corr is not None
    np.testing.assert_allclose(corr, np.corrcoef(x[:, :4].T), atol=1e-9)
    few = _Moments(x[0])
    few.add(x[:2])
    assert few.correlation() is None  # fewer than 3 rows


def test_acf_against_its_definition() -> None:
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
    d = x - x.mean()
    for k in (1, 2, 3):
        assert acf(x, k) == pytest.approx((d[:-k] * d[k:]).sum() / (d * d).sum())
    gap = x.copy()
    gap[2] = np.nan  # a missing output: its pairs leave the numerator
    g = gap - np.nanmean(gap)
    assert acf(gap, 1) == pytest.approx(np.nansum(g[:-1] * g[1:]) / np.nansum(g * g))
    assert math.isnan(acf(x, 6))  # a lag the series does not reach
    assert math.isnan(acf(np.full(5, 2.0), 1))  # constant


# ------------------------------------------------------------------------------------ active set


def test_active_set_of_labels() -> None:
    rows = pa.table({
        "opf_class": ["A", "A", "B", "A", "C"],
        "controls_hold": [True, False, None, True, True],
        "opf_start": ["flat", None, "power_flow", "flat", "flat"],
        "n_vmin_active": [0, 1, 0, 0, None],
        "n_vmax_active": [2, 0, 1, 0, 1],
        "n_rating_active": [0, 0, 0, 0, 0],
    })  # fmt: skip
    a = _active_set(rows)
    # tuples (0,2,0) (1,0,0) (0,1,0) (0,0,0); patterns 010 x2, 100, 000
    assert a["n_labels"] == 5
    assert a["n_unique_binding_patterns"] == 3
    assert a["binding_pattern_entropy"] == pytest.approx(
        normalized_shannon_entropy([2, 1, 1], n_bins=8)
    )
    assert a["n_unique_active_count_tuples"] == 4
    assert a["active_count_tuple_entropy"] == {
        "nats": pytest.approx(math.log(4)),
        "normalized": pytest.approx(1.0),
    }
    assert a["opf_class_counts"] == {"A": 3, "B": 1, "C": 1}
    assert a["opf_class_entropy"] == pytest.approx(normalized_shannon_entropy([3, 1, 1]), rel=1e-12)
    assert a["controls_hold_rate"] == 0.75
    assert (a["n_starts"], a["start_counts"]) == (4, {"flat": 3, "power_flow": 1})
    none = _active_set(pa.table({"opf_status": pa.array([], pa.string())}))  # columns it lacks
    assert none["n_labels"] == 0
    assert none["controls_hold_rate"] is None


# -------------------------------------------------------------------------------------- topology


def _line(idx: int, a: int, b: int, z: complex) -> Element:
    y = 1 / z if z else 0.0
    yprim = np.array([[y, -y], [-y, y]], dtype=np.complex128)
    return Element(idx, f"Line.l{idx}", "line", True, [[a], [b]], yprim)


def test_line_r_over_x() -> None:
    conductor = ["a", "a", "a", "n", "a", "b", "c", "n"]
    assert line_r_over_x(_line(0, 0, 1, 0.4 + 0.2j), conductor) == pytest.approx(2.0)
    assert line_r_over_x(_line(0, 0, 1, 0.5 + 0j), conductor) is None  # purely resistive
    assert line_r_over_x(_line(0, 0, 1, 0), conductor) is None  # open: no series admittance
    assert line_r_over_x(_line(0, 3, 7, 0.4 + 0.2j), conductor) is None  # neutral only
    # three phases and a neutral: the Kron-reduced positive sequence, z1 = zs - zm
    zs, zm, zn = 0.5 + 0.3j, 0.1 + 0.1j, 0.6 + 0.35j
    z = np.full((4, 4), zm, dtype=np.complex128)
    np.fill_diagonal(z, [zs, zs, zs, zn])
    ys = np.linalg.inv(z)
    yprim = np.block([[ys, -ys], [-ys, ys]])
    line = Element(0, "Line.abc", "line", True, [[0, 1, 2, 3], [4, 5, 6, 7]], yprim)
    four = ["a", "b", "c", "n", "a", "b", "c", "n"]
    z1 = zs - zm  # the neutral's Kron term is the same in every entry: it cancels
    assert line_r_over_x(line, four) == pytest.approx(z1.real / z1.imag)
    assert line_r_over_x(Element(0, "Load.x", "load", False, [[0]]), conductor) is None


def test_a_meshed_network_topology() -> None:
    """A triangle of lines (with a parallel line and an open switch, neither a mesh) and a
    transformer to a fourth bus: one cycle, two galvanic zones."""
    nodes = [
        Node(idx=i, bus=f"b{i + 1}", conductor="a", opendss_node=f"b{i + 1}.1", kv_base_ln=0.23)
        for i in range(4)
    ]
    open_switch = Element(
        5, "Line.sw", "switch", True, [[0], [2]], np.diag([1.0, 1.0]).astype(np.complex128)
    )
    elements = [
        _line(0, 0, 1, 1 + 2j),
        _line(1, 1, 2, 3 + 1j),
        _line(2, 2, 0, 1 + 1j),
        _line(3, 0, 1, 1 + 2j),  # in parallel with line 0
        _line(4, 1, 2, 2 + 0j),  # purely resistive: no R/X
        open_switch,
        Element(6, "Transformer.t", "transformer", True, [[2], [3]]),
        Element(7, "Load.l", "load", False, [[3, GROUND]]),
    ]
    t = network_topology(ElectricalModel("n", "n/v0", nodes, elements))
    assert t["n_buses"] == 4
    assert t["n_lines"] == 5
    assert t["n_transformers"] == 1
    assert (t["cyclomatic_number"], t["is_meshed"]) == (1, True)
    assert t["n_galvanic_zones"] == 2
    assert t["n_lines_r_over_x"] == 4
    assert t["r_over_x"]["p50"] == pytest.approx(0.75)  # of 0.5, 0.5, 1, 3


# ----------------------------------------------------------------------------- generated dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.test_executor import catalog, config

    root = tmp_path_factory.mktemp("diversity")
    generate(config(), root / "out", catalog=catalog(root), root=root)
    return root / "out"


def _pivot(loads: pa.Table) -> dict[str, np.ndarray]:
    """Variant -> (converged scenarios, loads) matrix of ``p_w``."""
    out = {}
    for variant in sorted(set(loads["variant_id"].to_pylist())):
        mine = loads.filter(pc.equal(loads["variant_id"], pa.scalar(variant)))
        sids, row = np.unique(mine["scenario_id"].to_numpy(), return_inverse=True)
        elements, col = np.unique(mine["element_idx"].to_numpy(), return_inverse=True)
        x = np.zeros((sids.size, elements.size))
        x[row, col] = mine["p_w"].to_numpy()
        out[variant] = x
    return out


def test_diversity_against_a_direct_computation(dataset: Path) -> None:
    stats = physics(dataset, 0.94, 1.10)
    d = diversity(dataset, stats)
    assert set(d.networks) == {"t/feeder", "t/reg"}
    meta = pq.read_table(dataset / "scenarios" / "scenario_meta")
    conv = meta.filter(pc.equal(meta["pf_status"], pa.scalar("converged")))
    loads = pq.read_table(dataset / "scenarios" / "loads")
    loads = loads.filter(pc.is_in(loads["scenario_id"], conv["scenario_id"]))
    variant_of = dict(
        zip(conv["scenario_id"].to_pylist(), conv["variant_id"].to_pylist(), strict=True)
    )
    loads = loads.append_column(
        "variant_id", pa.array([variant_of[s] for s in loads["scenario_id"].to_pylist()])
    )
    for nid, nd in d.networks.items():
        # the power-flow entropies are those of physics' histograms
        e = nd.entropy()
        assert set(e["pf_state"]) == set(PF_STATE) & set(stats[nid].histograms)
        for q, h in stats[nid].histograms.items():
            if q in PF_STATE:
                assert e["pf_state"][q] == histogram_entropy(h)
        assert all(0.0 <= v <= 1.0 for g in e.values() for v in g.values())
        mine = conv.filter(pc.equal(conv["network_id"], pa.scalar(nid)))
        states = Counter(mine["state_id"].to_pylist())
        assert nd.states["n_scenarios"] == mine.num_rows
        assert nd.states["n_unique"] == len(states)
        assert nd.states["entropy_nats"] == pytest.approx(shannon_entropy(list(states.values())))
        # feeder totals: one per converged scenario, their mean Σ p_w
        x = _pivot(loads.filter(pc.starts_with(loads["variant_id"], f"{nid}/")))
        totals = np.concatenate([m.sum(axis=1) for m in x.values()])
        h = nd.inputs["p_load_w"]
        assert h.n == mine.num_rows
        assert h.total / h.n == pytest.approx(totals.mean())
        assert nd.inputs["load_p_w"].n == sum(m.size for m in x.values())
        # spatial correlation: every load (fewer than max_loads), averaged over the variants
        per_variant = []
        for m in x.values():
            m = m[:, m.std(axis=0) > 0]
            c = np.corrcoef(m.T)[np.triu_indices(m.shape[1], 1)]
            per_variant.append([c.mean(), np.median(c), *np.percentile(c, [10, 90])])
        s = nd.spatial_load_correlation
        assert s is not None
        assert s["n_variants"] == len(per_variant)
        expected = np.mean(per_variant, axis=0)
        got = [s["mean"], s["median"], s["p10"], s["p90"]]
        np.testing.assert_allclose(got, expected, atol=1e-9)
        o = nd.operating_space
        assert o is not None
        assert 1.0 <= o["participation_ratio"] <= o["dim"]
        assert 0 < o["normalized_participation_ratio"] <= 1
        assert nd.opf_active_set is None
        assert nd.temporal is None
        assert nd.opf == {}


def test_standalone_diversity_and_the_load_sample(dataset: Path) -> None:
    """Called without physics' statistics it computes them at the dataset's limits; at most
    ``max_loads`` loads per variant enter the correlation."""
    a = diversity(dataset, physics(dataset, 0.94, 1.10)).to_dict()
    assert diversity(dataset).to_dict() == a
    small = diversity(dataset, max_loads=2).networks["t/feeder"].operating_space
    assert small is not None
    assert small["dim"] <= 2


def test_the_report_gains_diversity_and_topology_only_when_given(
    dataset: Path, tmp_path: Path
) -> None:
    out = shutil.copytree(dataset, tmp_path / "copy")
    stats = physics(out, 0.94, 1.10)
    before = json.loads(write_report(out, stats, 0.94, 1.10).read_text(encoding="utf-8"))
    assert "diversity" not in before
    assert "topology" not in before
    d = diversity(out, stats).to_dict()
    topo = topology_summary(out)
    json.dumps(d, allow_nan=False)  # no NaN: JSON null
    after = json.loads(
        write_report(out, stats, 0.94, 1.10, diversity=d, topology=topo).read_text(encoding="utf-8")
    )
    assert {k: v for k, v in after.items() if k not in ("diversity", "topology")} == before
    assert after["diversity"] == json.loads(json.dumps(d))
    assert after["topology"] == topo
    text = diversity_text(d, topo)
    assert "t/feeder: entropy pf_state" in text
    assert "galvanic zones" in text


def test_topology_of_the_test_networks(dataset: Path) -> None:
    """The four-wire feeder's lines: linecode lc4 (Kron-reduced z1 = (0.5 + 0.3j) - (0.1 + 0.1j)),
    twice, and the two-wire lateral on lc2 (its phase's Kron-reduced self-impedance)."""
    t = topology_summary(dataset)
    f = t["t/feeder"]
    assert f["neutral_representation"] == "explicit"
    assert (f["n_lines"], f["n_lines_r_over_x"], f["is_meshed"]) == (3, 3, False)
    zs, zn = 0.8 + 0.35j, 0.1 + 0.1j
    lateral = zs - zn**2 / zs
    rx = np.percentile([2.0, 2.0, lateral.real / lateral.imag], [10, 50, 90])
    assert [f["r_over_x"][k] for k in ("p10", "p50", "p90")] == pytest.approx(rx.tolist())
    assert t["t/reg"]["neutral_representation"] == "kron"
    assert all(v["n_galvanic_zones"] >= 1 for v in t.values())


def test_compare_a_dataset_with_itself_and_another(dataset: Path) -> None:
    stats = physics(dataset, 0.94, 1.10)
    same = compare_datasets(stats, stats)
    assert set(same) == {"t/feeder", "t/reg"}
    assert all(
        (c.wasserstein_1d, c.jsd, c.entropy_delta) == (0.0, 0.0, 0.0)
        for per in same.values()
        for c in per.values()
    )
    d = diversity(dataset, stats)
    pooled = compare_datasets(d.histograms, {"other": d.histograms["t/reg"]}, pooled=True)
    assert set(pooled) == {"pooled"}
    c = pooled["pooled"]["vm_a"]
    assert c.n_a == stats["t/feeder"].histograms["vm_a"].n + stats["t/reg"].histograms["vm_a"].n
    assert c.n_b == stats["t/reg"].histograms["vm_a"].n
    assert c.jsd > 0
    assert c.to_dict()["jsd"] == c.jsd


def test_the_opf_active_set_of_a_synthetic_opf_meta(dataset: Path, tmp_path: Path) -> None:
    """Labels: Solve_Succeeded or fixed_feasible, verified (test_stats' rows 0, 1, 2, 4, 5)."""
    out = with_opf(dataset, tmp_path / "opf", opf_meta(dataset))
    d = diversity(out).networks
    for nd in d.values():
        a = nd.opf_active_set
        assert a is not None
        assert a["n_labels"] == 5
        assert a["opf_class_counts"] == {"A": 4, "B": 1}
        assert a["controls_hold_rate"] == 0.8
        # tuples (0,2,0) (1,0,0) (0,1,0) (0,0,0) (0,0,0)
        assert (a["n_unique_binding_patterns"], a["n_unique_active_count_tuples"]) == (3, 4)
        assert a["n_starts"] == 0  # no opf_start stored
        assert histogram_entropy(nd.opf["source_c1"]) == 0.0  # one price
        assert "source_p_w" not in nd.opf  # null
        assert math.isfinite(nd.mean_entropy()["opf"])


def test_an_earlier_opf_meta_without_optional_columns(dataset: Path, tmp_path: Path) -> None:
    table = opf_meta(dataset)
    table = table.drop_columns(
        [c for c in ("controls_hold", "opf_start", "n_rating_active") if c in table.column_names]
    )
    out = with_opf(dataset, tmp_path / "old", table)
    a = diversity(out).networks["t/feeder"].opf_active_set
    assert a is not None
    assert a["n_labels"] == 5
    assert a["controls_hold_rate"] is None
    assert a["n_unique_active_count_tuples"] == 0


def test_a_missing_loads_part_is_refused(dataset: Path, tmp_path: Path) -> None:
    out = shutil.copytree(dataset, tmp_path / "lost")
    lost = "scenarios/loads/part-00000-0000-00000.parquet"
    (out / lost).unlink()
    with pytest.raises(ValueError, match="part-00000-0000-00000"):
        diversity(out, {})


# -------------------------------------------------------------------------------------------- qsts


def test_qsts_temporal_statistics(tmp_path: Path) -> None:
    from tests.test_qsts_dataset import catalog, config

    generate(config(), tmp_path / "out", catalog=catalog(tmp_path), root=tmp_path)
    out = tmp_path / "out"
    d = diversity(out)
    (nid,) = d.networks
    t = d.networks[nid].temporal
    assert t is not None
    assert t["n_trajectories"] == 2
    events = pq.read_table(out / "trajectories" / "events")
    assert sum(t["events"].values()) == events.num_rows  # one RegControl word per row
    # the net load of each trajectory from the tables
    meta = pq.read_table(out / "scenarios" / "scenario_meta").to_pylist()
    loads = pq.read_table(out / "scenarios" / "loads").to_pylist()
    der = pq.read_table(out / "scenarios" / "der").to_pylist()
    net: Counter[int] = Counter()
    for r in loads:
        net[r["scenario_id"]] += r["p_w"]
    for r in der:
        net[r["scenario_id"]] -= r["p_w"]
    series: dict[tuple[str, int], list[float]] = {}
    for r in sorted(meta, key=lambda r: (r["variant_id"], r["trajectory_id"], r["step_idx"])):
        ok = r["pf_status"] == "converged"
        key = (r["variant_id"], r["trajectory_id"])
        series.setdefault(key, []).append(net[r["scenario_id"]] if ok else np.nan)
    x = [np.array(s) for s in series.values()]
    for lag, got in t["p_net"]["acf"].items():
        r = [v for v in (acf(s, int(lag)) for s in x) if np.isfinite(v)]
        assert got == pytest.approx(np.mean(r))
    assert all(int(lag) < max(s.size for s in x) for lag in t["p_net"]["acf"])
    ramps = np.abs(np.concatenate([np.diff(s) for s in x]))
    ramps = ramps[np.isfinite(ramps)]
    assert t["delta_p_w"]["n"] == ramps.size
    assert t["delta_p_w"]["max"] == pytest.approx(ramps.max(), rel=1e-6)
    assert t["delta_vm_pu"]["n"] > 0
    assert "qsts: 2 trajectories" in diversity_text(d.to_dict())


def test_cli_stats_diversity_flag(dataset: Path, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    out = shutil.copytree(dataset, tmp_path / "cli_ds")
    result = CliRunner().invoke(app, ["stats", str(out), "--diversity"])
    assert result.exit_code == 0, result.output
    assert "t/feeder: entropy pf_state" in result.output
    assert "galvanic zones" in result.output
    report = json.loads((out / "stats" / "stats.json").read_text(encoding="utf-8"))
    assert "diversity" in report
    assert "topology" in report
    assert set(report["topology"]) == {"t/feeder", "t/reg"}
