"""Real QSTS window limits on catalog inputs: preflight and indexed reads.

For each source the last valid window fits and a one-row overshoot is refused before any output,
by the same rule (:func:`~gridfm_datakit_distr.solve.qsts_schedule.window_issues`) for the
networks' own loadshapes (:func:`qsts_range_issues`) and for an explicit external assignment
(:class:`~gridfm_datakit_distr.scenarios.feeder.MappedSeriesProvider`, checked by the runner).

- IEEE European LV (55 loads, 1,440 x 1 min): the indexing fixture and a window ending at
  minute 1,440 fit; start 1 with a full day is refused.
- EDP rural (2,731 loads, 168 x 1 h): 24 h warm-up + 144 h fit; + 168 h is refused.
- EDP industrial (191 loads, 480 common hours, 34 constants): the first and last common hours
  read P and Q with the constants present; hour 481 is refused (the shortest shape ends while
  others go on).
- EDP urban (35,297 loads, 24 x 1 h): one day fits, with the series' memory; 25 h is refused.
- IEEE 13 and 34 (the s91 deck: EDP rural households mapped per customer): 24 h warm-up +
  144 h fit; a missing mapping, a changed checksum and a missing hour are refused.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridfm_datakit_distr.config.schema import GenerationConfig, LoadshapeLoads
from gridfm_datakit_distr.networks.cache import source_dir
from gridfm_datakit_distr.networks.catalog import load_catalog
from gridfm_datakit_distr.networks.prepare import Customer, customers_of, prepare_network
from gridfm_datakit_distr.scenarios.feeder import (
    FeederInputError,
    MappedSeriesProvider,
    SeriesProvenance,
    file_checksum,
)
from gridfm_datakit_distr.scenarios.profiles import LoadshapeProvider, make_provider, read_series
from gridfm_datakit_distr.solve.executor import Job, qsts_range_issues
from gridfm_datakit_distr.solve.qsts_schedule import window_issues

pytestmark = [pytest.mark.network_data]


def qsts(network_id: str, starts: list[int], warmup: int, steps: int, d: int) -> GenerationConfig:
    data: dict[str, Any] = {
        "dataset_name": "w",
        "networks": {"include": [network_id]},
        "variants": {"n_variants": 1, "line_length_scale": 1.0, "phase_reallocation_fraction": 0},
        "loads": {"provider": "network_loadshapes", "same_timestamp": True},
        "pv": {"penetration": 0.0},
        "scenarios": {
            "mode": "qsts",
            "trajectories": {
                "start_indices": starts,
                "warmup_steps": warmup,
                "steps": steps,
                "input_step_s": d,
                "output_step_s": d,
            },
            "controls": {"mode": "time", "step_s": 60},
        },
        "settings": {"seed": 1, "chunk_size": 8},
    }
    return GenerationConfig.model_validate(copy.deepcopy(data))


def issues(network_id: str, starts: list[int], warmup: int, steps: int, d: int) -> list[str]:
    network = load_catalog().network(network_id)
    jobs = [Job(network_idx=0, network=network, representation=None)]
    return [reason for _, reason in qsts_range_issues(qsts(network_id, starts, warmup, steps, d),
                                                      jobs)]  # fmt: skip


def provider_of(network_id: str) -> tuple[LoadshapeProvider, list[Customer]]:
    network = load_catalog().network(network_id)
    customers = customers_of(prepare_network(network))
    provider = make_provider(
        LoadshapeLoads.model_validate({"provider": "network_loadshapes"}), customers, network
    )
    assert isinstance(provider, LoadshapeProvider)
    return provider, customers


# ------------------------------------------------------------------------ IEEE European LV


def test_european_lv_window(network_master: Callable[[str], Path]) -> None:
    network_master("ieee_eulv")
    provider, customers = provider_of("ieee_eulv")
    assert (provider.n_times, provider.interval_s, len(customers)) == (1440, 60, 55)
    assert issues("ieee_eulv", [540, 560], 2, 8, 60) == []  # the indexing fixture
    assert issues("ieee_eulv", [0, 1430], 2, 8, 60) == []  # ends at the last minute
    assert issues("ieee_eulv", [0], 0, 1440, 60) == []  # the whole day
    refused = issues("ieee_eulv", [1], 0, 1440, 60)  # one row over
    assert len(refused) == 1
    assert "up to 1441" in refused[0]
    assert "only 1440 rows" in refused[0]
    last = provider.read_index(1439)
    assert last.time_s == 1440 * 60
    assert np.isfinite(last.p_w).all()
    assert len(last.p_w) == 55
    with pytest.raises(IndexError):
        provider.read_index(1440)
    # an interval other than the source's is refused too
    assert any("does not match" in r for r in issues("ieee_eulv", [0], 0, 8, 120))


# ------------------------------------------------------------------------------ EDP feeders


def test_edp_rural_week(network_master: Callable[[str], Path]) -> None:
    network_master("edp/rural")
    provider, customers = provider_of("edp/rural")
    assert (provider.n_times, provider.interval_s, len(customers)) == (168, 3600, 2731)
    assert issues("edp/rural", [0], 24, 144, 3600) == []
    refused = issues("edp/rural", [0], 24, 168, 3600)
    assert len(refused) == 1
    assert "up to 192" in refused[0]
    assert "only 168 rows" in refused[0]


def test_edp_industrial_common_hours(network_master: Callable[[str], Path]) -> None:
    """480 hours common to every meter, 34 meters with one reading: the constants are present
    at the first and the last common hour, and a window past the shortest shape is refused
    although longer shapes go on (up to 744 h)."""
    network_master("edp/industrial")
    provider, customers = provider_of("edp/industrial")
    assert (provider.n_times, len(customers)) == (480, 191)
    constant = [k for k, c in enumerate(customers) if c.element in provider.series.constants]
    assert len(constant) == 34
    first, last = provider.read_index(0), provider.read_index(479)
    for draw in (first, last):
        assert np.isfinite(draw.p_w).all()
        assert np.isfinite(draw.q_var).all()
        assert len(draw.p_w) == 191
    expected = [provider.series.constants[customers[k].element] for k in constant]
    for draw in (first, last):  # present at every step, at their one reading
        assert [(draw.p_w[k], draw.q_var[k]) for k in constant] == expected
    assert issues("edp/industrial", [0], 0, 480, 3600) == []
    assert issues("edp/industrial", [455], 24, 1, 3600) == []  # the last common hour observed
    refused = issues("edp/industrial", [456], 24, 1, 3600)
    assert len(refused) == 1
    assert "only 480 rows" in refused[0]
    with pytest.raises(IndexError):
        provider.read_index(480)


@pytest.mark.slow
def test_edp_urban_one_day(network_master: Callable[[str], Path]) -> None:
    """One day passes the preflight; its series take 2 x 35,297 x 24 float64 (13.6 MB), the
    input window one path holds. A full run waits for a measured path and its peak memory."""
    network_master("edp/urban")
    series = read_series(load_catalog().network("edp/urban"))
    assert (series.p_w.shape, series.interval_s) == ((35297, 24), 3600)
    assert series.p_w.nbytes + series.q_var.nbytes == 2 * 35297 * 24 * 8
    assert issues("edp/urban", [0], 0, 24, 3600) == []
    assert issues("edp/urban", [0], 1, 24, 3600) != []


# --------------------------------------------------------- IEEE 13 and 34, explicit assignment


def households() -> tuple[np.ndarray, list[Path]]:
    """The EDP rural household profiles of spike s91 (2,422 x 168 h, kW) and their files."""
    files = sorted((source_dir("edp") / "Rural" / "PQ_csv").glob("P*.csv"))
    p = np.stack([np.loadtxt(f, delimiter=",", ndmin=2)[:, 0] for f in files])
    p = p[(p >= 0).all(axis=1) & (p.max(axis=1) > 0)]
    assert p.shape == (2422, 168)
    return p, files


def s91_deck(customers: list[Customer], houses: np.ndarray, index: int) -> np.ndarray:
    """s91's input: per customer the sum of 50 households, scaled to its nominal peak (W)."""
    rng = np.random.default_rng(np.random.SeedSequence([20261123, index]))
    raw = np.array([houses[rng.choice(len(houses), 50, replace=False)].sum(axis=0)
                    for _ in customers])  # fmt: skip
    pn = np.array([c.p_w for c in customers])
    return raw * (pn / raw.max(axis=1))[:, None]


@pytest.mark.parametrize(("network_id", "index"), [("ieee13", 0), ("ieee34", 1)])
def test_regulated_feeders_explicit_assignment(
    network_master: Callable[[str], Path], network_id: str, index: int
) -> None:
    network_master(network_id)
    network_master("edp/rural")
    houses, files = households()
    customers = customers_of(prepare_network(load_catalog().network(network_id)))
    p = s91_deck(customers, houses, index)
    q = p * np.array([c.q_var / c.p_w for c in customers])[:, None]
    provenance = SeriesProvenance(
        source_id="edp/rural households x50", checksum=file_checksum(files), unit="W", sign=1,
        scale=1.0, start_time_s=0, interval_s=3600,
    )  # fmt: skip
    provenance.verify(files)
    assignments = {c.element: k for k, c in enumerate(customers)}
    provider = MappedSeriesProvider(tuple(customers), provenance, p, q, assignments)
    t = qsts(network_id, [0], 24, 144, 3600).scenarios.trajectories  # type: ignore[union-attr]
    assert window_issues(t, provider.n_times, provider.interval_s) == []
    first, last = provider.read_index(0), provider.read_index(167)
    np.testing.assert_array_equal(first.p_w, p[:, 0])
    np.testing.assert_array_equal(last.q_var, q[:, 167])
    # missing hour: one row short of the window
    short = MappedSeriesProvider(tuple(customers), provenance, p[:, :167], q[:, :167], assignments)
    refused = window_issues(t, short.n_times, short.interval_s)
    assert refused == [
        "trajectories request source rows up to 168 (max start 0 + warmup 24 + steps 144 x 1 "
        "input rows per output) but only 167 rows are available"
    ]
    # missing mapping
    missing = dict(assignments)
    del missing[customers[0].element]
    with pytest.raises(FeederInputError, match="without an assignment"):
        MappedSeriesProvider(tuple(customers), provenance, p, q, missing)
    # changed checksum
    with pytest.raises(FeederInputError, match="source files changed"):
        provenance.verify(files[:-1])
