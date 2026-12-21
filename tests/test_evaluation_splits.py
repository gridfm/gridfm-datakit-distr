"""Benchmark splits: deterministic, stable under merges, without leakage across held-out groups."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gridfm_datakit_distr.evaluation import (
    OPF_LABEL_STATUSES,
    SPLIT_SCHEMA,
    make_splits,
    read_splits,
    split_counts,
    write_splits,
)
from gridfm_datakit_distr.evaluation.splits import REGIMES, bucket
from gridfm_datakit_distr.io.manifest import Manifest
from gridfm_datakit_distr.model.ids import scenario_id
from gridfm_datakit_distr.opf.support import is_opf_label

NETWORKS = {  # network_id -> (source, neutral_representation)
    "csiro_enwl/n1_f1": ("csiro_enwl", "explicit"),
    "csiro_enwl/n1_f2": ("csiro_enwl", "explicit"),
    "csiro_enwl/n2_f1": ("csiro_enwl", "explicit"),
    "edp/rural": ("edp", "explicit"),
    "edp/urban": ("edp", "explicit"),
    "ieee13": ("epri_ieee", "kron"),
    "ieee34": ("epri_ieee", "kron"),
    "ieee123": ("epri_ieee", "kron"),
    "lvtestcase": ("epri_ieee", "mixed"),
}
SHARES = (0.0, 1 / 3, 0.5, 0.75, 1.0, 0.25)
"""PV share of variant k (float32 once stored): both bounds of the default bin included."""
N_VARIANTS, N_SCENARIOS = 6, 20
OPF_STATUSES = ("Solve_Succeeded", "fixed_feasible", "Infeasible_Problem_Detected")
OPF_COLUMNS = pa.schema([("scenario_id", pa.int64()), ("opf_status", pa.string()),
                         ("verified", pa.bool_()), ("controls_hold", pa.bool_())])  # fmt: skip
REGULATED = ("ieee13", "ieee34", "ieee123")
"""Networks with controls: ``controls_hold`` True or False where verified, None elsewhere."""
EXTRA = ("edp/suburban", ("edp", "explicit"))
GROUPED = {  # catalog ids, whose groups the catalog declares, and a user's own network
    "csiro_enwl/n01_f1": ("csiro_enwl", "explicit"),
    "csiro_enwl/n01_f2": ("csiro_enwl", "explicit"),
    "csiro_enwl/n01_f3": ("csiro_enwl", "explicit"),
    "csiro_enwl/n02_f1": ("csiro_enwl", "explicit"),
    "csiro_enwl/n02_f2": ("csiro_enwl", "explicit"),
    "csiro_enwl/n03_f1": ("csiro_enwl", "explicit"),
    "csiro_enwl/n04_f1": ("csiro_enwl", "explicit"),
    "csiro_enwl/n05_f1": ("csiro_enwl", "explicit"),
    "edp/rural": ("edp", "explicit"),
    "edp/urban": ("edp", "explicit"),
    "ieee13": ("epri_ieee", "kron"),
    "ieee34": ("epri_ieee", "kron"),
    "ieee123": ("epri_ieee", "kron"),
    "ieee_eulv": ("epri_ieee", "kron"),
    "my/feeder": ("local", "explicit"),
}
GROUP_OF = {  # written out, not read from the catalog: ieee_eulv is ENWL's n01_f1
    **{n: n.partition("_f")[0] for n in GROUPED if n.startswith("csiro_enwl/")},
    "ieee_eulv": "csiro_enwl/n01",
    **{n: n for n in GROUPED if not n.startswith("csiro_enwl/") and n != "ieee_eulv"},
}


def write_dataset(
    root: Path, networks: dict[str, tuple[str, str]], n_scenarios: int = N_SCENARIOS
) -> Path:
    """The tables the splits read, for ``networks`` (indexed in id order, as the generator does):
    every 7th scenario without a power-flow label, OPF statuses cycling over labelled and not, a
    ``Solve_Succeeded`` row unverified every 12th scenario, and ``controls_hold`` False every
    5th scenario of :data:`REGULATED`; and a manifest, for the command line."""
    ids = sorted(networks)
    catalog = pa.table(
        {
            "network_id": ids,
            "network_idx": pa.array(range(len(ids)), pa.int32()),
            "source": [networks[n][0] for n in ids],
            "neutral_representation": [networks[n][1] for n in ids],
        }
    )
    meta: dict[str, Any] = {k: [] for k in ("scenario_id", "network_id", "pf_status")}
    shares: list[float] = []
    opf: dict[str, list[Any]] = {k: [] for k in ("scenario_id", "opf_status", "verified",
                                                 "controls_hold")}  # fmt: skip
    for i, nid in enumerate(ids):
        for k in range(N_VARIANTS):
            for s in range(n_scenarios):
                sid = scenario_id(i, k, s)
                converged = (sum(map(ord, nid)) + k + s) % 7 != 0  # by key, not by index
                meta["scenario_id"].append(sid)
                meta["network_id"].append(nid)
                meta["pf_status"].append("converged" if converged else "failed")
                shares.append(SHARES[k])
                status = OPF_STATUSES[s % 3] if converged else "no_pf_label"
                checked = status in OPF_LABEL_STATUSES  # a dispatch to verify
                opf["scenario_id"].append(sid)
                opf["opf_status"].append(status)
                opf["verified"].append(s % 12 != 0 if checked else None)
                opf["controls_hold"].append(s % 5 != 0 if checked and nid in REGULATED else None)
    (root / "catalog").mkdir(parents=True)
    pq.write_table(catalog, root / "catalog" / "networks.parquet")
    meta["der_penetration"] = pa.array(shares, pa.float32())
    for name, table in (
        ("scenarios/scenario_meta", pa.table(meta)),
        ("opf/opf_meta", pa.table(opf, OPF_COLUMNS)),
    ):
        (root / name).mkdir(parents=True)
        pq.write_table(table, root / name / "part-0.parquet")
    Manifest(root=root, config={}, config_hash="", versions={}).save()
    return root


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_dataset(tmp_path_factory.mktemp("splits"), NETWORKS)


@pytest.fixture(scope="module")
def grouped_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_dataset(tmp_path_factory.mktemp("grouped"), GROUPED)


@pytest.fixture(scope="module")
def every_network(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_dataset(tmp_path_factory.mktemp("every"), {**NETWORKS, **GROUPED})


def rows(table: pa.Table) -> list[dict[str, Any]]:
    return table.to_pylist()


def assignment(table: pa.Table) -> dict[tuple[str, int, int], str]:
    return {(r["network_id"], r["variant_idx"], r["s"]): r["split"] for r in rows(table)}


def groups_per_split(table: pa.Table, key: tuple[str, ...]) -> dict[tuple[Any, ...], set[str]]:
    found: dict[tuple[Any, ...], set[str]] = {}
    for r in rows(table):
        found.setdefault(tuple(r[k] for k in key), set()).add(r["split"])
    return found


ARGS: dict[str, dict[str, Any]] = {
    "in_distribution": {},
    "held_out_variants": {},
    "held_out_feeders": {},
    "held_out_source": {"test_source": "edp"},
    "wiring": {"test_wiring": "kron"},
    "der_bin": {},
}


def test_every_regime_is_covered() -> None:
    assert set(ARGS) == set(REGIMES)


@pytest.mark.parametrize("regime", REGIMES)
def test_a_split_table_is_deterministic_and_sorted(dataset: Path, regime: str) -> None:
    table = make_splits(dataset, regime, **ARGS[regime])
    assert table.schema.equals(SPLIT_SCHEMA)
    assert table.equals(make_splits(dataset, regime, **ARGS[regime]))
    keys = [(r["network_id"], r["variant_idx"], r["s"]) for r in rows(table)]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)
    counts = split_counts(table)
    assert sum(counts.values()) == table.num_rows
    assert all(counts[name] > 0 for name in ("train", "val", "test")), counts


@pytest.mark.parametrize("regime", REGIMES)
def test_adding_a_network_and_scenarios_keeps_every_split(tmp_path: Path, regime: str) -> None:
    """The merged dataset renumbers the networks (and so the scenario ids): the keys keep their
    splits."""
    small = make_splits(write_dataset(tmp_path / "a", NETWORKS), regime, **ARGS[regime])
    merged_networks = dict([*NETWORKS.items(), EXTRA])
    big_root = write_dataset(tmp_path / "b", merged_networks, n_scenarios=N_SCENARIOS + 7)
    big = make_splits(big_root, regime, **ARGS[regime])
    before, after = assignment(small), assignment(big)
    assert set(before) < set(after)
    assert {key: after[key] for key in before} == before
    ids_before = {
        (r["network_id"], r["variant_idx"], r["s"]): r["scenario_id"] for r in rows(small)
    }
    ids_after = {(r["network_id"], r["variant_idx"], r["s"]): r["scenario_id"] for r in rows(big)}
    assert any(ids_after[key] != sid for key, sid in ids_before.items())  # renumbered


def test_in_distribution_follows_the_fractions(dataset: Path) -> None:
    counts = split_counts(make_splits(dataset))
    total = sum(counts.values())
    assert counts["train"] / total == pytest.approx(0.70, abs=0.04)
    assert counts["val"] / total == pytest.approx(0.15, abs=0.04)
    assert counts["test"] / total == pytest.approx(0.15, abs=0.04)
    everything = split_counts(make_splits(dataset, fractions=(0.0, 0.0, 1.0), allow_empty=True))
    assert everything == {"train": 0, "val": 0, "test": total}


def test_held_out_variants_keep_each_variant_in_one_split(dataset: Path) -> None:
    table = make_splits(dataset, "held_out_variants")
    found = groups_per_split(table, ("network_id", "variant_idx"))
    assert all(len(splits) == 1 for splits in found.values())
    assert len({next(iter(s)) for s in found.values()}) == 3


def test_held_out_feeders_keep_each_network_in_one_split(dataset: Path) -> None:
    table = make_splits(dataset, "held_out_feeders")
    found = groups_per_split(table, ("network_id",))
    assert all(len(splits) == 1 for splits in found.values())
    assert len({next(iter(s)) for s in found.values()}) == 3


@pytest.mark.parametrize("val_by", ["network", "variant"])
def test_held_out_source_tests_every_network_of_the_source(dataset: Path, val_by: str) -> None:
    table = make_splits(dataset, "held_out_source", test_source="edp", val_by=val_by)
    for r in rows(table):
        assert (r["split"] == "test") == (NETWORKS[r["network_id"]][0] == "edp")
    key = ("network_id",) if val_by == "network" else ("network_id", "variant_idx")
    others = [r for r in rows(table) if r["split"] != "test"]
    found = groups_per_split(pa.Table.from_pylist(others, schema=SPLIT_SCHEMA), key)
    assert all(len(splits) == 1 for splits in found.values())
    assert {next(iter(s)) for s in found.values()} == {"train", "val"}


@pytest.mark.parametrize("wiring", ["explicit", "kron"])
def test_wiring_tests_every_network_of_that_wiring(dataset: Path, wiring: str) -> None:
    table = make_splits(dataset, "wiring", test_wiring=wiring)
    for r in rows(table):
        assert (r["split"] == "test") == (NETWORKS[r["network_id"]][1] == wiring)
    found = groups_per_split(table, ("network_id",))
    assert all(len(splits) == 1 for splits in found.values())


@pytest.mark.parametrize(("lo", "hi"), [(0.5, 1.0), (0.0, 1 / 3), (0.3, 0.3)])
def test_der_bin_tests_every_variant_in_the_bin(dataset: Path, lo: float, hi: float) -> None:
    in_bin = {
        k for k, share in enumerate(SHARES) if np.float32(lo) <= np.float32(share) <= np.float32(hi)
    }
    if not in_bin:  # an empty test set
        with pytest.raises(ValueError, match="der_bin: empty test split"):
            make_splits(dataset, "der_bin", test_der_min=lo, test_der_max=hi)
        return
    table = make_splits(dataset, "der_bin", test_der_min=lo, test_der_max=hi)
    for r in rows(table):
        assert (r["split"] == "test") == (r["variant_idx"] in in_bin)
    found = groups_per_split(table, ("network_id", "variant_idx"))
    assert all(len(splits) == 1 for splits in found.values())
    if (lo, hi) == (0.5, 1.0):  # both bounds inside: shares 0.5 and 1.0
        assert in_bin == {2, 3, 4}


def test_the_task_selects_the_labelled_scenarios(dataset: Path) -> None:
    meta = pq.read_table(dataset / "scenarios" / "scenario_meta").to_pylist()
    opf = {r["scenario_id"]: r for r in pq.read_table(dataset / "opf" / "opf_meta").to_pylist()}
    converged = {r["scenario_id"] for r in meta if r["pf_status"] == "converged"}
    labelled = {sid for sid, r in opf.items() if is_opf_label(r["opf_status"], r["verified"])}
    unverified = {sid for sid, r in opf.items()
                  if r["opf_status"] in OPF_LABEL_STATUSES and r["verified"] is False}  # fmt: skip
    assert labelled < converged
    assert unverified
    assert not unverified & labelled  # a solve whose dispatch failed: no label
    pf = make_splits(dataset)
    assert set(pf.column("scenario_id").to_pylist()) == converged
    opf_table = make_splits(dataset, task="opf")
    assert set(opf_table.column("scenario_id").to_pylist()) == labelled
    for task in ("pf", "opf"):
        every = make_splits(dataset, task=task, only_labelled=False)
        assert every.num_rows == len(meta)
    # filtering never moves a scenario
    full = assignment(make_splits(dataset, only_labelled=False))
    assert all(full[key] == split for key, split in assignment(opf_table).items())


def test_require_controls_hold_drops_the_labels_whose_controls_move(dataset: Path) -> None:
    """``require_controls_hold`` keeps the labels whose controls hold and those of networks
    without controls (null), leaves out those whose controls would move (False), and moves no
    other scenario; it applies to ``opf`` alone."""
    opf = {r["scenario_id"]: r for r in pq.read_table(dataset / "opf" / "opf_meta").to_pylist()}
    labels = make_splits(dataset, task="opf")
    held = make_splits(dataset, task="opf", require_controls_hold=True)
    kept = set(held.column("scenario_id").to_pylist())
    dropped = set(labels.column("scenario_id").to_pylist()) - kept
    assert dropped
    assert {opf[sid]["controls_hold"] for sid in dropped} == {False}
    assert {opf[sid]["controls_hold"] for sid in kept} == {True, None}
    assert all(assignment(labels)[key] == split for key, split in assignment(held).items())
    every = make_splits(dataset, task="opf", only_labelled=False, require_controls_hold=True)
    assert every.num_rows == len(opf) - sum(r["controls_hold"] is False for r in opf.values())
    with pytest.raises(ValueError, match="require_controls_hold"):
        make_splits(dataset, require_controls_hold=True)


def test_opf_splits_need_the_opf_tables(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, NETWORKS)
    for part in (root / "opf" / "opf_meta").iterdir():
        part.unlink()
    (root / "opf" / "opf_meta").rmdir()
    with pytest.raises(FileNotFoundError):
        make_splits(root, task="opf")
    assert make_splits(root, task="opf", only_labelled=False).num_rows > 0


PINNED = [  # SHA-256 (first 16 hex) of the JSON rows (key, split), only_labelled=False
    ("in_distribution", {}, "6bc8f3d6966f99d2"),
    ("held_out_variants", {}, "8418a7284b4418a7"),
    ("held_out_feeders", {}, "b5c6ea7452900936"),
    ("held_out_source", {"test_source": "edp"}, "b5d7bedaefae2f4e"),
    ("wiring", {"test_wiring": "kron"}, "ccae0cfa2cc96571"),
    ("der_bin", {}, "6e92e0957502b630"),
    ("held_out_source", {"test_source": "csiro_enwl", "val_by": "variant"}, "04c22c21e35819ea"),
    ("wiring", {"test_wiring": "explicit"}, "07283a95bf7007ab"),
    ("held_out_source", {"test_source": "epri_ieee"}, "2285b6d3d7f0b23e"),
]


@pytest.mark.parametrize(("regime", "kwargs", "digest"), PINNED)
def test_every_regime_keeps_its_assignments(
    every_network: Path, regime: str, kwargs: dict[str, Any], digest: str
) -> None:
    """The splits as they were before the grouped splits, on networks the catalog groups too."""
    table = make_splits(every_network, regime, only_labelled=False, **kwargs)
    rows = table.select(["network_id", "variant_idx", "s", "split"]).to_pylist()
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16] == digest


def test_grouped_held_out_feeders_keep_each_group_in_one_split(grouped_dataset: Path) -> None:
    table = make_splits(grouped_dataset, "held_out_feeders", grouped=True)
    found: dict[str, set[str]] = {}
    for r in rows(table):
        found.setdefault(GROUP_OF[r["network_id"]], set()).add(r["split"])
    assert set(found) == set(GROUP_OF.values())
    assert all(len(splits) == 1 for splits in found.values()), found
    assert {next(iter(s)) for s in found.values()} == {"train", "val", "test"}


GROUPED_TRANSFER = [
    ("held_out_source", {"test_source": "epri_ieee"}),
    ("held_out_source", {"test_source": "csiro_enwl"}),
    ("held_out_source", {"test_source": "edp"}),
    ("wiring", {"test_wiring": "kron"}),
    ("wiring", {"test_wiring": "explicit"}),
]


def networks_tested(regime: str, kwargs: dict[str, Any]) -> set[str]:
    if regime == "held_out_source":
        return {n for n, (source, _) in GROUPED.items() if source == kwargs["test_source"]}
    return {n for n, (_, wiring) in GROUPED.items() if wiring == kwargs["test_wiring"]}


@pytest.mark.parametrize("val_by", ["network", "variant"])
@pytest.mark.parametrize(("regime", "kwargs"), GROUPED_TRANSFER)
def test_grouped_transfer_keeps_the_test_groups_out_of_train_and_val(
    grouped_dataset: Path, regime: str, kwargs: dict[str, Any], val_by: str
) -> None:
    """The test set is the regime's; a network outside it that shares a group with it is left out
    of the table, with a warning that names it; every other scenario keeps its row."""
    tested = networks_tested(regime, kwargs)
    test_groups = {GROUP_OF[n] for n in tested}
    left_out = {n for n in GROUPED if n not in tested and GROUP_OF[n] in test_groups}
    ungrouped = make_splits(grouped_dataset, regime, val_by=val_by, **kwargs)
    if left_out:
        with pytest.warns(UserWarning, match="share a group with the test set") as caught:
            table = make_splits(grouped_dataset, regime, val_by=val_by, grouped=True, **kwargs)
        named = set(re.findall(r"'([^']+)'", str(caught[0].message)))
        assert named == left_out
    else:
        table = make_splits(grouped_dataset, regime, val_by=val_by, grouped=True, **kwargs)
    found = {r["network_id"]: set() for r in rows(table)}
    for r in rows(table):
        found[r["network_id"]].add(r["split"])
    assert {n for n, splits in found.items() if "test" in splits} == tested
    assert all(splits == {"test"} for n, splits in found.items() if n in tested)
    trained = {n for n in found if n not in tested}
    assert not {GROUP_OF[n] for n in trained} & test_groups
    assert set(found) == set(GROUPED) - left_out
    kept = [r for r in rows(ungrouped) if r["network_id"] not in left_out]
    assert table.num_rows == len(kept)
    if val_by == "network":  # a group never spans train and val either
        groups: dict[str, set[str]] = {}
        for r in rows(table):
            groups.setdefault(GROUP_OF[r["network_id"]], set()).add(r["split"])
        assert all(len(splits) == 1 for splits in groups.values()), groups


@pytest.mark.parametrize(("regime", "kwargs"), [("held_out_feeders", {}), *GROUPED_TRANSFER])
def test_grouping_moves_only_the_networks_that_share_a_group(
    grouped_dataset: Path, regime: str, kwargs: dict[str, Any]
) -> None:
    """A network without a catalog group (a user's own included) keeps its split."""
    alone = {n for n, g in GROUP_OF.items() if g == n}
    assert "my/feeder" in alone
    before = assignment(make_splits(grouped_dataset, regime, **kwargs))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the networks left out
        after = assignment(make_splits(grouped_dataset, regime, grouped=True, **kwargs))
    assert {k: v for k, v in after.items() if k[0] in alone} == {
        k: v for k, v in before.items() if k[0] in alone
    }


@pytest.mark.parametrize(
    ("regime", "kwargs", "options"),
    [
        ("held_out_feeders", {}, []),
        ("in_distribution", {"fractions": (0.0, 0.0, 1.0)}, ["--fractions", "0", "0", "1"]),
        ("held_out_source", {"test_source": "epri_ieee"}, ["--test-source", "epri_ieee"]),
        ("wiring", {"test_wiring": "explicit"}, ["--test-wiring", "explicit"]),
    ],
)
def test_an_empty_train_or_test_split_is_refused(
    tmp_path: Path, every_network: Path, regime: str, kwargs: dict[str, Any], options: list[str]
) -> None:
    """One network, held out as a whole, leaves train or test empty: refused, by the command too,
    unless ``allow_empty``, which returns the splits a larger dataset gives it."""
    root = write_dataset(tmp_path, {"ieee13": ("epri_ieee", "kron")})
    counts = r"\(train \d+, val \d+, test \d+ of \d+ scenarios\)"
    refused = rf"^{regime}: empty (train|test|train and test) split {counts}"
    with pytest.raises(ValueError, match=refused):
        make_splits(root, regime, **kwargs)
    result = cli(root, "--regime", regime, *options)
    assert result.exit_code == 2
    assert f"{regime}: empty" in result.output
    alone = assignment(make_splits(root, regime, allow_empty=True, **kwargs))
    bigger = assignment(make_splits(every_network, regime, allow_empty=True, **kwargs))
    assert {k: v for k, v in bigger.items() if k[0] == "ieee13"} == alone


def test_the_hash_is_the_documented_one() -> None:
    text = json.dumps(["in_distribution", "edp/rural", 3, 17], separators=(",", ":"))
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    expected = (int.from_bytes(digest[:8], "big") >> 11) / 2**53
    assert bucket("in_distribution", "edp/rural", 3, 17) == expected
    assert 0.0 <= expected < 1.0
    assert bucket("held_out_variants", "edp/rural", 3, 17) != expected  # salted by regime


def test_round_trip_and_counts(dataset: Path, tmp_path: Path) -> None:
    table = make_splits(dataset, "held_out_feeders")
    path = write_splits(table, tmp_path / "sub" / "splits.parquet")
    back = read_splits(path)
    assert back.equals(table)
    assert split_counts(back) == split_counts(table)
    assert set(split_counts(table)) == {"train", "val", "test"}


def test_a_table_off_the_schema_is_refused(dataset: Path, tmp_path: Path) -> None:
    table = make_splits(dataset)
    with pytest.raises(ValueError, match="schema"):
        write_splits(table.drop_columns(["scenario_id"]), tmp_path / "x.parquet")
    renamed = table.set_column(4, SPLIT_SCHEMA.field("split"), pa.array(["dev"] * table.num_rows))
    with pytest.raises(ValueError, match="unknown split"):
        write_splits(renamed, tmp_path / "y.parquet")
    pq.write_table(table.drop_columns(["s"]), tmp_path / "z.parquet")
    with pytest.raises(ValueError, match="schema"):
        read_splits(tmp_path / "z.parquet")


def test_a_scenario_in_two_splits_is_refused(dataset: Path, tmp_path: Path) -> None:
    """Written or read; a row given twice with the same split contradicts nothing."""
    table = make_splits(dataset)
    i = table["split"].to_pylist().index("test")
    row = table.slice(i, 1)
    path = tmp_path / "twice.parquet"
    write_splits(pa.concat_tables([table, row]), path)
    assert read_splits(path).num_rows == table.num_rows + 1
    train = row.set_column(4, SPLIT_SCHEMA.field("split"), pa.array(["train"]))
    both = pa.concat_tables([table, train])
    with pytest.raises(ValueError, match="more than one split"):
        write_splits(both, tmp_path / "x.parquet")
    pq.write_table(both, path)
    with pytest.raises(ValueError, match="more than one split"):
        read_splits(path)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"regime": "random"}, "unknown split regime"),
        ({"fractions": (0.5, 0.5, 0.5)}, "fractions"),
        ({"fractions": (1.2, -0.1, -0.1)}, "fractions"),
        ({"fractions": (0.5, 0.5)}, "fractions"),
        ({"regime": "held_out_source"}, "test_source"),
        ({"regime": "held_out_source", "test_source": "nowhere"}, "test_source"),
        ({"regime": "wiring", "test_wiring": "mixed"}, "test_wiring"),
        ({"regime": "der_bin", "test_der_min": 0.8, "test_der_max": 0.2}, "test_der_min"),
        ({"regime": "der_bin", "test_der_max": 1.5}, "test_der_min"),
        ({"val_fraction": 1.5}, "val_fraction"),
        ({"val_by": "bus"}, "val_by"),
        ({"task": "se"}, "task"),
        ({"grouped": True}, "grouped"),
        ({"regime": "held_out_variants", "grouped": True}, "grouped"),
        ({"regime": "der_bin", "grouped": True}, "grouped"),
    ],
)
def test_invalid_arguments_are_refused(dataset: Path, kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_splits(dataset, **kwargs)


def test_a_generated_dataset_splits(tmp_path: Path) -> None:
    """On a dataset written by the generator: one row per converged scenario, every regime (two
    networks of one source, 2 variants each, all at PV share 0.5: a part can be empty)."""
    from gridfm_datakit_distr.solve.executor import generate
    from tests.test_executor import catalog, config

    generate(config(), tmp_path / "out", catalog=catalog(tmp_path), root=tmp_path)
    root = tmp_path / "out"
    meta = pq.read_table(root / "scenarios" / "scenario_meta").to_pylist()
    converged = {r["scenario_id"] for r in meta if r["pf_status"] == "converged"}
    extra = {"held_out_source": {"test_source": "src"}, "wiring": {"test_wiring": "explicit"}}
    for regime in REGIMES:
        table = make_splits(root, regime, allow_empty=True, **extra.get(regime, {}))
        assert set(table.column("scenario_id").to_pylist()) == converged, regime
    wiring = make_splits(root, "wiring", allow_empty=True)
    assert {r["network_id"] for r in rows(wiring) if r["split"] == "test"} == {"t/feeder"}


# ----------------------------------------------------------------------------- command line


def cli(*args: str | Path) -> Any:
    from typer.testing import CliRunner

    from gridfm_datakit_distr.cli import app

    return CliRunner().invoke(app, ["splits", *map(str, args)])


CLI_CASES: list[tuple[list[str], dict[str, Any]]] = [  # options -> make_splits keywords
    ([], {}),
    (["--regime", "held_out_variants", "--fractions", "0.6", "0.1", "0.3"],
     {"regime": "held_out_variants", "fractions": (0.6, 0.1, 0.3)}),
    (["--regime", "held_out_feeders"], {"regime": "held_out_feeders"}),
    (["--regime", "held_out_feeders", "--grouped"],
     {"regime": "held_out_feeders", "grouped": True}),
    (["--regime", "held_out_source", "--test-source", "edp", "--val-by", "variant",
      "--val-fraction", "0.3"],
     {"regime": "held_out_source", "test_source": "edp", "val_by": "variant",
      "val_fraction": 0.3}),
    (["--regime", "wiring", "--test-wiring", "kron"], {"regime": "wiring", "test_wiring": "kron"}),
    (["--regime", "der_bin", "--test-der-min", "0", "--test-der-max", "0.4"],
     {"regime": "der_bin", "test_der_min": 0.0, "test_der_max": 0.4}),
    (["--task", "opf"], {"task": "opf"}),
    (["--all-scenarios"], {"only_labelled": False}),
    (["--regime", "der_bin", "--task", "opf", "--all-scenarios"],
     {"regime": "der_bin", "task": "opf", "only_labelled": False}),
]  # fmt: skip


def test_the_command_covers_every_regime() -> None:
    assert {kwargs.get("regime", "in_distribution") for _, kwargs in CLI_CASES} == set(REGIMES)
    shown = cli("--help")
    assert shown.exit_code == 0
    assert all(regime in shown.output for regime in REGIMES)


@pytest.mark.parametrize(("args", "kwargs"), CLI_CASES)
def test_the_command_prints_the_counts_and_writes_the_table(
    dataset: Path, tmp_path: Path, args: list[str], kwargs: dict[str, Any]
) -> None:
    """Without --out it prints the counts and writes nothing; with it, it also writes the table
    of make_splits."""
    expected = make_splits(dataset, **kwargs)
    c = split_counts(expected)
    counts = (
        f"train {c['train']}, val {c['val']}, test {c['test']} of {expected.num_rows} scenarios"
    )
    preview = cli(dataset, *args)
    assert preview.exit_code == 0, preview.output
    assert preview.output.endswith(f"{counts}\n")
    assert list(tmp_path.iterdir()) == []
    out = tmp_path / "splits" / "s.parquet"
    written = cli(dataset, "--out", out, *args)
    assert written.exit_code == 0, written.output
    assert written.output == f"{preview.output}splits: {out}\n"
    assert read_splits(out).equals(expected)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (["--regime", "random"], "unknown split regime"),
        (["--fractions", "0.5", "0.5", "0.5"], "fractions"),
        (["--fractions", "0.5", "0.5"], "--fractions"),
        (["--regime", "held_out_source"], "test_source"),
        (["--regime", "held_out_source", "--test-source", "nowhere"], "test_source"),
        (["--regime", "wiring", "--test-wiring", "mixed"], "test_wiring"),
        (["--regime", "der_bin", "--test-der-min", "0.8", "--test-der-max", "0.2"],
         "test_der_min"),
        (["--val-fraction", "1.5"], "val_fraction"),
        (["--val-by", "bus"], "val_by"),
        (["--task", "se"], "task"),
        (["--test-der-min", "x"], "--test-der-min"),
    ],
)  # fmt: skip
def test_invalid_options_exit_2(dataset: Path, tmp_path: Path, args: list[str], match: str) -> None:
    out = tmp_path / "s.parquet"
    result = cli(dataset, "--out", out, *args)
    assert result.exit_code == 2, result.output
    assert match in result.output
    assert not out.exists()


def test_the_command_names_the_networks_left_out(grouped_dataset: Path) -> None:
    args = ["--regime", "held_out_source", "--test-source", "csiro_enwl", "--grouped"]
    result = cli(grouped_dataset, *args)
    assert result.exit_code == 0, result.output
    assert "share a group with the test set" in result.output
    assert "'ieee_eulv'" in result.output


def test_the_command_names_the_networks_left_out_when_that_empties_train(tmp_path: Path) -> None:
    root = write_dataset(
        tmp_path,
        {
            "csiro_enwl/n01_f1": ("csiro_enwl", "explicit"),
            "ieee_eulv": ("epri_ieee", "kron"),
            "ieee13": ("epri_ieee", "kron"),
        },
    )
    result = cli(root, "--regime", "held_out_source", "--test-source", "epri_ieee", "--grouped")
    assert result.exit_code == 2
    named = r"note: .*share a group with the test set: \['csiro_enwl/n01_f1'\]"
    assert re.search(named, result.output)
    assert re.search(r"empty train split \(.*; \d+ more left out", result.output)


def test_a_catalog_id_of_another_source_is_alone_in_its_group(tmp_path: Path) -> None:
    """The catalog's groups are its networks': a network with a catalog id and another source (a
    custom network of a dataset made before a catalog network took its id) is alone."""
    root = write_dataset(
        tmp_path,
        {
            "csiro_enwl/n01_f1": ("csiro_enwl", "explicit"),
            "ieee_eulv": ("local", "kron"),
            "ieee13": ("epri_ieee", "kron"),
        },
    )
    ungrouped = make_splits(root, "held_out_source", test_source="csiro_enwl")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing left out
        grouped = make_splits(root, "held_out_source", test_source="csiro_enwl", grouped=True)
    assert assignment(grouped) == assignment(ungrouped)


def test_the_command_needs_a_dataset_and_its_labels(tmp_path: Path) -> None:
    result = cli(tmp_path)
    assert result.exit_code == 2
    assert "is not a dataset" in result.output
    root = write_dataset(tmp_path / "pf_only", NETWORKS)
    for part in (root / "opf" / "opf_meta").iterdir():
        part.unlink()
    (root / "opf" / "opf_meta").rmdir()
    result = cli(root, "--task", "opf")
    assert result.exit_code == 2
    assert "no table" in result.output
    assert "opf_meta" in result.output
    assert cli(root, "--task", "opf", "--all-scenarios").exit_code == 0


def test_the_evaluation_imports_no_engine() -> None:
    code = (
        "import sys, gridfm_datakit_distr.evaluation\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('opendssdirect', 'dss', 'casadi')"
        " or m.startswith('gridfm_datakit_distr.engine')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_an_earlier_schema_without_controls_hold(tmp_path: Path) -> None:
    """A dataset before schema 2.3.0 has no ``opf_meta.controls_hold`` column: the splits read
    the OPF labels without it, and ``require_controls_hold`` leaves no scenario out (against the
    dataset with the column, it does)."""
    root = write_dataset(tmp_path / "old", NETWORKS)
    part = root / "opf" / "opf_meta" / "part-0.parquet"
    pq.write_table(pq.read_table(part).drop_columns(["controls_hold"]), part)
    labelled = make_splits(root, task="opf")
    assert labelled.num_rows
    held = make_splits(root, task="opf", require_controls_hold=True)
    assert held.equals(labelled)  # no column: no scenario is left out
    with_hold = write_dataset(tmp_path / "new", NETWORKS)
    fewer = make_splits(with_hold, task="opf", require_controls_hold=True)
    assert fewer.num_rows < make_splits(with_hold, task="opf").num_rows
