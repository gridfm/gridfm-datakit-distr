"""``gridfm_datakit_distr dsse-export`` and ``dsse-evaluate``: a bundle written once, the flat
baseline scored, exact estimates scored without error and stale estimates refused."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.evaluation.state_estimation import SUBSETS
from gridfm_datakit_distr.measurements.config import dump_measurement_config
from gridfm_datakit_distr.views.state_estimation import (
    MANIFEST_FILE,
    StateEstimationDataset,
    write_estimates_parquet,
)
from tests.test_measurement_dataset import STUDY
from tests.test_state_estimation_view import lv_dataset


def cli(*args: str | Path) -> Any:
    return CliRunner().invoke(app, [str(a) for a in args])


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return lv_dataset(tmp_path_factory.mktemp("se_cli"))


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("study") / "study.yaml"
    path.write_text(dump_measurement_config(STUDY), encoding="utf-8")
    return path


def truth(dataset: Path) -> list[Any]:
    """Each eligible sample's stored voltages, as an estimate."""
    records = StateEstimationDataset(dataset, STUDY).reference_records()
    return [(r.key, "ok", r.v_true, 0.0) for r in records if r.eligible]


def report_of(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return out


def test_export_writes_a_bundle_once(dataset: Path, study: Path, tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    result = cli("dsse-export", dataset, study, out)
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    n = manifest["n_samples"]
    assert n > 0
    assert f"stream: {n} samples of {n} scenarios" in result.output
    assert "service meters:" in result.output
    assert "exclusions:" in result.output
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    again = cli("dsse-export", dataset, study, out)
    assert again.exit_code == 2
    assert "never overwritten" in again.output
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


def test_the_flat_baseline_is_scored(dataset: Path, study: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    result = cli("dsse-evaluate", dataset, study, "--flat-baseline", "--out", out)
    assert result.exit_code == 0, result.output
    assert "unmetered customers" in result.output
    assert "success rate 1" in result.output
    report = report_of(out)
    counts = report["counts"]
    assert counts["n_ok"] == counts["n_eligible"] > 0
    pairs = report["pooled"]["subsets"]["all_pairs"]["mag_pu"]
    assert pairs["count"] > 0
    assert pairs["mae"] > 1e-4
    assert report["study_report"]["public_study_digest"] == STUDY.public_study_digest()
    assert not {"seed", "study_digest", "placement_digest"} & set(report["study_report"])


def test_exact_estimates_score_no_error(dataset: Path, study: Path, tmp_path: Path) -> None:
    data = StateEstimationDataset(dataset, STUDY)
    manifest = {
        "public_study_digest": STUDY.public_study_digest(),
        "dataset_manifest_digest": data.dataset_digest,
    }
    path = write_estimates_parquet(
        truth(dataset), tmp_path / "est.parquet", bundle_manifest=manifest
    )
    out = tmp_path / "report.json"
    result = cli("dsse-evaluate", dataset, study, path, "--strict-keys", "--out", out)
    assert result.exit_code == 0, result.output
    pooled = report_of(out)["pooled"]
    summaries = [
        pooled["subsets"][name][kind] for name in SUBSETS for kind in ("mag_pu", "complex_pu")
    ]
    summaries += [pooled[name] for name in ("neutral_mag_v", "neutral_complex_v", "vuf")]
    for summary in summaries:  # every subset is populated in this study
        assert summary["count"] > 0
        assert summary["max"] <= 1e-12


def test_stale_or_partial_estimates(dataset: Path, study: Path, tmp_path: Path) -> None:
    rows = truth(dataset)
    digest = StateEstimationDataset(dataset, STUDY).dataset_digest
    other = {"public_study_digest": STUDY.with_updates(replicate=1).public_study_digest(),
             "dataset_manifest_digest": digest}  # fmt: skip
    stale = write_estimates_parquet(rows, tmp_path / "stale.parquet", bundle_manifest=other)
    result = cli("dsse-evaluate", dataset, study, stale)
    assert result.exit_code == 2
    assert "another study or dataset" in result.output
    partial = write_estimates_parquet(rows[1:], tmp_path / "partial.parquet")
    assert cli("dsse-evaluate", dataset, study, partial, "--strict-keys").exit_code == 2
    out = tmp_path / "report.json"
    result = cli("dsse-evaluate", dataset, study, partial, "--out", out)
    assert result.exit_code == 0, result.output
    assert report_of(out)["counts"]["n_missing"] == 1
    for args in ((), (partial, "--flat-baseline")):
        result = cli("dsse-evaluate", dataset, study, *args)
        assert result.exit_code == 2
        assert "one of them" in result.output
