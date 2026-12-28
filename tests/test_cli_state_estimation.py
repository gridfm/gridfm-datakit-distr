"""``gridfm_datakit_distr dsse-export`` and ``dsse-evaluate``: a bundle written once, the flat
baseline scored, exact estimates scored without error in any row order, estimates made for
another study, dataset or noise realisation refused, and a file without provenance scored only
on request, marked unverified."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gridfm_datakit_distr.cli import app
from gridfm_datakit_distr.evaluation.state_estimation import SUBSETS
from gridfm_datakit_distr.measurements.config import MeasurementConfig, dump_measurement_config
from gridfm_datakit_distr.views.state_estimation import (
    MANIFEST_FILE,
    StateEstimationDataset,
    export_dsse_bundle,
    write_estimates_parquet,
)
from tests.test_measurement_dataset import STUDY
from tests.test_state_estimation_view import lv_dataset


def cli(*args: str | Path) -> Any:
    return CliRunner().invoke(app, [str(a) for a in args])


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return lv_dataset(tmp_path_factory.mktemp("se_cli"))


def study_file(folder: Path, config: MeasurementConfig = STUDY) -> Path:
    path = folder / f"{config.study}-{config.seed}.yaml"
    path.write_text(dump_measurement_config(config), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return study_file(tmp_path_factory.mktemp("study"))


@pytest.fixture(scope="module")
def manifest(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The manifest of the study's bundle: what ties estimates to it."""
    bundle = export_dsse_bundle(
        StateEstimationDataset(dataset, STUDY), tmp_path_factory.mktemp("b") / "bundle"
    )
    return report_of(bundle / MANIFEST_FILE)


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
    assert report["estimates_provenance"] == "flat_baseline"
    assert report["study_report"]["public_study_digest"] == STUDY.public_study_digest()
    assert not {"seed", "study_digest", "placement_digest"} & set(report["study_report"])


def test_exact_estimates_score_no_error_in_any_order(
    dataset: Path, study: Path, manifest: dict[str, Any], tmp_path: Path
) -> None:
    rows = truth(dataset)
    reports = []
    for name, ordered in (("sorted", rows), ("reversed", rows[::-1])):
        path = write_estimates_parquet(ordered, tmp_path / f"{name}.parquet",
                                       bundle_manifest=manifest)  # fmt: skip
        out = tmp_path / f"{name}.json"
        result = cli("dsse-evaluate", dataset, study, path, "--strict-keys", "--out", out)
        assert result.exit_code == 0, result.output
        reports.append(report_of(out))
    assert reports[0] == reports[1]
    assert reports[0]["estimates_provenance"] == "bundle"
    pooled = reports[0]["pooled"]
    summaries = [
        pooled["subsets"][name][kind] for name in SUBSETS for kind in ("mag_pu", "complex_pu")
    ]
    summaries += [pooled[name] for name in ("neutral_mag_v", "neutral_complex_v", "vuf")]
    for summary in summaries:  # every subset is populated in this study
        assert summary["count"] > 0
        assert summary["max"] <= 1e-12


def test_estimates_of_another_realization_are_refused(
    dataset: Path, manifest: dict[str, Any], tmp_path: Path
) -> None:
    """The keys of a study run again under another seed are the same samples' keys: only the
    file's provenance tells the noise realisations apart, even with --strict-keys."""
    path = write_estimates_parquet(truth(dataset), tmp_path / "est.parquet",
                                   bundle_manifest=manifest)  # fmt: skip
    reseeded = study_file(tmp_path, STUDY.with_updates(seed=STUDY.seed + 1))
    result = cli("dsse-evaluate", dataset, reseeded, path, "--strict-keys")
    assert result.exit_code == 2, result.output
    assert "error:" in result.output
    other = {
        **manifest,
        "public_study_digest": STUDY.with_updates(replicate=1).public_study_digest(),
    }
    stale = write_estimates_parquet(truth(dataset), tmp_path / "stale.parquet",
                                    bundle_manifest=other)  # fmt: skip
    result = cli("dsse-evaluate", dataset, study_file(tmp_path), stale)
    assert result.exit_code == 2, result.output
    assert "error:" in result.output


def test_estimates_without_provenance_are_scored_on_request_only(
    dataset: Path, study: Path, manifest: dict[str, Any], tmp_path: Path
) -> None:
    import pyarrow.parquet as pq

    external = write_estimates_parquet(truth(dataset), tmp_path / "external.parquet")
    result = cli("dsse-evaluate", dataset, study, external)
    assert result.exit_code == 2
    assert "--allow-unverified" in result.output
    out = tmp_path / "report.json"
    result = cli("dsse-evaluate", dataset, study, external, "--allow-unverified", "--out", out)
    assert result.exit_code == 0, result.output
    assert "unverified" in result.output
    assert report_of(out)["estimates_provenance"] == "unverified"
    # part of the provenance: never taken for none
    table = pq.read_table(write_estimates_parquet(truth(dataset), tmp_path / "full.parquet",
                                                  bundle_manifest=manifest))  # fmt: skip
    (first, *_) = table.schema.metadata
    partial = tmp_path / "incomplete.parquet"
    pq.write_table(table.replace_schema_metadata({first: table.schema.metadata[first]}), partial)
    for flags in ((), ("--allow-unverified",)):
        result = cli("dsse-evaluate", dataset, study, partial, *flags)
        assert result.exit_code == 2, result.output
        assert "provenance" in result.output


def test_partial_estimates(
    dataset: Path, study: Path, manifest: dict[str, Any], tmp_path: Path
) -> None:
    rows = truth(dataset)
    partial = write_estimates_parquet(rows[1:], tmp_path / "partial.parquet",
                                      bundle_manifest=manifest)  # fmt: skip
    assert cli("dsse-evaluate", dataset, study, partial, "--strict-keys").exit_code == 2
    out = tmp_path / "report.json"
    result = cli("dsse-evaluate", dataset, study, partial, "--out", out)
    assert result.exit_code == 0, result.output
    assert report_of(out)["counts"]["n_missing"] == 1
    for args in ((), (partial, "--flat-baseline")):
        result = cli("dsse-evaluate", dataset, study, *args)
        assert result.exit_code == 2
        assert "one of them" in result.output


def test_dsse_evaluate_spool_full_exits_1_with_tmpdir_hint(
    dataset: Path, study: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When temporary spool files run out of disk space, dsse-evaluate exits 1 with the TMPDIR
    hint (matching evaluate) and leaves --out untouched."""
    import errno

    from gridfm_datakit_distr.evaluation import state_estimation as eval_se

    def full(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(eval_se, "ErrorSpool", full)
    out = tmp_path / "report.json"
    result = cli("dsse-evaluate", dataset, study, "--flat-baseline", "--out", out)
    assert result.exit_code == 1, result.output
    assert "TMPDIR" in result.output
    assert "No space left on device" in result.output
    assert not out.exists()
