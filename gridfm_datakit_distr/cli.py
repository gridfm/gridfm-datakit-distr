"""Command-line interface: ``gridfm_datakit_distr <command>``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from gridfm_datakit_distr import __version__

if TYPE_CHECKING:
    from gridfm_datakit_distr.config.schema import GenerationConfig
    from gridfm_datakit_distr.networks.catalog import Source
    from gridfm_datakit_distr.solve.executor import Job

app = typer.Typer(
    name="gridfm_datakit_distr",
    no_args_is_help=True,
    add_completion=False,
)

CacheOpt = Annotated[
    Path | None,
    typer.Option("--cache", help="Cache directory (default: $GRIDFM_DISTR_CACHE or ~/.cache/...)."),
]
DatasetArg = Annotated[Path, typer.Argument(help="Dataset directory (with manifest.json).")]


@app.callback()
def main() -> None:
    """Generate PF/OPF datasets for three-phase unbalanced distribution networks."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def fetch(
    idents: Annotated[
        list[str] | None,
        typer.Argument(help="Source or network ids, e.g. ieee13, csiro_enwl, edp."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config",
            help="Also download the PVGIS series a generation config needs "
            "(scenarios.pv_profile.provider: pvgis), one per location and orientation class.",
        ),
    ] = None,
    from_file: Annotated[
        Path | None,
        typer.Option(
            "--from-file",
            help="Install from a local copy: a directory with the source's files "
            "(or the file itself for single-file sources). Checksums are verified.",
        ),
    ] = None,
    allow_unverified: Annotated[
        bool,
        typer.Option(
            "--allow-unverified",
            help="Accept files without a manifest checksum and write their SHA-256 to "
            "<cache>/<source>.unverified.sha256 for review.",
        ),
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="Download even if cached.")] = False,
    cache: CacheOpt = None,
) -> None:
    """Download catalog sources (and a config's PVGIS series) into the cache and verify their
    checksums."""
    from gridfm_datakit_distr.networks.catalog import CatalogError, load_catalog
    from gridfm_datakit_distr.networks.fetch import FetchError, fetch_source

    if not idents and config_path is None:
        typer.echo("error: give source or network ids, or --config", err=True)
        raise typer.Exit(2)
    catalog = load_catalog()
    try:
        sources = {src.id: src for src in (catalog.source_for(i) for i in idents or [])}
    except CatalogError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if from_file is not None and len(sources) != 1:
        typer.echo("error: --from-file needs exactly one source", err=True)
        raise typer.Exit(2)

    for source in sources.values():
        try:
            result = fetch_source(
                source,
                root=cache,
                from_path=from_file,
                allow_unverified=allow_unverified,
                force=force,
            )
        except FetchError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        if result.skipped:
            typer.echo(f"{source.id}: already fetched and verified ({result.directory})")
            continue
        typer.echo(f"{source.id}: {result.n_files} files installed in {result.directory}")
        if result.lock_file is not None:
            typer.echo(
                f"{source.id}: {len(result.unverified)} files have no manifest checksum; "
                f"review {result.lock_file} and add it to networks/manifests/{source.id}.sha256"
            )
    if config_path is not None:
        _fetch_pvgis(config_path, force, cache)


def _fetch_pvgis(config_path: Path, force: bool, cache: Path | None) -> None:
    """Download the PVGIS series of a config, one per location and orientation class
    (``fetch --config``)."""
    from gridfm_datakit_distr.config.load import ConfigError, load_config, select_networks
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.scenarios.pvgis import (
        PVGISError,
        class_settings,
        fetch_series,
        location_of,
    )

    catalog = load_catalog()
    try:
        config = load_config(config_path, catalog)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    profile = config.scenarios.pv_profile
    if profile.provider != "pvgis":
        typer.echo(f"{config_path}: no PVGIS series needed (provider {profile.provider})")
        return
    locations = {
        location_of(profile.pvgis, s.network_id) for s in select_networks(config.networks, catalog)
    }
    for location in sorted(locations, key=lambda loc: (loc.lat, loc.lon)):
        for settings in class_settings(profile.pvgis):
            try:
                path, series, downloaded = fetch_series(settings, location, cache, force=force)
            except PVGISError as exc:
                typer.echo(f"error: {exc}", err=True)
                raise typer.Exit(1) from exc
            state = "downloaded" if downloaded else "already fetched and verified"
            typer.echo(
                f"pvgis {location.lat}, {location.lon}: {state} ({path}; {series.radiation_db}, "
                f"slope {series.slope_deg:g}, azimuth {series.azimuth_deg:g}, "
                f"sha256 {series.sha256})"
            )


@app.command()
def inspect(
    network_id: Annotated[str, typer.Argument(help="Network id, e.g. ieee13, csiro_enwl/n02_f5.")],
    passport_dir: Annotated[
        Path | None,
        typer.Option("--passport-dir", help="Also write the passport to <dir>/<network_id>.json."),
    ] = None,
    cache: CacheOpt = None,
) -> None:
    """Prepare a network (recipe, normalisation, base case) and print its summary."""
    from gridfm_datakit_distr.networks.catalog import CatalogError, load_catalog
    from gridfm_datakit_distr.networks.passport import build_passport, inspect_text, write_passport
    from gridfm_datakit_distr.networks.prepare import prepare_network

    catalog = load_catalog()
    try:
        network = catalog.network(network_id)
    except CatalogError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    _ensure_cached([catalog.source(network.source)], cache)
    passport = build_passport(prepare_network(network, root=cache), catalog)
    typer.echo(inspect_text(passport), nl=False)
    if passport_dir is not None:
        typer.echo(f"passport: {write_passport(passport, passport_dir)}")


@app.command()
def validate(
    idents: Annotated[
        list[str],
        typer.Argument(
            help="Network ids, source ids (all their networks) or 'all' (every "
            "network whose source is in the cache)."
        ),
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Directory for <network_id>.json and summary.md.")
    ] = Path("validation"),
    golden: Annotated[
        Path | None,
        typer.Option("--golden", help="Golden-file directory for check C7 (a missing file fails)."),
    ] = None,
    cache: CacheOpt = None,
) -> None:
    """Run the conformance suite (C1-C7, bases, setpoints) and write the reports."""
    from gridfm_datakit_distr.networks.cache import is_fetched
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.validate.report import write_reports
    from gridfm_datakit_distr.validate.suite import validate_network

    catalog = load_catalog()
    fetched = {s for s in catalog.sources if is_fetched(catalog.source(s), cache)}
    ids: list[str] = []
    for ident in idents:
        if ident == "all":
            ids += [n for n, net in catalog.networks.items() if net.source in fetched]
        elif ident in catalog.sources:
            ids += [n for n, net in catalog.networks.items() if net.source == ident]
        elif ident in catalog.networks:
            ids.append(ident)
        else:
            typer.echo(f"error: unknown network or source {ident!r}", err=True)
            raise typer.Exit(2)
    ids = list(dict.fromkeys(ids))
    needed = sorted({catalog.network(i).source for i in ids})
    missing = sorted(set(needed) - fetched)
    if missing:
        typer.echo(f"error: sources not fetched: {', '.join(missing)}", err=True)
        raise typer.Exit(1)
    if not ids:
        typer.echo("error: no network to validate (nothing fetched?)", err=True)
        raise typer.Exit(1)
    _ensure_cached([catalog.source(s) for s in needed], cache)
    results = []
    for network_id in ids:
        result = validate_network(catalog.network(network_id), root=cache, golden_dir=golden)
        results.append(result)
        failures = [f"{c.id}: {c.detail}" for c in result.checks if c.status == "fail"]
        verdict = "pass" if result.passed else f"FAIL {result.error or '; '.join(failures)}"
        typer.echo(f"{network_id}: {verdict} ({result.seconds:.1f} s)")
    summary = write_reports(results, out)
    n_failed = sum(not r.passed for r in results)
    typer.echo(f"{len(results) - n_failed}/{len(results)} pass; summary: {summary}")
    if n_failed:
        raise typer.Exit(1)


def _require_dataset(dataset: Path) -> None:
    """Exit 2 unless ``dataset`` holds a dataset's manifest."""
    from gridfm_datakit_distr.io.manifest import MANIFEST

    if not (dataset / MANIFEST).exists():
        typer.echo(f"error: {dataset} is not a dataset (no {MANIFEST})", err=True)
        raise typer.Exit(2)


def _ensure_cached(sources: list[Source], cache: Path | None) -> None:
    """Exit 1 unless every one of ``sources`` is fetched, its files unchanged since."""
    from gridfm_datakit_distr.networks.fetch import FetchError, ensure_cached

    for source in sources:
        try:
            ensure_cached(source, cache)
        except FetchError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc


@app.command()
def generate(
    config_path: Annotated[
        Path, typer.Argument(help="Generation config (YAML); keys in docs/manual/config.md.")
    ],
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Print the counts of scenarios, units and nodes; write nothing."
        ),
    ] = False,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="Overrides settings.data_dir.")
    ] = None,
    processes: Annotated[
        int | None,
        typer.Option("--processes", min=1, help="Overrides settings.num_processes."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite", help="Replace a dataset of another config (settings.overwrite)."
        ),
    ] = False,
    cache: CacheOpt = None,
) -> None:
    """Generate a dataset from a config, or resume it (same config); --dry-run counts it."""
    from gridfm_datakit_distr.config.load import ConfigError, load_config, select_networks
    from gridfm_datakit_distr.io.manifest import EXECUTION_ONLY
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.networks.fetch import FetchError
    from gridfm_datakit_distr.scenarios.pvgis import PVGISError
    from gridfm_datakit_distr.solve.executor import GenerationError, preflight
    from gridfm_datakit_distr.solve.executor import generate as run_generation

    catalog = load_catalog()
    updates: dict[str, object] = {}
    if data_dir is not None:
        updates["data_dir"] = str(data_dir)
    if processes is not None:
        updates["num_processes"] = processes
    if overwrite:
        updates["overwrite"] = True
    assert set(updates) <= set(EXECUTION_ONLY)  # not part of the config hash
    try:
        config = load_config(config_path, catalog)
        settings = config.settings.model_copy(update=updates)
        config = config.model_copy(update={"settings": settings})
        if config.networks.neutral_representation == "explicit":
            kron = [
                s.network_id
                for s in select_networks(config.networks, catalog)
                if s.representation is None and catalog.network(s.network_id).neutral == "kron"
            ]
            if kron:  # `explicit` loads each network's own model: say when that has no neutral
                typer.echo(
                    f"note: no explicit neutral in {', '.join(kron)} (Kron-reduced source model)"
                )
        checked = preflight(config, catalog, cache, require_fetched=True, source=str(config_path))
        out = Path(config.settings.data_dir) / config.dataset_name
        if dry_run:
            typer.echo(_dry_run(config, checked.jobs, cache, out), nl=False)
            return
        manifest = run_generation(config, out, catalog=catalog, root=cache, preflight_data=checked)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    except (GenerationError, FetchError, PVGISError) as exc:  # FetchError: a file changed
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    failed = [u for u in manifest.units.values() if u.status != "done"]
    from gridfm_datakit_distr.stats.compute import summary, summary_text

    typer.echo(summary_text(summary(out)), nl=False)
    for net in (n for n in manifest.networks if n.get("dg", {"status": "ok"})["status"] != "ok"):
        typer.echo(f"warning: {net['network_id']} gets no DG ({net['dg']['status']})")
    typer.echo(f"dataset: {out}")
    if failed:
        typer.echo(f"error: {len(failed)} unit(s) failed, e.g. {failed[0].message}", err=True)
        raise typer.Exit(1)


def _dry_run(config: GenerationConfig, jobs: list[Job], cache: Path | None, out: Path) -> str:
    """Counts of a generation: scenarios, work units, and each network's nodes and customers."""
    from gridfm_datakit_distr.networks.prepare import customers_of, load_network
    from gridfm_datakit_distr.solve.executor import plan_units
    from gridfm_datakit_distr.solve.pf_batch import prepare_options

    options = prepare_options(config)
    n_variants = config.variants.n_variants
    n_scenarios = config.scenarios.n_scenarios_per_variant
    units = plan_units(config, jobs)
    lines = [
        f"dataset {config.dataset_name} -> {out}",
        f"{len(jobs)} network(s) x {n_variants} variant(s) x {n_scenarios} scenarios = "
        f"{len(jobs) * n_variants * n_scenarios} scenarios in {len(units)} units of at most "
        f"{config.settings.chunk_size}",
        "network: nodes, customers",
    ]
    for job in jobs:
        prepared = load_network(job.network, options, cache)
        lines.append(
            f"  {job.network.id}: {len(prepared.model.nodes)} nodes, "
            f"{len(customers_of(prepared))} customers"
        )
    return "\n".join(lines) + "\n"


@app.command()
def stats(
    dataset: DatasetArg,
    plots: Annotated[
        bool, typer.Option("--plots", help="Also write PNG figures (needs the 'plots' extra).")
    ] = False,
) -> None:
    """Statistics of a generated dataset: summary, voltages, neutral voltage, unbalance (VUF),
    loadings and violation rates, and the OPF labels' statuses if any; writes
    <dataset>/stats/stats.json."""
    from gridfm_datakit_distr.io.manifest import Manifest
    from gridfm_datakit_distr.stats import plots as figures
    from gridfm_datakit_distr.stats.compute import summary, summary_text
    from gridfm_datakit_distr.stats.physics import physics, report_text, write_report

    _require_dataset(dataset)
    if plots and not figures.available():
        typer.echo("error: --plots needs matplotlib: install the 'plots' extra", err=True)
        raise typer.Exit(2)
    s = summary(dataset)
    typer.echo(summary_text(s), nl=False)
    limits = Manifest.load(dataset).config["networks"]["voltage_limits"]
    vmin, vmax = float(limits["vmin_pu"]), float(limits["vmax_pu"])
    found = physics(dataset, vmin, vmax)
    typer.echo(report_text(found), nl=False)
    typer.echo(f"statistics: {write_report(dataset, found, vmin, vmax, opf=s.opf or None)}")
    if plots:
        for path in figures.write_plots(dataset, found):
            typer.echo(f"figure: {path}")


@app.command()
def croissant(
    dataset: DatasetArg,
    validate: Annotated[
        bool,
        typer.Option(
            "--validate/--no-validate",
            help="Validate with mlcroissant (needs the 'croissant' extra).",
        ),
    ] = True,
) -> None:
    """Write <dataset>/croissant.json (Croissant 1.0 metadata) and validate it."""
    from gridfm_datakit_distr.io import croissant as metadata

    _require_dataset(dataset)
    path = metadata.write_croissant(dataset)
    typer.echo(f"croissant: {path}")
    if not validate:
        return
    try:
        warnings = metadata.validate(path)
    except ImportError as exc:
        typer.echo("error: validation needs mlcroissant: install the 'croissant' extra", err=True)
        raise typer.Exit(2) from exc
    except Exception as exc:  # mlcroissant.ValidationError: the report lists the errors
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    for w in warnings:
        typer.echo(f"warning: {w}")
    typer.echo("valid (mlcroissant)")


@app.command("export-posseq")
def export_posseq(
    dataset: DatasetArg,
    out: Annotated[
        Path, typer.Option("--out", help="Directory for <network_id>/raw (graphkit's data_path).")
    ],
    networks: Annotated[
        list[str] | None, typer.Option("--network", help="Only this network (repeatable).")
    ] = None,
    processes: Annotated[
        int, typer.Option("--processes", min=1, help="Processes (one variant each at a time).")
    ] = 1,
) -> None:
    """Export the positive-sequence equivalent of a dataset in gridfm-datakit's layout (the input
    of the balanced GENCO), computed from the stored three-phase solutions; one directory per
    network. Exit 1 if a view raised an error."""
    from gridfm_datakit_distr.views.posseq_export import export_posseq as run_export

    _require_dataset(dataset)
    try:
        results = run_export(dataset, out, networks, processes)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    errors = 0
    for r in results:
        views = ", ".join(f"{status} {n}" for status, n in r.statuses.items()) or "none"
        where = f" in {r.raw_dir}" if r.scenarios else ""
        typer.echo(f"{r.network_id}: {r.scenarios} scenarios{where} (views: {views})")
        errors += r.statuses.get("error", 0)
    if errors:
        typer.echo(f"error: {errors} views raised; see posseq_scenarios.parquet", err=True)
        raise typer.Exit(1)


@app.command("setup-julia")
def setup_julia() -> None:
    """Install and precompile Julia for the OPF cross-checks (needs the 'julia' extra).

    Julia and PowerModelsDistribution only cross-check the OPF in tests: the OPF labels do not
    use them."""
    from gridfm_datakit_distr.opf.julia_env import setup

    for key, value in setup().items():
        shown = f"{value:.1f} s" if isinstance(value, float) else value
        typer.echo(f"{key}: {shown}")
