"""Command-line interface: ``gridfm_datakit_distr <command>``."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer

from gridfm_datakit_distr import __version__

if TYPE_CHECKING:
    from gridfm_datakit_distr.config.schema import GenerationConfig
    from gridfm_datakit_distr.networks.catalog import Catalog, LocalSource, Network, Source
    from gridfm_datakit_distr.solve.executor import Job
    from gridfm_datakit_distr.views.state_estimation import StateEstimationDataset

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
    """Download catalog sources into the cache and verify their checksums."""
    from gridfm_datakit_distr.networks.catalog import CatalogError, load_catalog
    from gridfm_datakit_distr.networks.fetch import FetchError, fetch_source

    if not idents:
        typer.echo("error: give source or network ids", err=True)
        raise typer.Exit(2)
    catalog = load_catalog()
    try:
        sources = {src.id: src for src in (catalog.source_for(i) for i in idents)}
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


def _network(catalog: Catalog, ident: str) -> tuple[Network, Source | LocalSource]:
    """The network named on the command line and its provenance: an OpenDSS file (an existing
    file, or a path ending in .dss) is a local network, anything else a catalog id with an
    optional ``@<representation>``; :class:`CatalogError` if there is no such network."""
    from gridfm_datakit_distr.networks.catalog import CatalogError, local_network

    if Path(ident).is_file() or ident.lower().endswith(".dss"):
        return local_network(Path(ident))
    network_id, sep, representation = ident.partition("@")
    if sep and not representation:
        raise CatalogError(f"{ident!r}: an empty representation after '@'")
    network = catalog.network(network_id)
    if representation:
        network = network.with_representation(representation)
    return network, catalog.source(network.source)


@app.command()
def inspect(
    network_id: Annotated[
        str,
        typer.Argument(
            help="Network id, e.g. ieee13, csiro_enwl/n02_f5, csiro_enwl/n02_f5@kron, or the "
            "path of an OpenDSS master file."
        ),
    ],
    cache: CacheOpt = None,
) -> None:
    """Prepare a network (recipe, normalisation, base case) and print its summary."""
    from gridfm_datakit_distr.networks.catalog import CatalogError, LocalSource, load_catalog
    from gridfm_datakit_distr.networks.prepare import inspect_text, prepare_network

    try:
        network, source = _network(load_catalog(), network_id)
    except CatalogError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if not isinstance(source, LocalSource):  # a local network is compiled where it lies
        _ensure_cached([source], cache)
    typer.echo(inspect_text(prepare_network(network, root=cache), source.license), nl=False)


@app.command()
def validate(
    idents: Annotated[
        list[str],
        typer.Argument(
            help="Network ids (<id>@<representation> for another model), source ids (all their "
            "networks), 'all' (every network whose source is in the cache) or paths of OpenDSS "
            "master files."
        ),
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Directory for <network_id>.json and summary.md.")
    ] = Path("validation"),
    cache: CacheOpt = None,
) -> None:
    """Run the conformance suite (C1-C6, bases, setpoints) and write the reports, each named by
    its network (<id>@<representation> for another model)."""
    from dataclasses import replace

    from gridfm_datakit_distr.networks.cache import is_fetched
    from gridfm_datakit_distr.networks.catalog import LOCAL_SOURCE, CatalogError, load_catalog
    from gridfm_datakit_distr.validate.report import write_reports
    from gridfm_datakit_distr.validate.suite import validate_network

    catalog = load_catalog()
    fetched = {s for s in catalog.sources if is_fetched(catalog.source(s), cache)}
    named: dict[str, Network] = {}  # report name -> network
    for ident in idents:
        if ident == "all":
            named |= {n: net for n, net in catalog.networks.items() if net.source in fetched}
        elif ident in catalog.sources:
            named |= {n: net for n, net in catalog.networks.items() if net.source == ident}
        else:
            try:
                network, _ = _network(catalog, ident)
            except CatalogError as exc:
                typer.echo(f"error: unknown network or source {ident!r} ({exc})", err=True)
                raise typer.Exit(2) from exc
            name = network.id if network.source == LOCAL_SOURCE else ident
            if named.get(name, network) != network:  # two masters of one folder name and stem
                typer.echo(f"error: two networks named {name!r}", err=True)
                raise typer.Exit(2)
            named[name] = network
    needed = sorted({net.source for net in named.values()} - {LOCAL_SOURCE})
    missing = sorted(set(needed) - fetched)
    if missing:
        typer.echo(f"error: sources not fetched: {', '.join(missing)}", err=True)
        raise typer.Exit(1)
    if not named:
        typer.echo("error: no network to validate (nothing fetched?)", err=True)
        raise typer.Exit(1)
    _ensure_cached([catalog.source(s) for s in needed], cache)
    results = []
    for name, network in named.items():
        result = replace(validate_network(network, root=cache), network_id=name)
        results.append(result)
        failures = [f"{c.id}: {c.detail}" for c in result.checks if c.status == "fail"]
        verdict = "pass" if result.passed else f"FAIL {result.error or '; '.join(failures)}"
        typer.echo(f"{name}: {verdict} ({result.seconds:.1f} s)")
    summary = write_reports(results, out)
    n_failed = sum(not r.passed for r in results)
    typer.echo(f"{len(results) - n_failed}/{len(results)} pass; summary: {summary}")
    if n_failed:
        raise typer.Exit(1)


def _require_dataset(dataset: Path) -> None:
    """Exit 2 unless ``dataset`` holds a dataset's manifest of a schema this version reads."""
    from gridfm_datakit_distr.io.manifest import MANIFEST, Manifest
    from gridfm_datakit_distr.io.reader import check_version

    if not (dataset / MANIFEST).is_file():
        typer.echo(f"error: {dataset} is not a dataset (no {MANIFEST})", err=True)
        raise typer.Exit(2)
    try:
        check_version(Manifest.load(dataset), dataset)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc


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
            "--overwrite",
            help="Replace a dataset if its config, versions or custom circuits changed.",
        ),
    ] = False,
    cache: CacheOpt = None,
) -> None:
    """Generate a dataset from a config, or resume it (same config); --dry-run counts it."""
    from gridfm_datakit_distr.config.load import ConfigError, load_config
    from gridfm_datakit_distr.io.manifest import EXECUTION_ONLY
    from gridfm_datakit_distr.networks.catalog import load_catalog
    from gridfm_datakit_distr.networks.fetch import FetchError
    from gridfm_datakit_distr.solve.executor import GenerationError, jobs_of, preflight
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
        if updates:
            # re-validate the overrides (Settings.model_validate, not model_copy): one that
            # breaks the schema is refused as a config error, not applied unvalidated
            from pydantic import ValidationError

            from gridfm_datakit_distr.config.schema import Settings

            try:
                settings = Settings.model_validate({**config.settings.model_dump(), **updates})
            except ValidationError as exc:
                raise ConfigError(
                    str(config_path),
                    [
                        (f"settings.{'.'.join(str(part) for part in e['loc'])}", e["msg"])
                        for e in exc.errors(include_url=False)
                    ],
                ) from None
            config = config.model_copy(update={"settings": settings})
        jobs = jobs_of(config, catalog)
        if config.networks.neutral_representation == "explicit":
            kron = [
                job.network.id
                for job in jobs
                if job.representation is None and job.network.neutral == "kron"
            ]
            if kron:  # `explicit` loads each network's own model: say when that has no neutral
                typer.echo(
                    f"note: no explicit neutral in {', '.join(kron)} (Kron-reduced source model)"
                )
        checked = preflight(
            config, catalog, cache, jobs=jobs, require_fetched=True, source=str(config_path)
        )
        out = Path(config.settings.data_dir) / config.dataset_name
        if dry_run:
            typer.echo(_dry_run(config, checked.jobs, cache, out), nl=False)
            return
        manifest = run_generation(config, out, catalog=catalog, root=cache, preflight_data=checked)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    except (GenerationError, FetchError) as exc:  # FetchError: a file changed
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
    """Counts of a generation: scenarios, work units, and each network's nodes and customers.

    For QSTS configs, shows trajectories, input rows, control ticks, outputs and parts
    separately. Reads profiles and compiles networks but draws no random numbers: the generation
    state is not advanced.
    """
    from gridfm_datakit_distr.config.schema import QstsScenarios
    from gridfm_datakit_distr.networks.prepare import customers_of, load_network
    from gridfm_datakit_distr.solve.executor import check_units, plan_units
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
    ]
    if isinstance(config.scenarios, QstsScenarios):
        t = config.scenarios.trajectories
        c = config.scenarios.controls
        plan = config.scenarios.plan(config.settings.chunk_size)
        lines += [
            f"qsts: {plan.n_paths} trajectory(ies) x {t.steps} outputs = "
            f"{plan.n_outputs} observations per variant",
            f"  input rows: {plan.consumed_input_rows} per variant "
            f"({t.warmup_steps} warm-up + {t.steps} outputs x {plan.rows_per_output} "
            "per path)",
            f"  control ticks: {plan.fixed_ticks} per variant "
            f"({plan.ticks_per_input_row} per input row of {t.input_step_s} s at {c.step_s} s)",
            f"  output parts: {plan.n_parts} per variant (lengths {plan.part_lengths()})",
            f"  label solves: {plan.n_outputs} per variant (one frozen PF per output)",
        ]
        if config.scenarios.plans is not None:
            p = config.scenarios.plans
            n_win = len(p.window_starts(t.steps))
            lines.append(
                f"  planned windows: {plan.n_paths * n_win} per variant "
                f"({n_win} per trajectory, horizon {p.horizon}, run_id {p.run_id!r}, "
                f"replay {'on' if p.replay else 'off'})"
            )
    lines.append("network: nodes, customers")
    for job in jobs:
        prepared = load_network(job.network, options, cache)
        check_units(job.network.id, prepared.model, prepared.ctx)
        lines.append(
            f"  {job.network.id}: {len(prepared.model.nodes)} nodes, "
            f"{len(customers_of(prepared))} customers"
        )
    return "\n".join(lines) + "\n"


@app.command()
def merge(
    datasets: Annotated[
        list[Path], typer.Argument(help="Datasets to merge (directories with manifest.json).")
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Directory of the merged dataset: new or empty.")
    ],
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace a dataset already in --out.")
    ] = False,
) -> None:
    """Merge datasets of one config (other networks, more variants or scenarios) into a new
    dataset; the inputs are only read."""
    from gridfm_datakit_distr.io.merge import merge as run_merge
    from gridfm_datakit_distr.stats.compute import summary, summary_text

    try:
        manifest = run_merge(datasets, out, overwrite=overwrite)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    config = manifest.config
    typer.echo(
        f"merged {len(datasets)} datasets: {len(manifest.networks)} network(s) x "
        f"{config['variants']['n_variants']} variant(s) x "
        f"{config['scenarios']['n_scenarios_per_variant']} scenarios"
    )
    typer.echo(summary_text(summary(out)), nl=False)
    typer.echo(f"dataset: {out}")


@app.command()
def stats(
    dataset: DatasetArg,
    plots: Annotated[
        bool, typer.Option("--plots", help="Also write PNG figures (needs the 'plots' extra).")
    ] = False,
    with_diversity: Annotated[
        bool,
        typer.Option(
            "--diversity",
            help="Also compute normalized entropies, OPF active-set diversity, "
            "spatial/temporal realism, and network topology summaries.",
        ),
    ] = False,
) -> None:
    """Statistics of a generated dataset: summary, voltages, neutral voltage, unbalance (VUF),
    loadings and violation rates, and the OPF labels' statuses if any; writes
    <dataset>/stats/stats.json."""
    from gridfm_datakit_distr.io.manifest import Manifest
    from gridfm_datakit_distr.stats import plots as figures
    from gridfm_datakit_distr.stats.compute import summary, summary_text
    from gridfm_datakit_distr.stats.diversity import diversity, diversity_text
    from gridfm_datakit_distr.stats.physics import physics, report_text, write_report
    from gridfm_datakit_distr.stats.topology import topology_summary

    _require_dataset(dataset)
    if plots and not figures.available():
        typer.echo("error: --plots needs matplotlib: install the 'plots' extra", err=True)
        raise typer.Exit(2)
    limits = Manifest.load(dataset).config["networks"]["voltage_limits"]
    vmin, vmax = float(limits["vmin_pu"]), float(limits["vmax_pu"])
    try:
        s = summary(dataset)
        found = physics(dataset, vmin, vmax)
        div_data = diversity(dataset, found).to_dict() if with_diversity else None
        topo_data = topology_summary(dataset) if with_diversity else None
    except (ValueError, FileNotFoundError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(summary_text(s), nl=False)
    typer.echo(report_text(found), nl=False)
    if div_data is not None:
        typer.echo(diversity_text(div_data, topo_data), nl=False)
    path = write_report(
        dataset,
        found,
        vmin,
        vmax,
        opf=s.opf or None,
        rated=s.rated or None,
        trajectories=s.trajectories or None,
        plans=s.plans or None,
        diversity=div_data,
        topology=topo_data,
    )
    typer.echo(f"statistics: {path}")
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
            help="Also validate it with mlcroissant (needs the 'croissant' extra).",
        ),
    ] = False,
    rai: Annotated[
        Path | None,
        typer.Option(
            "--rai",
            help="YAML or JSON mapping of Croissant RAI fields (rai:dataBiases, ...) that replace "
            "the generated ones and the placeholders.",
        ),
    ] = None,
) -> None:
    """Write <dataset>/croissant.json (Croissant 1.0 metadata); --validate checks it."""
    import json

    import yaml

    from gridfm_datakit_distr.io import croissant as metadata

    _require_dataset(dataset)
    fields = None
    if rai is not None:
        load = json.loads if rai.suffix.lower() == ".json" else yaml.safe_load  # YAML: no tabs
        try:
            fields = metadata.check_rai(load(rai.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError, ValueError) as exc:  # JSONDecodeError: a ValueError
            typer.echo(f"error: {rai}: {exc}", err=True)
            raise typer.Exit(2) from exc
    path = metadata.write_croissant(dataset, rai=fields)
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


@app.command()
def splits(
    dataset: DatasetArg,
    regime: Annotated[
        str,
        typer.Option(
            "--regime",
            help="Snapshot: in_distribution, held_out_variants, held_out_feeders, "
            "held_out_source, wiring or der_bin. QSTS: temporal or temporal_held_out_feeders.",
        ),
    ] = "in_distribution",
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", help="Write the split table to this Parquet file (default: counts only)."
        ),
    ] = None,
    task: Annotated[
        str,
        typer.Option(
            "--task", help="Keep the scenarios labelled for pf (converged) or opf (OPF label)."
        ),
    ] = "pf",
    all_scenarios: Annotated[
        bool, typer.Option("--all-scenarios", help="Keep every scenario, labelled or not.")
    ] = False,
    fractions: Annotated[
        tuple[float, float, float],
        typer.Option(
            "--fractions",
            help="Train, val and test shares of in_distribution, held_out_variants, "
            "held_out_feeders and temporal (when --cutoffs is omitted).",
        ),
    ] = (0.70, 0.15, 0.15),
    test_source: Annotated[
        str | None,
        typer.Option("--test-source", help="held_out_source: the catalog source tested."),
    ] = None,
    test_wiring: Annotated[
        str,
        typer.Option("--test-wiring", help="wiring: explicit (four-wire) or kron is tested."),
    ] = "explicit",
    test_der_min: Annotated[
        float, typer.Option("--test-der-min", help="der_bin: lowest PV share tested.")
    ] = 0.5,
    test_der_max: Annotated[
        float, typer.Option("--test-der-max", help="der_bin: highest PV share tested.")
    ] = 1.0,
    val_fraction: Annotated[
        float,
        typer.Option(
            "--val-fraction",
            help="held_out_source, wiring, der_bin: val's share outside the test set.",
            show_default="0.15/0.85",
        ),
    ] = 0.15 / 0.85,
    val_by: Annotated[
        str,
        typer.Option(
            "--val-by", help="held_out_source, wiring: keep each network or variant in train/val."
        ),
    ] = "network",
    grouped: Annotated[
        bool,
        typer.Option(
            "--grouped",
            help="held_out_feeders, held_out_source, wiring: keep network groups together (the "
            "feeders of a CSIRO network, ieee_eulv with ENWL's n01_f1), not networks.",
        ),
    ] = False,
    cutoffs: Annotated[
        tuple[int, int] | None,
        typer.Option(
            "--cutoffs",
            help="temporal, temporal_held_out_feeders: chronological cutoffs (t1 t2, seconds "
            "of the source series); default: derived from --fractions.",
        ),
    ] = None,
    test_networks: Annotated[
        list[str] | None,
        typer.Option(
            "--test-network",
            help="temporal_held_out_feeders: network id held out for test (repeatable).",
        ),
    ] = None,
) -> None:
    """Split the scenarios of a dataset into train, val and test (docs/manual/evaluation.md) and
    print the counts; --out writes the split table."""
    from gridfm_datakit_distr.evaluation.splits import (
        TEMPORAL_REGIMES,
        make_splits,
        make_temporal_splits,
        split_counts,
        write_splits,
    )

    _require_dataset(dataset)
    if regime in TEMPORAL_REGIMES:
        if grouped:
            typer.echo("error: --grouped is always applied by temporal regimes; omit it", err=True)
            raise typer.Exit(2)
        if test_source is not None:
            typer.echo("error: --test-source applies to held_out_source alone", err=True)
            raise typer.Exit(2)
        t_opts: dict[str, Any] = {
            "regime": regime,
            "cutoffs_s": cutoffs,
            "fractions": fractions,
            "test_networks": test_networks or (),
            "task": task,
            "only_labelled": not all_scenarios,
        }
        try:
            table, report = make_temporal_splits(dataset, **t_opts)
        except ValueError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(2) from exc
        except FileNotFoundError as exc:
            typer.echo(f"error: no table {exc}", err=True)
            raise typer.Exit(2) from exc
        counts = ", ".join(f"{name} {n}" for name, n in split_counts(table).items())
        typer.echo(f"{regime} ({task}): {counts} of {table.num_rows} scenarios")
        typer.echo(
            f"temporal: {report.n_paths} paths, {report.n_groups} overlap group(s), "
            f"cutoffs {report.cutoffs_s[0]}..{report.cutoffs_s[1]} s, "
            f"{report.crossing_paths} crossing ({report.crossing_outputs} outputs), "
            f"{len(report.conflicting)} conflicting ({report.conflicting_outputs} outputs), "
            f"{report.unlabelled_outputs} unlabelled"
        )
        if out is not None:
            typer.echo(f"splits: {write_splits(table, out)}")
        return
    if cutoffs is not None or test_networks:
        typer.echo("error: --cutoffs and --test-network apply to temporal regimes alone", err=True)
        raise typer.Exit(2)
    options: dict[str, Any] = {  # strings: make_splits checks their values (ValueError)
        "regime": regime,
        "fractions": fractions,
        "test_source": test_source,
        "test_wiring": test_wiring,
        "test_der_min": test_der_min,
        "test_der_max": test_der_max,
        "val_fraction": val_fraction,
        "val_by": val_by,
        "task": task,
        "only_labelled": not all_scenarios,
        "grouped": grouped,
    }
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                table = make_splits(dataset, **options)
            finally:  # the networks left out of a grouped split, also when that empties a part
                for w in caught:
                    typer.echo(f"note: {w.message}", err=True)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    except FileNotFoundError as exc:  # opf/opf_meta: a dataset without OPF labels
        typer.echo(f"error: no table {exc}", err=True)
        raise typer.Exit(2) from exc
    counts = ", ".join(f"{name} {n}" for name, n in split_counts(table).items())
    typer.echo(f"{regime} ({task}): {counts} of {table.num_rows} scenarios")
    if out is not None:
        typer.echo(f"splits: {write_splits(table, out)}")


def _exit_on_spool_space(exc: OSError) -> None:
    """Exit 1 with a TMPDIR hint when ``exc`` is a full-disk/quota/file-size error from the
    temporary error spool; otherwise return without acting."""
    import errno
    import tempfile

    if exc.errno not in (errno.ENOSPC, errno.EFBIG, getattr(errno, "EDQUOT", errno.ENOSPC)):
        return
    typer.echo(f"error: cannot write the temporary files in {tempfile.gettempdir()}: "
               f"{exc.strerror}. Set TMPDIR to a folder on a disk with enough space (check "
               "also its quota and the file size limit, ulimit -f).", err=True)  # fmt: skip
    raise typer.Exit(1) from exc


@app.command()
def evaluate(
    dataset: DatasetArg,
    predictions: Annotated[
        Path,
        typer.Argument(
            help="Predictions: a Parquet file or a directory of *.parquet parts with the columns "
            "of scenarios/node_results (pf) or opf/opf_der (opf)."
        ),
    ],
    task: Annotated[
        str,
        typer.Option(
            "--task", help="pf: node voltages; opf: dispatch of the PV, wind and DG units."
        ),
    ] = "pf",
    splits: Annotated[
        Path | None,
        typer.Option("--splits", help="Split table (splits --out): score its scenarios."),
    ] = None,
    split: Annotated[
        str | None,
        typer.Option(
            "--split",
            help="Only this split (train, val or test) of --splits, else of the in_distribution "
            "splits.",
        ),
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Also write the metrics to this JSON file.")
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the metrics as JSON, nothing else.")
    ] = False,
) -> None:
    """Score predictions against the labels of a dataset, power flow (node voltages) or OPF
    (dispatch), and print the metrics (docs/manual/evaluation.md); without --splits and --split,
    every scenario predicted."""
    import json

    from gridfm_datakit_distr.evaluation.runner import evaluate_predictions
    from gridfm_datakit_distr.io.manifest import atomic_write_text

    _require_dataset(dataset)
    if not (predictions.is_file() or any(predictions.glob("*.parquet"))):
        typer.echo(f"error: no predictions at {predictions} (a file or *.parquet parts)", err=True)
        raise typer.Exit(2)
    if splits is not None and not splits.is_file():
        typer.echo(f"error: no split table {splits}", err=True)
        raise typer.Exit(2)
    options: dict[str, Any] = {"task": task, "splits": splits, "split": split}  # checked there
    try:
        result = evaluate_predictions(dataset, predictions, **options)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    except OSError as exc:
        # it writes nothing but the temporary files of the PF errors
        _exit_on_spool_space(exc)
        raise
    text = json.dumps(result.to_dict(), indent=1)
    if out is not None:
        atomic_write_text(out, text + "\n")
    if as_json:
        typer.echo(text)
        return
    lo, hi = result.voltage_limits_pu
    where = f" ({result.split})" if result.split else ""
    typer.echo(f"{result.task}{where}: {result.n_scenarios} scenarios of {result.dataset}, "
               f"voltage limits [{lo}, {hi}] pu")  # fmt: skip
    for name, value in result.metrics.to_dict().items():
        if name != "n_scenarios":
            typer.echo("\n".join(_metric_lines(name, value)))
    if out is not None:
        typer.echo(f"metrics: {out}")


def _metric_lines(name: str, value: Any) -> list[str]:
    """``name: key value, ...`` for a summary or counts, one line per member of a group."""
    if isinstance(value, dict) and not {"count", "tp"} & set(value):  # e.g. per phase
        return [line for k, v in value.items() for line in _metric_lines(f"{name}.{k}", v)]
    if isinstance(value, dict):
        return [f"  {name}: " + ", ".join(f"{k} {v:.6g}" for k, v in value.items())]
    return [f"  {name}: {value:.6g}"]


StudyArg = Annotated[Path, typer.Argument(help="Measurement study config (YAML).")]
StudySplitsOpt = Annotated[
    Path | None,
    typer.Option("--splits", help="Split table (splits --out): its power-flow scenarios."),
]
StudySplitOpt = Annotated[
    str | None,
    typer.Option(
        "--split",
        help="Only this split (train, val or test) of --splits, else of the in_distribution "
        "splits.",
    ),
]


def _study_dataset(
    dataset: Path, config: Path, splits: Path | None, split: str | None
) -> StateEstimationDataset:
    """The measurement study ``config`` over ``dataset``; exit 2 if either cannot be read."""
    import yaml

    from gridfm_datakit_distr.measurements.config import load_measurement_config
    from gridfm_datakit_distr.views.state_estimation import StateEstimationDataset

    _require_dataset(dataset)
    try:
        return StateEstimationDataset(dataset, load_measurement_config(config), splits, split=split)
    except (OSError, ValueError, yaml.YAMLError) as exc:  # pydantic's ValidationError: a ValueError
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc


@app.command("dsse-export")
def dsse_export(
    dataset: DatasetArg,
    config: StudyArg,
    out: Annotated[Path, typer.Argument(help="Directory of the bundle: new or empty.")],
    splits: StudySplitsOpt = None,
    split: StudySplitOpt = None,
) -> None:
    """Export what a state estimator may see of a measurement study over a dataset (observations,
    network states, layouts; no truth) as a bundle; the dataset is only read."""
    import math

    from gridfm_datakit_distr.views.state_estimation import export_dsse_bundle

    data = _study_dataset(dataset, config, splits, split)
    try:
        path = export_dsse_bundle(data, out)
    except (FileExistsError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    r = data.study_report()
    skipped = ", ".join(f"{reason} {n}" for reason, n in r.skip_reasons.items())
    typer.echo(f"{r.study}: {r.n_eligible} samples of {r.n_total} scenarios"
               + (f" ({r.n_skipped} skipped: {skipped})" if r.n_skipped else ""))  # fmt: skip
    installed = sum(r.installed_services_by_network.values())
    eligible = sum(r.eligible_services_by_network.values())
    online = "n/a" if math.isnan(r.online_rate) else f"{r.online_rate:.1%}"
    typer.echo(f"service meters: {installed} of {eligible} service points; sensors online {online}")
    excluded = ", ".join(f"{reason} {n}" for reason, n in r.exclusions_by_reason.items())
    typer.echo(f"exclusions: {excluded or 'none'}")
    typer.echo(f"bundle: {path}")


def _provenance(estimates: Path) -> dict[str, str]:
    """The digests of the study, dataset and noise realisation an estimates file was made for
    (its schema metadata, written for a bundle): all of them or none; ``ValueError`` for some."""
    import pyarrow.parquet as pq

    from gridfm_datakit_distr.views.state_estimation import DIGEST_KEYS

    metadata = pq.read_schema(estimates).metadata or {}
    stored = {k.decode(): v.decode() for k, v in metadata.items()}
    found = {k: stored[k] for k in DIGEST_KEYS if k in stored}
    if found and len(found) < len(DIGEST_KEYS):
        raise ValueError(f"{estimates}: incomplete provenance metadata ({', '.join(found)} of "
                         f"{', '.join(DIGEST_KEYS)})")  # fmt: skip
    return found


@app.command("dsse-evaluate")
def dsse_evaluate(
    dataset: DatasetArg,
    config: StudyArg,
    estimates: Annotated[
        Path | None,
        typer.Argument(help="Estimates (Parquet, written by write_estimates_parquet)."),
    ] = None,
    splits: StudySplitsOpt = None,
    split: StudySplitOpt = None,
    flat_baseline: Annotated[
        bool,
        typer.Option("--flat-baseline", help="Score the nominal flat-voltage baseline instead."),
    ] = False,
    strict_keys: Annotated[
        bool,
        typer.Option("--strict-keys", help="Refuse estimates that leave out an eligible sample."),
    ] = False,
    allow_unverified: Annotated[
        bool,
        typer.Option(
            "--allow-unverified",
            help="Score an estimates file that names no study, dataset nor noise realisation "
            "(not written for a bundle); the report marks it unverified.",
        ),
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", help="Also write the report to this JSON file.")
    ] = None,
) -> None:
    """Score state estimates, or the nominal flat-voltage baseline, against the power-flow
    voltages of a measurement study's samples and print the main metrics. The estimates file
    must name the study, dataset and noise realisation of a bundle of this study (its schema
    metadata), unless --allow-unverified accepts one that names none. Samples and estimates are
    read once, a sample at a time."""
    import json
    from typing import cast

    from gridfm_datakit_distr.evaluation.dsse_dataset import iter_reference_samples
    from gridfm_datakit_distr.evaluation.state_estimation import (
        EstimateRecord,
        EstimateStatus,
        evaluate_dsse,
        evaluate_flat_baseline,
    )
    from gridfm_datakit_distr.io.manifest import atomic_write_text
    from gridfm_datakit_distr.views.state_estimation import iter_estimates_parquet

    if flat_baseline == (estimates is not None):
        typer.echo("error: give an estimates file or --flat-baseline, one of them", err=True)
        raise typer.Exit(2)
    data = _study_dataset(dataset, config, splits, split)
    references = iter_reference_samples(data)
    try:
        if estimates is None:
            provenance = "flat_baseline"
            report = evaluate_flat_baseline(references, expected_study_id=data.config.study)
        else:
            digests = _provenance(estimates)
            if not (digests or allow_unverified):
                raise ValueError(f"{estimates} has no provenance metadata (study, dataset and "
                                 "noise realisation digests): write it with the bundle's "
                                 "manifest, or pass --allow-unverified")  # fmt: skip
            provenance = "bundle" if digests else "unverified"
            rows = (
                iter_estimates_parquet(
                    estimates,
                    expected_public_study_digest=data.config.public_study_digest(),
                    expected_dataset_digest=data.dataset_digest,
                )
                if digests
                else iter_estimates_parquet(estimates)
            )
            records = (EstimateRecord(k, cast(EstimateStatus, st), v, t) for k, st, v, t in rows)
            report = evaluate_dsse(
                references, records, expected_study_id=data.config.study, strict_keys=strict_keys
            )
            # known once the samples were read: checked after the one pass, before any output
            if digests and digests["realization_digest"] != data.realization_digest:
                raise ValueError(f"{estimates}: estimates of another noise realisation of this "
                                 "study (another seed, placement or replicate)")  # fmt: skip
    except OSError as exc:
        _exit_on_spool_space(exc)
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if provenance == "unverified":
        typer.echo(f"warning: {estimates} names no study nor dataset: scored unverified", err=True)
    c, pooled = report.counts, report.pooled
    where = f" ({split})" if split else ""
    typer.echo(f"{report.study_id}{where}: {c.n_ok} ok of {c.n_eligible} eligible samples, "
               f"success rate {c.success_rate:.6g} ({c.n_missing} missing, {c.n_failed} failed, "
               f"{c.n_unobservable} unobservable, {c.n_unsupported} unsupported)")  # fmt: skip
    u = pooled.subsets["unmetered_customer"].mag_pu
    typer.echo(f"  unmetered customers, |V| error (pu): mae {u.mae:.6g}, rmse {u.rmse:.6g}, "
               f"p99 {u.p99:.6g}, max {u.max:.6g}")  # fmt: skip
    instrumented = pooled.subsets["instrumented_customer"].mag_pu.mae
    typer.echo(f"  instrumented customers, |V| error (pu): mae {instrumented:.6g}")
    typer.echo(f"  neutrals, |V| error (V): mae {pooled.neutral_mag_v.mae:.6g}")
    if out is not None:
        payload = {
            **report.to_dict(),
            "estimates_provenance": provenance,
            "study_report": data.study_report().public_dict(),
        }
        atomic_write_text(out, json.dumps(payload, indent=1) + "\n")
        typer.echo(f"report: {out}")
