# Command-line reference

`gridfm_datakit_distr <command> --help` prints a command's options. In a uv checkout, prefix
`uv run` (`uv run --extra opf` for configs with OPF labels; always `--extra julia` once the `julia`
extra is installed, or uv removes it).

| Command | Does |
|---|---|
| [`version`](#version) | print the package version |
| [`fetch`](#fetch) | download catalog sources into the cache and verify them |
| [`inspect`](#inspect) | prepare one network and print its summary |
| [`validate`](#validate) | run the conformance suite on networks |
| [`generate`](#generate) | generate, resume or count a dataset |
| [`merge`](#merge) | merge datasets of one config into a new dataset |
| [`stats`](#stats) | statistics of a dataset |
| [`croissant`](#croissant) | write (and optionally validate) a dataset's Croissant metadata |
| [`export-posseq`](#export-posseq) | write the positive-sequence equivalent in gridfm-datakit's layout |
| [`splits`](#splits) | split a dataset's scenarios into train, val and test |
| [`evaluate`](#evaluate) | score PF or OPF predictions against a dataset's labels |
| [`dsse-export`](#dsse-export) | write what a state estimator may see of a measurement study as a bundle |
| [`dsse-evaluate`](#dsse-evaluate) | score state estimates, or the flat-voltage baseline, against a dataset's voltages |

**Exit codes.** 0: done. 2: invalid input (config, unknown id, not a dataset, missing extra).
1: the work failed (a download, a check, a unit). An unexpected exception prints a traceback.

**Cache.** Network sources live in `$GRIDFM_DISTR_CACHE`, by default
`~/.cache/gridfm_datakit_distr`, one directory per source; `fetch`,
`inspect`, `validate` and `generate` take `--cache DIR` instead. The package itself reads no other
environment variable. Python also reads `TMPDIR` to choose the folder of temporary files, which can
be large for [`evaluate`](#evaluate) and [`dsse-evaluate`](#dsse-evaluate).

## `version`

Prints the version of the installed package.

## `fetch`

`fetch [ID...] [options]`: source ids (`epri_ieee`, `csiro_enwl`, `edp`) or network ids. A network
id fetches its whole source: `fetch ieee13` installs every IEEE feeder.

| Option | Effect |
|---|---|
| `--from-file PATH` | install from a local copy: a directory with the source's files, or the file itself for a single-file source; one source only; checksums are verified as for a download |
| `--allow-unverified` | accept files that have no checksum in the manifest; their SHA-256 are written to `<cache>/<source>.unverified.sha256` for review |
| `--force` | download even if the source is cached |
| `--cache DIR` | cache directory |

Every file is checked against the source's SHA-256 manifest in the package
(`networks/manifests/`); archives are extracted in a staging directory that replaces the cached
copy only once everything is verified. The SHA-256 of every installed file, extracted ones
included, is kept in `<cache>/<source>/.fetch.sha256`. A source already fetched against the
current manifest is skipped once its files still match the manifest and that list; `fetch`,
`inspect`, `validate` and `generate` stop with an error naming the changed files otherwise, and
`fetch --force` restores them. EDP's RAR5 archives need `unrar`, `7z`, `7zz` or `bsdtar` on
`PATH`.

HTTP 429 and 529 (too many requests, overloaded), dropped connections and timeouts are retried
three times, after 1, 2 and 4 s.

## `inspect`

`inspect NETWORK [--cache DIR]` compiles the network with its catalog
recipe, normalises it, solves its base case and prints its summary: licence, recipe, buses, nodes
and elements, neutral representation, voltage levels, power base, total load, normalisation,
base case and checks. NETWORK is a catalog id, `<id>@<representation>`
([representations](networks.md#selecting-networks)) or the path of an OpenDSS master file: an
existing file, or a path ending in `.dss`, is a [custom network](networks.md#custom-networks)
with id `<folder>/<file stem>`, compiled where it lies (no cache).

## `validate`

`validate ID... [--out DIR] [--cache DIR]` runs the
[conformance suite](networks.md#conformance-suite). IDs are network ids, `<id>@<representation>`,
source ids (all their networks), `all` (every network whose source is in the cache) or paths of
OpenDSS master files, as for `inspect`. It prints one verdict per network and writes
`<out>/<name>.json` and `<out>/summary.md` (default `--out validation`), the name being the ID
as given (`csiro_enwl/n01_f1@kron`), a file's `<folder>/<file stem>`. Exit 1 if a network fails,
2 if an ID names none.

## `generate`

`generate CONFIG [options]` writes the dataset of a YAML config to
`<settings.data_dir>/<dataset_name>` ([Configuration reference](config.md)).

| Option | Effect |
|---|---|
| `--dry-run` | prepare every network and print the counts of scenarios, work units, nodes and customers; write nothing |
| `--data-dir DIR` | overrides `settings.data_dir` |
| `--processes N` | overrides `settings.num_processes` (default: one per CPU) |
| `--overwrite` | sets `settings.overwrite` |
| `--cache DIR` | cache directory |

**What it checks first.** The config: every problem is listed as `<dotted.path>: <reason>`, exit
2. The sources of its catalog networks must be in the cache (exit 1 otherwise); a custom network's
master must exist (a config error). A loadshape provider
(`network_loadshapes`) must find loadshapes in every network: the networks
without them are listed as `loads.provider: <network_id>: <reason>`, exit 2, also
with `--dry-run`.
The generator loads and checks the networks before it writes a new dataset's `manifest.json` or
replaces an existing dataset: a run stopped there leaves the output directory as it was.

**New, resumed or refused.** The output directory is

- created when it does not exist;
- **resumed** when it holds a dataset with the same `config_hash`, the same versions (generator,
  OpenDSS, and CasADi with OPF labels), the same schema version and matching fingerprints
  for custom networks. The generator keeps completed units with intact output and reruns
  unfinished units. If a scenario or variant part is missing, the unit that wrote it runs
  again. If a network state or a required state-dependent Yprim is missing, the generator
  reruns the affected variant because several units can share that state. It also reruns the
  variant if its `variants/elements` part is missing, since that table identifies the required
  Yprims.
- **refused** when the config, versions or a custom circuit changed, unless `settings.overwrite`
  (`--overwrite`), which **deletes the directory** and starts again;
- refused, and left untouched, when it is not empty and has no `manifest.json`.

`config_hash` covers the whole resolved config except `data_dir`, `num_processes` and
`overwrite`. So the process count can change between runs of a dataset, and a dataset moved
elsewhere resumes from its new `--data-dir`; nothing else can change (not `chunk_size`, not the
scenario count). Never run two `generate` commands on the same directory at once.

**Output.** The units by status, the scenarios by power-flow status per network, the median and
95th percentile of the solve time, the size on disk, and the dataset's path. Exit 1, with the first
failure's message, if any unit failed; every unit's status and message is in `manifest.json`. With
`networks.neutral_representation: explicit`, a note lists the selected networks whose source
model has no neutral conductor.

## `merge`

`merge DATASET... --out DIR [--overwrite]` merges two or more datasets of one config into a new
dataset in `DIR`: networks generated in separate runs, or more variants or scenarios of the same
networks. The inputs are only read; the result is the dataset `generate` writes for the merged
config, but for the timings and the residual sample (below).

**What may differ.** Only the networks (`networks.include`, `networks.custom`), the numbers of
variants (`variants.n_variants`) and of scenarios (`scenarios.n_scenarios_per_variant`), the name
and `settings.data_dir`, `num_processes` and `overwrite`. Everything else must be equal: the
schema version, the versions (generator, OpenDSS, CasADi), OPF labels or none, and every other
config key, the seed and `chunk_size` included. QSTS datasets may differ in their trajectories only
by whole trajectories appended at the end: each input's `trajectories.start_indices` is a prefix of
the longest, which the merged config takes, and a trajectory held by several inputs must have the
same `trajectories/paths` row (input and mapping digests, seed, outcome) in each; window length and
cadences must be equal. Every input must be complete: every unit `done`,
with its files. Each variant needs its part of every `variants` table; each chunk its part of every
`scenarios` table and, with OPF labels, of every `opf` table (a table without rows has its part
too). The states its scenarios name must be in `states/states`, and the states of a variant with
tap-dependent elements have their Yprims in `states/yprim_state`; either table can be merged per
variant or still in chunk parts. Only non-zero entries are stored, so a state that depends on
capacitors alone can have no rows (they are open, or of 0 kvar): a closed capacitor without rows is
accepted if the part that would hold them is there, even if it lost them. Other rows missing inside
a part are not noticed either. A network in several inputs must have the same
`catalog/networks` row and `manifest.json` entry (but for `network_idx`), a custom network the same
definition (its `master` path included: the same circuit generated from two folders is refused).

**One generation.** The merged dataset must have, as one run of `generate`, the same variants on
every network and the same scenarios in every variant: merging `ieee13` with 2 variants and
`ieee34` with 4 is refused, as is extending some variants of a network but not the others. A
variant in several inputs (the same `(network_id, variant_idx)`) is copied whole from the first
input holding most of its scenarios: its variant tables, its states and its scenario and OPF parts,
so each scenario and state is stored once. Its copies in the other inputs, the same draws (keyed by
seed, network id and indices), are not read, but their `variants/variants` row (`seed`,
`perturbation`, `perturbation_script_sha1`) must be the copied one's, and so must a network state
they share (`states/states`: `taps`, `capacitor_states`).

**Planned windows.** The optional `plans/` parts ([Outputs §6.2](outputs.md#62-planned-windows))
of a variant are copied from every input holding it, not only from the one its other parts come
from; a part held by several inputs (one run and trajectory) must have the same rows in each.

**Renumbering.** Networks are numbered by id in the merged dataset ([Outputs
§1](outputs.md#1-conventions)), so a network's `network_idx` can change: its parts are renamed and
the network bits of `scenario_id` rewritten in every scenario and OPF table. The key
`(network_id, variant_idx, s)` does not change, nor the split a regime assigns it. The split tables
and predictions saved for an input hold the input's `scenario_id` and are not updated: make them
again on the merged dataset ([Evaluation](evaluation.md#splits)). The merged config has the networks
sorted by id in `networks.include` (`<id>@<representation>` for a network loaded in a named
representation), the inputs' custom networks, the merged counts, `dataset_name` the name of `DIR`
and `settings.data_dir` its parent; its `config_hash` is computed again.
`scenario_meta.residual_rel` is kept as generated: its sample (`settings.residual_sample_rate`) is
drawn from the scenario id, so a fresh run can check other scenarios.

**Output directory.** Its name is the dataset's (`dataset_name`: letters, digits, `.`, `_`, `-`).
`DIR` must be new or empty, or hold a dataset with `--overwrite` (replaced whole, with any other
file in it). A non-empty directory that is not a dataset is refused and left untouched: one without
`manifest.json` or with another program's, whose `catalog/networks.parquet` is missing, cannot be
read or does not list the networks of the manifest, or without any data (no `variants/variants` part
of a variant of the manifest, as after a run stopped before its first one: delete it yourself). A
`DIR` that is an input, lies inside one or holds one is refused too.

The dataset is written next to `DIR`, in `.NAME.merge-*`, and renamed into place when complete. A
dataset it replaces is renamed aside just before, to `.NAME.replaced-*`, and deleted just after. If
the new one cannot be renamed into place, the old one is renamed back; if that fails too, the error
says where it is. A process that is killed cleans up nothing: both names can be left next to `DIR`,
and between the two renames `DIR` itself is missing and `.NAME.replaced-*` is the old dataset.

`croissant.json`, `stats/` and any other file added to an input are not copied: run
[`croissant`](#croissant) and [`stats`](#stats) on the result.

**Output.** `merged N datasets: networks x variants x scenarios`, the summary of `generate`, the
dataset's path. Exit 2 when the inputs do not merge, with the reason, or `DIR` may not be written.

```bash
gridfm_datakit_distr merge data/feeders_a data/feeders_b --out data/feeders
```

## `stats`

`stats DATASET [--plots] [--diversity]` prints the summary of `generate` and, per network, the share of
scenarios with a voltage (of a voltage the OPF bounds, [OPF labels](opf.md#the-problem)) or
thermal violation and percentiles of the phase voltages (phase to neutral, to ground at a bus
without neutral, phase to phase where the voltage to ground is a numerical convention; pu of the
nominal line-to-neutral voltage,
√3 times it between phases), of the neutral voltage to ground, of the voltage unbalance factor and of the
loadings. It writes them to `<dataset>/stats/stats.json`; `--plots` (needs the `plots` extra) also
writes one PNG per quantity to `<dataset>/stats/`. Voltage limits are the dataset's
`networks.voltage_limits`. Only converged scenarios count. Loadings exist for the rated lines,
switches and transformers alone: the summary gives each network's rated lines and transformers
against all of them (`rated lines 0/12, transformers 3/3`; `rated_elements` in `stats.json`).
If a completed unit is missing a scenario metadata, OPF metadata or node results part, `stats` exits with
code 2 and leaves any existing report untouched.

With OPF labels (`opf/opf_meta` present), it also prints, per network, the scenarios by
`opf_status` and `opf_class`, how many were verified in OpenDSS, with regulators or switched
capacitors how many keep their taps and steps at the solved dispatch (`controls_hold true/total`),
how many labels (`Solve_Succeeded` or `fixed_feasible`, and verified) have a lower voltage, upper
voltage or rating bound active, the PV and wind curtailment of the labels (total, largest, and how many curtail
more than 1 W: `curtailment_w` has a round-off of about 1e-3 W) and the median and 95th percentile
of Ipopt's solve time; `stats/stats.json` holds them in a top-level `opf` map (network id to summary), for
every network with OPF rows. On QSTS datasets (`trajectories/paths` present) and datasets with
planned windows (`plans/windows` present), it also prints trajectory completion and planned-window
verification/replay counts and stores them under top-level `trajectories` and `plans` maps in
`stats/stats.json`. It reads the summary tables only, so it works without the `opf` extra.

With `--diversity`, `stats` additionally computes per-network normalized Shannon entropies (PF
states, scenario inputs, discrete control states and OPF dispatches/costs), OPF active-set
diversity, spatial load correlation, operating-space PCA participation ratio, QSTS temporal
autocorrelation and ramp rates, and network topological/electrical summaries (`topology`), prints
a compact summary and stores them under additive top-level `diversity` and `topology` maps in
`stats/stats.json`.

## `croissant`

`croissant DATASET [--rai FILE] [--validate]` writes `<dataset>/croissant.json` (MLCommons
Croissant 1.0; `generate` does not write it). It depends on the dataset and `FILE` only (no date,
no machine). Of its Responsible-AI (RAI) fields, three come from the dataset:
`rai:dataCollection` (how the data were made, from the resolved config: the networks' provenance,
the variants, what each scenario draws, the OPF labels), `rai:dataCollectionType` (`Simulation`)
and `rai:dataLimitations` (the "Known limitations" of the dataset card, one value each). Those only
the publisher knows (`rai:dataBiases`, `rai:dataUseCases`, `rai:dataSocialImpact`,
`rai:personalSensitiveInformation`, `rai:dataReleaseMaintenancePlan`, ...) read "To be completed
by the publisher before release."

`--rai FILE` sets RAI fields from a YAML mapping (a `.json` file is read as JSON). Its keys are
properties of the Croissant RAI 1.0 specification, `rai:` prefix included; each value is a
non-empty string or a list of them. A field it sets replaces the generated value or the
placeholder, a field it adds comes last:

```yaml
rai:dataBiases: Feeders of three countries; no meshed urban networks.
rai:dataUseCases:
  - Power-flow surrogate models
  - State estimation
rai:dataReleaseMaintenancePlan: Versioned releases on the Hub; no scheduled updates.
rai:dataCollectionTimeframe: ['2026-01-01', '2026-02-01']   # quoted: text, not YAML dates
```

Exit 2 if the file is missing or does not parse, or for an unknown key (a key without its prefix
among them) or a value that is not text, every bad entry named. Whether a field takes one value or
several is left to `--validate` (mlcroissant warns about a list for a one-value field). mlcroissant
1.x reads two fields under other names than the specification's `rai:dataCollectionTimeframe` and
`rai:dataManipulationProtocol`: `rai:dataCollectionTimeFrame` and
`rai:dataDataManipulationProtocol`. Both spellings are accepted and written as given; either
passes validation, but mlcroissant reads only its own. In Python:
`io.croissant.write_croissant(dataset, rai=fields)`.

`--validate` also validates it with mlcroissant, which needs the `croissant` extra
([Installation](../installation.md#optional-extras)). Exit 2 if the extra is missing, 1 if the
metadata are invalid.

## `export-posseq`

`export-posseq DATASET --out DIR [--network ID]... [--processes N]` builds the positive-sequence
equivalent of every converged scenario from the stored solutions and writes it in gridfm-datakit's
format to `<DIR>/<network_id>/raw` (gridfm-graphkit's `data_path`), with
`posseq_scenarios.parquet` (status of every scenario's view) and `posseq_mapping.parquet` next to
it ([Outputs §7.2](outputs.md#72-positive-sequence-export-export-posseq-not-stored-in-the-dataset)).
`--network` exports only that network (repeatable); `--processes` builds that many variants at a
time (default 1). A network with failed or unfinished units is refused (exit 2): resume `generate`
or leave it out with `--network`. The same applies if a selected network is missing a variant
or scenario metadata part. Exit 1 if a view raised an error.

## `splits`

`splits DATASET [options]` assigns every scenario of the dataset to `train`, `val` or `test` under
a regime and prints the counts ([Evaluation](evaluation.md#splits): the regimes, the hash, the
split table). It writes nothing unless given `--out FILE`, which also writes the split table there
(Parquet, `read_splits` reads it; parent directories created, an existing file replaced).
If a completed unit is missing a metadata part needed for the split, the command names
the missing part and exits with code 2 before writing the split.

| Option | Effect |
|---|---|
| `--regime NAME` | Snapshot: `in_distribution` (default), `held_out_variants`, `held_out_feeders`, `held_out_source`, `wiring` or `der_bin`. QSTS: `temporal` or `temporal_held_out_feeders` |
| `--out FILE` | write the split table to `FILE` |
| `--task TASK` | keep the scenarios with a converged power flow (`pf`, the default) or with an OPF label (`opf`) |
| `--all-scenarios` | keep every scenario, labelled or not |
| `--fractions TRAIN VAL TEST` | shares of `in_distribution`, `held_out_variants`, `held_out_feeders` and `temporal` (default `0.70 0.15 0.15`) |
| `--test-source SOURCE` | `held_out_source`: the catalog source of the test set (required) |
| `--test-wiring WIRING` | `wiring`: the networks whose neutral representation is `explicit` (default) or `kron` are the test set |
| `--test-der-min X`, `--test-der-max X` | `der_bin`: the PV-share bin of the test set (default 0.5 and 1.0) |
| `--val-fraction X` | `held_out_source`, `wiring`, `der_bin`: the share of val outside the test set (default 0.15/0.85) |
| `--val-by GROUP` | `held_out_source`, `wiring`: train and val keep each `network` (default) or each `variant` together |
| `--grouped` | `held_out_feeders`, `held_out_source`, `wiring`: keep network groups together instead of networks (the feeders of a CSIRO network, `ieee_eulv` with ENWL's `csiro_enwl/n01_f1`; [Network groups](evaluation.md#network-groups)) |
| `--cutoffs T1 T2` | `temporal`, `temporal_held_out_feeders`: chronological cutoffs in seconds of the source series (default: derived from `--fractions`) |
| `--test-network ID` | `temporal_held_out_feeders`: network id held out for test (repeatable) |

```bash
gridfm_datakit_distr splits data/ieee13_small --regime held_out_variants  # counts only
gridfm_datakit_distr splits data/ieee13_small --regime held_out_variants \
    --out data/ieee13_small/splits/held_out_variants.parquet
gridfm_datakit_distr splits data/qsts_sample --regime temporal \
    --out data/qsts_sample/splits/temporal.parquet
```

It prints `<regime> (<task>): train N, val N, test N of N scenarios`, then `splits: FILE` when it
wrote one; with `--grouped`, a `note:` line first names the networks left out. Exit 2 on an
invalid option, on a split whose train or test part comes out empty (`make_splits(...,
allow_empty=True)` returns it) and on `--task opf` for a dataset without OPF labels (no
`opf/opf_meta`; `--all-scenarios` does not read it).

## `evaluate`

`evaluate DATASET PREDICTIONS [options]` scores predictions against the dataset's labels and
prints the metrics ([Evaluation](evaluation.md): what each one measures). PREDICTIONS is a Parquet
file or a directory of `*.parquet` parts (other files ignored) with the columns of the dataset's
own label table. Other columns are ignored, so the label table itself scores without error, a
self-check.

| `--task` | Columns | One row per | Label table |
|---|---|---|---|
| `pf` (default) | `scenario_id` (int64), `node_idx` (int32 or int64), `v_re`, `v_im` (float32 or float64, V) | node of the scenario's variant | `scenarios/node_results` |
| `opf` | `scenario_id` (int64), `element_idx` (int32 or int64), `p_w`, `q_var` (float32 or float64, W and var) | PV unit, wind unit and dispatchable generator of the scenario's OPF label | `opf/opf_der` |

| Option | Effect |
|---|---|
| `--task TASK` | `pf`: the node voltages (`evaluate_pf_scenario`); `opf`: the dispatch, checked by a power flow on the stored tables (`evaluate_opf_scenario`) |
| `--splits FILE` | score the scenarios of this split table (`splits --out`) |
| `--split NAME` | only those of `train`, `val` or `test`: of `--splits`, else of the `in_distribution` splits of `--task` |
| `--out FILE` | also write the JSON report to `FILE` (parent directories created, an existing file replaced) |
| `--json` | print the JSON report, nothing else |

Without `--splits` and `--split`, every scenario predicted is scored. With them, the predictions of
other scenarios are ignored and every selected scenario must be predicted. Whatever the `--split`,
every row of the split table must name one scenario of the dataset by its key and by its
`scenario_id`, and no scenario may be in two splits: a table saved before a [`merge`](#merge) that
renumbered its networks is refused. The predictions name scenarios by `scenario_id` alone, so those
made on another dataset, such as an input of a merge, are not recognised: predict on the dataset
that is scored. A scored scenario must have a label of the task (a converged power flow; an OPF
label, `Solve_Succeeded` or `fixed_feasible` and verified), and its rows must name each of its
nodes (each of its units) once. A scenario without PV, wind or dispatchable units has no
`opf/opf_der` rows: it is scored, at its stored set-points, only when a split selects it. Every
scenario is scored at the model of its network state, against the dataset's
`networks.voltage_limits`; an OPF dispatch is feasible within 1e-6 pu.

```bash
gridfm_datakit_distr splits data/ieee13_small --out data/ieee13_small/splits/in_distribution.parquet
gridfm_datakit_distr evaluate data/ieee13_small predictions/ \
    --splits data/ieee13_small/splits/in_distribution.parquet --split test --out metrics.json
gridfm_datakit_distr evaluate data/ieee13_small data/ieee13_small/scenarios/node_results  # no error
```

It prints `<task> (<split>): N scenarios of DATASET, voltage limits [vmin, vmax] pu` and a line
per metric, then `metrics: FILE` when it wrote one. The JSON report holds `dataset`,
`predictions`, `task`, `split` (null without `--split`), `n_scenarios`, `voltage_limits_pu` and
`metrics` (`PFMetrics.to_dict()` or `OPFMetrics.to_dict()`); an undefined metric is `NaN` and an
unbounded excess `Infinity`, as Python's `json` writes them. Exit 2 on an invalid option, a
missing dataset, predictions file or split table, a split table with a row that names no scenario of
the dataset or a scenario in two splits, a column missing or of another type, a null or a duplicate
row in the predictions, a selected scenario without predictions or without a label, and on
`--task opf` for a dataset without OPF labels.

On large datasets `--task pf` keeps the errors in temporary files until the end. If they do not fit
because of the disk, a quota or a file size limit, the command exits with 1. It prints the cause and
the folder on standard error, writes no report and leaves an existing `--out` file as it was. Set
`TMPDIR` to an existing folder on a disk with enough space and run it again. Avoid a tmpfs, which
holds its files in RAM. [Evaluation](evaluation.md#scoring-a-prediction-file) says how much space to
expect.

## `dsse-export`

`dsse-export DATASET CONFIG OUT [--splits FILE] [--split NAME]` simulates the measurement study of
`CONFIG` (a YAML file, [State estimation §5](state_estimation.md#5-the-study-config)) over the
power-flow scenarios of `DATASET` and writes what a state estimator may see of them to the bundle
`OUT`: observations, network states and layouts, no truth and no seed
([State estimation §6](state_estimation.md#6-walkthrough)). The dataset is only read; `OUT` must be
new or an empty directory, and a bundle is never overwritten.

| Option | Effect |
|---|---|
| `--splits FILE` | the scenarios of this split table (`splits --out`) |
| `--split NAME` | only those of `train`, `val` or `test`: of `--splits`, else of the `in_distribution` splits |

Without either, every scenario of the dataset is read; a scenario without a converged power flow is
counted as skipped, never exported.

```bash
gridfm_datakit_distr dsse-export data/lv_feeders scripts/config/dsse_example.yaml \
    bundles/lv_sparse_test --splits data/lv_feeders/splits/in_distribution.parquet --split test
```

It prints `<study>: N samples of N scenarios` (with the skipped scenarios by reason, if any),
`service meters: N of N service points; sensors online P%` (`n/a` without observations), the
exclusions by reason (`none` without) and `bundle: OUT`. Exit 2 on a missing dataset or one whose
schema is before 2.4.0, a study config that does not parse or validate, an invalid split table or
option, a non-empty `OUT`, a noise setting the dataset stream does not simulate (`bias_by_sensor`,
`outlier_rate`, `pq_correlation`) and an `explicit` feeder head that names no element.

## `dsse-evaluate`

`dsse-evaluate DATASET CONFIG [ESTIMATES] [options]` scores state estimates, or with
`--flat-baseline` the nominal flat voltages, against the stored power-flow voltages of the eligible
samples of the study `CONFIG` over `DATASET`, at the dataset's `networks.voltage_limits`, and prints
the main metrics ([State estimation §8](state_estimation.md#8-evaluation)). `ESTIMATES` is the
Parquet file of `write_estimates_parquet`; exactly one of `ESTIMATES` and `--flat-baseline` is
given.

| Option | Effect |
|---|---|
| `--splits FILE` | the scenarios of this split table (`splits --out`) |
| `--split NAME` | only those of `train`, `val` or `test`: of `--splits`, else of the `in_distribution` splits |
| `--flat-baseline` | score the nominal flat voltages (`nominal_flat_voltage`) instead of estimates |
| `--strict-keys` | refuse estimates that leave out an eligible sample (else it counts as `missing`) |
| `--allow-unverified` | accept an external estimates file with no provenance metadata (partial metadata is still refused) |
| `--out FILE` | also write the JSON report to `FILE` (parent directories created, an existing file replaced) |

```bash
gridfm_datakit_distr dsse-evaluate data/lv_feeders scripts/config/dsse_example.yaml \
    --flat-baseline --splits data/lv_feeders/splits/in_distribution.parquet --split test
gridfm_datakit_distr dsse-evaluate data/lv_feeders scripts/config/dsse_example.yaml \
    estimates.parquet --splits data/lv_feeders/splits/in_distribution.parquet --split test \
    --out report.json
```

The estimates file must carry matching `public_study_digest`, `dataset_manifest_digest` and
`realization_digest` metadata (written by `write_estimates_parquet(..., bundle_manifest=...)`),
unless `--allow-unverified` is passed for an external file with no digest metadata at all (a file
with partial or mismatched metadata is always refused), and its keys must be of this study and
among the selected samples. Both references and estimates are streamed with bounded memory. It
prints `<study> (<split>): N ok of N eligible samples, success rate R (N missing, N failed, N
unobservable, N unsupported)`, then the magnitude error of the unmetered customers' pairs (pu:
MAE, RMSE, p99, max), the MAE of the instrumented customers' pairs (pu) and of the neutrals (V),
and `report: FILE` when it wrote one. The JSON report is `DSSEEvaluationReport.to_dict()` (NaN as
null) with `study_report` (the study report without its seed) and `estimates_provenance`. Exit 2
on a missing dataset, a study config that does not parse or validate, an invalid split table or
option, both or neither of `ESTIMATES` and `--flat-baseline`, an estimates file of another study,
dataset or realization (or without metadata unless `--allow-unverified`), with missing columns, a
repeated key or an estimate of no selected sample, and, with `--strict-keys`, an eligible sample
without estimate. If the temporary spool files run out of space (`ENOSPC`, `EDQUOT`, `EFBIG`), the
command exits with 1, prints a `TMPDIR` hint and leaves any `--out` file untouched.
