<p align="center">
  <img src="https://raw.githubusercontent.com/gridfm/gridfm-datakit-distr/main/docs/figs/gridfm-datakit-distr-logo.png" alt="gridfm-datakit-distr logo" width="40%"/>
  <br/>
</p>

<p align="center" style="font-size: 25px;">
    <b>gridfm-datakit-distr</b>
</p>

[![PyPI](https://img.shields.io/pypi/v/gridfm-datakit-distr)](https://pypi.org/project/gridfm-datakit-distr/)
![Python](https://img.shields.io/badge/python-3.11%20%E2%80%93%203.13-blue)
![Data schema](https://img.shields.io/badge/data%20schema-2.5.0-blue)
[![CI](https://github.com/gridfm/gridfm-datakit-distr/actions/workflows/ci.yml/badge.svg)](https://github.com/gridfm/gridfm-datakit-distr/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/gridfm/gridfm-datakit-distr/blob/main/LICENSE)

---

# gridfm-datakit-distr

**gridfm-datakit-distr** is a Python library for generating machine-learning datasets of power
flows, optimal power flows, chronological (QSTS) trajectories and state-estimation studies in
**three-phase unbalanced distribution networks**: MV and LV, including European four-wire LV
feeders with an explicit neutral. It is the distribution counterpart of
[gridfm-datakit](https://github.com/gridfm/gridfm-datakit).

> Developed by the Energy and Environment department of [Vicomtech](https://www.vicomtech.org),
> maintained by Carmine Delle Femine ([@cardef](https://github.com/cardef)). Copyright 2026 Vicomtech, released under the [Apache License 2.0](https://github.com/gridfm/gridfm-datakit-distr/blob/main/LICENSE); see [NOTICE](https://github.com/gridfm/gridfm-datakit-distr/blob/main/NOTICE).

## Unique Features

* **Three-phase truth per conductor**: OpenDSS (through [DSS-Extensions](https://dss-extensions.org/))
  solves the full model, neutral included. Networks are compiled by OpenDSS itself, never
  re-parsed. Every node gets its voltage, and the primitive admittance of every element is stored
  (the network admittance is assembled from them), so currents, flows and injections follow
  exactly.
* **Real distribution networks**: a catalog of 145 networks from 5 sources: the IEEE PES test
  feeders and the IEEE European LV feeder (`epri_ieee`), the EPRI test circuits Ckt5, Ckt7, Ckt24
  and DPV M1 (`epri_circuits`), 128 four-wire ENWL LV feeders, each also Kron-reduced (`@kron`)
  (`csiro_enwl`), EDP's MV/LV networks (`edp`) and an NREL SMART-DS slice (`smartds`). They are
  downloaded with checksums, each carries its licence and citation in the catalog, and each is
  checked by a conformance suite (convergence, Kirchhoff residual, admittance consistency, phases,
  neutral; golden files for a reference set of 43): all pass but one CSIRO feeder, `n13_f4`, which
  does not converge at its nominal loads
  ([Networks](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/networks.md)). Local OpenDSS circuits join them through
  `networks.custom` (their own `Generator`, `PVSystem` and `Storage` units are preserved in PF and
  held as fixed injections in OPF).
* **Licence tiers**: every source declares a `license_tier` and its SPDX ids: `permissive`
  (`epri_circuits` BSD-3-Clause, `edp` CC-BY-4.0, `smartds` CC-BY-3.0), `non_commercial`
  (`csiro_enwl`: CC-BY-NC-3.0 cable data) or `unspecified` (`epri_ieee`: feeder data without a
  formal licence). The dataset card and `croissant.json` state the derived dataset's tier, and
  `Catalog.ids_for_license_tier("permissive")` selects a commercial-safe subset
  ([Licence tiers](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/networks.md#license-tiers-and-dataset-redistribution)).
* **Structural variants**: line lengths (per line and per feeder), neutral impedances, earthing
  resistances, multiple earthing of the neutral, source impedances, phases of single-phase
  customers, switching topology (tie-switch swaps, N-1 outages), rooftop PV and small wind
  placement and size, battery storage and dispatchable generators (the feeder factor, the
  earthing, the topology, wind, storage and generators off by default).
* **Operating scenarios**: synthetic or measured load profiles, constant-power or
  voltage-dependent (ZIP) loads, PV output from solar geometry (latitude, day of the year, time
  of day) and cloud cover, wind output from a capacity factor shared by the feeder, PV inverters on IEEE
  1547-2018 volt-var and volt-watt curves (optional), source voltage, regulator taps and capacitor
  states settled per scenario from jittered starting taps.
* **Physics-checked labels**: a power flow counts as converged only if every load and generator
  delivers its setpoint; a sample gets the full Kirchhoff residual check; failures are recorded,
  never dropped.
* **OPF labels**: optionally, the minimum-cost unbalanced AC OPF of every scenario, with the PV
  and wind units, the dispatchable generators and the storage units' reactive power as controls
  (native `Generator`, `PVSystem` and `Storage` units in custom circuits stay at their fixed PF
  injections), solved with Ipopt (through CasADi) on the stored admittances; each dispatch is
  verified in OpenDSS.
* **Evaluation protocol**: `gridfm_datakit_distr.evaluation` gives deterministic train/val/test
  splits in six regimes (in distribution; held-out variants, feeders, sources, wiring and PV
  penetration), with an option to keep the catalog's network groups together (the feeders of a
  CSIRO network, `ieee_eulv` with ENWL's `n01_f1`), and power-flow and OPF metrics
  ([Evaluation](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/evaluation.md)).
* **Chronological trajectories (QSTS) and multi-period planned windows**: optional
  `scenarios.mode: qsts` generates time-ordered trajectories read off the networks' own
  loadshapes, with live control delays, correlated AR(1) drivers, time-dependent PV inverter
  trips/curves and energy-conserving battery storage, with overlap-grouped temporal splits
  (`splits --regime temporal`), sequence views (`SequenceGraphDataset`) and optional coupled
  multi-period AC OPF of the storage units over windows of outputs (`scenarios.plans`, `plans/*`,
  `WindowGraphDataset`), each plan verified per period and jointly and replayed live
  ([Scenarios](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/scenarios.md#chronological-trajectories-qsts)).
* **State estimation (DSSE)**: meters placed on each stored network state, their readings
  simulated from the stored voltages (no new power flow), reference estimators (dense and sparse
  WLS, priors, robust estimation) and metrics (`measurements`, `state_estimation`,
  `dsse-export`, `dsse-evaluate`): snapshot studies and causal, asynchronous, time-stamped
  readings along QSTS trajectories with rolling estimators
  ([State estimation](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/state_estimation.md)).
* **Factor-graph and PyG views for ML**: `gridfm_datakit_distr.views.factor_graph`
  (`FactorGraphDataset`) reads a split as per-unit conductor, element and device arrays with PF
  and OPF targets, checks Kirchhoff's law in NumPy and maps predictions back to the evaluation;
  `SequenceGraphDataset` and `WindowGraphDataset` read QSTS sequences and planned windows, and
  `views.dsse_pyg` a state-estimation study; optional PyTorch Geometric wrappers convert them to
  `HeteroData` ([Factor-graph view](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/factor_graph.md)).
* **Compact, reproducible outputs**: Parquet tables per variant, network state and scenario, with
  Croissant metadata on demand. On one machine the same config, seed and versions give the same
  tables, whatever the number of processes, but for the measured wall times. 10⁶ snapshots of
  CSIRO LV feeders: about 0.3 h on 32 cores and 60 GB (extrapolated from 10⁵).
* **[gridfm-graphkit](https://github.com/gridfm/gridfm-graphkit)**: `export-posseq` writes the
  positive-sequence equivalent of a dataset in gridfm-datakit's format, readable by GENCO.

---

# Installation

1. Make sure you have Python 3.11, 3.12 or 3.13.

2. Install gridfm-datakit-distr from PyPI

    ```bash
    pip install gridfm-datakit-distr
    ```

    To install this 3.0.0 checkout instead, run `pip install .` from the checkout root and
    verify with `gridfm_datakit_distr version`. It writes data schema 2.5.0 and reads valid
    2.0.0 to 2.5.0 datasets.

3. Optional: OPF labels (CasADi with its bundled Ipopt)

    ```bash
    pip install "gridfm-datakit-distr[opf]"
    ```

    Other extras: `croissant` (the official Croissant validator), `plots`, `docs` and `julia`
    (cross-checks with PowerModelsDistribution).

### For Developers

With [uv](https://docs.astral.sh/uv/) (creates `.venv` and installs the versions pinned in
`uv.lock`):

```bash
git clone https://github.com/gridfm/gridfm-datakit-distr.git
cd gridfm-datakit-distr
uv sync
uv run pytest -m "not slow and not julia and not network_data"
```

More in the [installation guide](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/installation.md): extras, tests, network shares.

# Getting Started

The [getting started guide](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/getting_started.md) goes from an empty machine to reading
voltages, admittances and flows in Python.

### Fetch Networks

Download catalog networks into the cache, with checksum verification:

```bash
gridfm_datakit_distr fetch epri_ieee epri_circuits csiro_enwl edp smartds
```

### Generate Data

Count the scenarios and work units, then generate:

```bash
gridfm_datakit_distr generate scripts/config/ieee13_small.yaml --dry-run
gridfm_datakit_distr generate scripts/config/ieee13_small.yaml --data-dir data
```

Running the same command again resumes an interrupted dataset.

With the `opf` extra, `scripts/config/opf_small.yaml` also labels every scenario with its optimal
power flow: see [OPF labels](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/opf.md). `scripts/config/qsts_sample.yaml` generates
chronological trajectories.

### Benchmark Release Configs

Four configs in `scripts/config` define the public benchmark; each states its counts, licence tier
and design choices in its header, and passes `generate --dry-run`:

| Config | Task | Networks | Licence tier |
|---|---|---|---|
| `benchmark_pf_permissive.yaml` | power flow | the 10 permissive networks (`epri_circuits`, `edp`, `smartds`) | `permissive` |
| `benchmark_pf_research.yaml` | power flow, same recipe and seed | every converging network (144) | `restricted_mixed` |
| `benchmark_opf_curated.yaml` | snapshot AC OPF with PV, wind, storage, generators | 10 MV and LV feeders of all 5 sources | `restricted_mixed` |
| `benchmark_qsts_plans.yaml` | QSTS with multi-period storage plans, H = 24 | the hourly-loadshape networks (`edp`, `epri_ckt5`, `epri_ckt7`) | `permissive` |

### Validate Networks

Run the conformance suite on catalog networks:

```bash
gridfm_datakit_distr validate ieee13 csiro_enwl/n01_f1
```

### Compute Statistics

Distributions of phase and neutral voltages, voltage unbalance, loadings and violation rates:

```bash
gridfm_datakit_distr stats data/ieee13_small [--plots]
```

### Export for gridfm-graphkit

Write the positive-sequence equivalent in gridfm-datakit's layout (`<out>/<network_id>/raw` is
graphkit's `data_path`):

```bash
gridfm_datakit_distr export-posseq data/ieee13_small --out data/ieee13_small_posseq
```

### Evaluate Predictions

Score PF or OPF predictions against a dataset's labels (see [CLI reference: `evaluate`](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/cli.md#evaluate)):

```bash
gridfm_datakit_distr evaluate data/ieee13_small predictions/ \
    --splits data/ieee13_small/splits/in_distribution.parquet --split test --out metrics.json
```

### Estimate States

Simulate a measurement study on a dataset and score the flat-voltage baseline, or your estimates
(see [State estimation](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/state_estimation.md)):

```bash
gridfm_datakit_distr dsse-export data/ieee13_small scripts/config/dsse_example.yaml bundle/
gridfm_datakit_distr dsse-evaluate data/ieee13_small scripts/config/dsse_example.yaml --flat-baseline
```

### Merge Datasets

Combine datasets generated with the same config into one dataset (see [CLI reference: `merge`](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/cli.md#merge)):

```bash
gridfm_datakit_distr merge data/feeders_a data/feeders_b --out data/feeders
```

## Configuration Overview

The [configuration reference](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/config.md) lists every key with its default; see also
[Variants](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/variants.md) and [Scenarios](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/scenarios.md). Sample
configurations are in `scripts/config`, e.g. `default.yaml`:

```yaml
# A commented starting point; every value set here is the default (a test checks it);
# every key and its default is in docs/manual/config.md.
dataset_name: my_dataset # directory under settings.data_dir

networks:
  include: [ieee13] # catalog ids or glob patterns, e.g. csiro_enwl/n01_*
  neutral_representation: explicit # explicit | kron
  custom: [] # local OpenDSS circuits, e.g. [{id: mine/feeder1, master: feeders/feeder1/Master.dss}]

loads:
  provider: synthetic # synthetic | network_loadshapes
  variant_scale: {distribution: log_uniform, low: 0.3787878787878788, high: 2.64} # load level of each variant (low = 1/2.64)
  global_scale: {distribution: uniform, low: 0.1, high: 1.2} # factor on every load, per scenario (1: design peak)
  local_sigma: 0.3 # lognormal noise on each customer's load
  zip: null # {}: voltage-dependent (ZIP) customers, OpenDSS model=8, weights drawn per variant

variants:
  n_variants: 4 # perturbed copies of each network
  feeder_length_scale: 1.0 # one factor on every line's length per variant, times line_length_scale
  line_length_scale: {distribution: uniform, low: 0.9, high: 1.1} # one factor per line
  neutral_impedance_scale: 1.0 # factor on the neutral impedances of four-wire lines
  grounding_resistance_ohm: null # null keeps the source's earthing resistances
  neutral_earthing: null # {}: earth electrodes at a share of the unearthed neutral nodes (PME)
  source_impedance_scale: 1.0 # factor on the voltage source's impedance (upstream grid strength)
  phase_reallocation_fraction: 0.2 # share of single-phase customers moved to another phase; 0: none
  topology: null # {}: one tie-switch swap per variant; n_minus_1_outages opens lines on loops

pv:
  penetration: {distribution: uniform, low: 0.0, high: 0.8} # share of customers with PV, per variant
  kwp: {distribution: uniform, low: 0.5, high: 10.0} # peak power of each system (kW)
  reactive: {mode: power_factor, power_factor: 1.0} # or {mode: uniform} (q drawn per scenario) or {mode: volt_var}
  latitude: {distribution: uniform, low: 25.0, high: 55.0} # degrees north, per variant: the clear sky's location
  cloudiness: {distribution: uniform, low: 0.0, high: 1.0} # one cloud cover per scenario
  availability: 1.0 # factor per unit and scenario; a distribution makes units differ
  trip: null # {} : inverters trip on over/under-voltage (thresholds drawn per variant)
  volt_watt: null # {}: IEEE 1547-2018 volt-watt curtailment (not with opf)

wind: null # {}: small wind turbines at a share of the customers, output per scenario

storage: null # {share: 0.3}: storage at that share of the PV customers, set-point per scenario
dg: null # {}: dispatchable generators at every 4th load, capacity per network

scenarios:
  n_scenarios_per_variant: 1000
  source_voltage_pu: {distribution: uniform, low: 0.98, high: 1.05}
  # source_unbalance: {distribution: uniform, low: 0.0, high: 0.02} # negative-sequence ratio (default 0)
  controls:
    mode: static_settle # settle regulators and capacitors, jitter the taps, settle again, freeze
    tap_jitter_steps: 2

opf: null # {}: OPF labels (needs the opf extra)

settings:
  seed: 42 # same config, seed and versions: same tables but for the wall times
  data_dir: ./data
  num_processes: null # null: one per core
  chunk_size: 500 # scenarios per output part
```

<br>

## Output Files

A dataset is written to `{settings.data_dir}/{dataset_name}`; every table and column is in
[Outputs](https://github.com/gridfm/gridfm-datakit-distr/blob/main/docs/manual/outputs.md).

- **manifest.json**: the resolved config, its hash, the engine versions and the status of every
  work unit (for resume).
- **README.md**: the dataset card, with the dataset's licence tier. **croissant.json** (its
  Croissant 1.0 metadata, licences as SPDX URLs) is written on demand by
  `gridfm_datakit_distr croissant <dataset>`.
- **catalog/**: the networks, with their provenance, licence and citation.
- **variants/**: per variant, the nodes (one per conductor), the elements and their terminals, the
  primitive admittances and the source.
- **states/**: per network state (taps, capacitor steps), the state-dependent primitive
  admittances.
- **scenarios/**: per scenario, the metadata and status, the node voltages, the load and DER
  setpoints.
- **opf/**: with an `opf` section, per scenario the OPF status, the dispatch of the PV and wind
  units, dispatchable generators and storage units' reactive power, and the node voltages.
- **trajectories/**: with `scenarios.mode: qsts`, per trajectory its paths, control events and
  storage energy.
- **plans/**: with `scenarios.plans`, the planned windows, their per-period dispatch, verification
  and live replay.
- **stats/**: the statistics written by `stats`.

# Related Work

- Ander Martinez Alonso, Evgenii Genov, Rémy Cleenwerck (EVERGi, Vrije Universiteit Brussel).
  [GENCO meets the neutral wire: four-wire dynamic operating envelopes for low-voltage grids](https://huggingface.co/spaces/gridfm/genco-challenge/discussions/13).
  GridFM GENCO Challenge 2026.
  [[write-up](https://huggingface.co/spaces/gridfm/genco-challenge/discussions/13)]
  [[code](https://github.com/ujohn33/genco-dynamic-envelopes)]
  Extends GENCO to three-phase four-wire LV networks with a phase-aware architecture, and uses it
  to screen dynamic operating envelopes on the ENWL1 feeder.
