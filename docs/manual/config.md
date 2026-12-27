# Configuration reference

<!-- Generated from `config/schema.py` by
     `uv run python -m gridfm_datakit_distr.config.reference > docs/manual/config.md`;
     do not edit. -->

A generation config is one YAML file that describes one dataset. This page lists every key with
its type, range, default and effect, generated from the models that validate it.

## Overview

The sections follow the order in which a dataset is built:

1. `networks`: select catalog networks, or local OpenDSS circuits (`networks.custom`), and
   normalise their models ([Networks](networks.md)).
2. `loads`: where each scenario's loads come from ([Scenarios](scenarios.md#loads)).
3. `variants`, `pv`, `wind`, `storage`, `dg`: perturb each network into variants and place the
   DER units, whose output each scenario then draws ([Variants](variants.md),
   [Scenarios](scenarios.md)).
4. `scenarios`: per scenario, the source voltage and the controls' settling into a network state
   ([Scenarios](scenarios.md)); the power flow at that state is the label.
5. `opf`: optional OPF labels ([OPF labels](opf.md)). The Kron and positive-sequence views are
   computed from a dataset afterwards ([Outputs](outputs.md#7-views)).
6. `settings`: run in chunks and write ([Outputs](outputs.md)).

Four keys are required; every other key has a default:

```yaml
dataset_name: my_dataset
networks: {include: [ieee13]}
scenarios: {n_scenarios_per_variant: 100}
settings: {seed: 1}
```

- **Optional sections** (`wind`, `storage`, `dg`, `opf`, `loads.zip`, `pv.trip`,
  `pv.volt_watt`, `variants.neutral_earthing`, `variants.topology`) are off when null, their
  default, and on when given as a mapping: `dg: {}` turns dispatchable generators on with every
  default.
- **Choices** (`loads`, `pv.reactive`, `scenarios.controls`, `opf.costs`) take the keys of one
  variant, named by a tag (`provider`, `mode`, `preset`) that may be omitted for the default
  variant: `loads: {provider: network_loadshapes}`, `scenarios: {controls: {tap_jitter_steps: 1}}`.
  A key of another variant is an error.

Sample configs in `scripts/config/`:

| Config | Shows |
|---|---|
| `default.yaml` | a commented starting point; every optional key it sets is at its default |
| `ieee13_small.yaml` | the smallest power-flow dataset: IEEE 13, 8 variants of 5 scenarios |
| `ieee123.yaml` | regulators and capacitors settled per scenario; ANSI voltage limits |
| `csiro_feeder.yaml` | a four-wire LV feeder: phase reallocation, PV |
| `csiro_enwl_pf.yaml` | most keys written out |
| `edp_rural.yaml` | loads from EDP's smart-meter profiles; EN 50160 voltage limits |
| `opf_small.yaml` | OPF labels on one LV feeder in seconds |
| `opf_slice.yaml` | OPF labels on five LV feeders with PV that pushes voltages over the limit |
| `sample.yaml` | the v2.0 sample dataset: IEEE 13 and EDP rural, power-flow and OPF labels |
| `qsts_sample.yaml` | chronological power flow: two 8-minute trajectories on IEEE European LV |
| `health.yaml` | a small catalog health run: every network but `csiro_enwl/n13_f4` (fails C1) |

## Checking a config

`gridfm_datakit_distr generate <config> --dry-run` validates the config, loads its networks (they
must be fetched) and prints the counts of scenarios, work units, nodes and customers; it writes
nothing. An invalid config stops it with exit code 2 and every problem listed
at once, one line each: `<dotted.path>: <reason>` (list items as `[i]`). In Python,
`gridfm_datakit_distr.config.load_config(path)` runs the same config checks without the network
cache.

- Unknown keys are errors; a missing key takes its default.
- Types are not coerced: `"1"` is not a number, `true` is not an integer (an integer is a valid
  number); `.inf` and `.nan` are refused.
- A number with an exponent is a float, as in YAML 1.2 (`1e-10`, `1.0e3`); a duplicated key is an
  error.
- Units are SI unless the key's name says otherwise (`_pu`, `kwp` in kW).

**Dataset identity.** The dataset's `manifest.json` stores the resolved config, every default
filled in; its `config_hash` covers every key except `settings.data_dir`, `num_processes` and
`overwrite`. When `generate` resumes, refuses or overwrites a dataset:
[Command-line reference](cli.md#generate).

## Value specs

A key of type *value spec* takes a number or a distribution, drawn anew each time its description
says (per variant, per scenario, per unit):

- `0.5`: always 0.5.
- `{distribution: uniform, low: 0.9, high: 1.1}`: uniform on [low, high); low < high.
- `{distribution: log_uniform, low: 0.5, high: 2.0}`: `exp(u)` with `u` uniform on
  [ln low, ln high), median `sqrt(low · high)`; 0 < low < high.
- `{distribution: normal, mean: 1.0, std: 0.05, min: 0.9, max: 1.1}`: normal truncated to
  [min, max], each bound optional; std > 0; out-of-range draws are redrawn, never clipped.
- `{distribution: choice, values: [1, 5, 20], weights: [2, 1, 1]}`: one of `values` (numbers),
  with probabilities proportional to `weights` (non-negative, positive sum; default: equal).

The range in the Type column holds for every value a spec can draw. Under a lower bound, a fixed
number, a (log-)uniform's `low` or any choice below it is an error, while a normal is truncated
at it. Under an upper bound, the largest possible draw must respect it: a (log-)uniform's `high`,
the largest choice, the end of a normal. A normal's unbounded side ends 6 std beyond its mean
(or beyond its other bound, when that is further out), so under an upper bound it needs a `max`
unless mean + 6 std fits; a `[min, max]` outside mean ± 6 std is an error.

## Top level

Top-level keys, in the order a dataset is built. `wind`, `storage`, `dg` and `opf` are off
when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `dataset_name` | string matching `^[A-Za-z0-9][A-Za-z0-9._-]*$` | required | Name of the dataset: its directory is `<settings.data_dir>/<dataset_name>`. |

## `networks`

Which catalog and custom networks enter the dataset, which model of each is loaded and how
it is normalised ([Networks](networks.md)).

| Key | Type | Default | Description |
|---|---|---|---|
| `networks.include` | list of strings (each of at least 1 character), at least 1 item | required | Catalog or custom network ids or `fnmatch` patterns (`*` also matches `/`), each matching a network; `<pattern>@<representation>` loads that representation. Sorted by id, they number the networks (`network_idx`) ([Networks](networks.md#selecting-networks)). |
| `networks.neutral_representation` | one of `explicit`, `kron` | `explicit` | `kron`: the `kron` representation where a network has one; `explicit`: each network's default model. An `@representation` in `include` wins. |
| `networks.trafo_thermal_mode` | one of `current`, `power`, `both` | `current` | What holds a rated transformer to its ratings in the OPF, its verification, the classes and the statistics: `current`, every coil of every winding within its rated current (`kVA / (phases · coil kV)`) and every terminal of a delta winding within √3 times it; `power`, every coil's `phases · |V| |I|` within the winding's kVA; `both` ([OPF labels](opf.md#the-problem)). A dataset made without it reads as `power`. |
| `networks.s_base_va` | `auto` or a number > 0 (VA) | `auto` | Power base (VA) of every network (`catalog/networks.s_base_va`, `export-posseq`). `auto`: per network, its largest source-zone transformer, else its total nominal load, else 1 MVA. |
| `networks.load_vminpu` | number > 0 and < 1 | `0.6` | Lower end of the voltage window (pu of rated) within which every load and DER unit is constant P, Q; outside it OpenDSS makes it an impedance and the scenario is `off_setpoint`. |
| `networks.load_vmaxpu` | number > 1 | `1.5` | Upper end of that window. |

### `networks.voltage_limits`

Voltage limits, per unit of each bus's nominal line-to-neutral voltage
(`variants/nodes.kv_nominal_ln`). They bound the OPF, count the violations in `stats` and
set `export-posseq`'s limits; the power-flow labels do not depend on them. Defaults: UK ESQCR
(230 V +10 %/-6 %); ANSI C84.1 Range A is 0.95 to 1.05. A phase-to-phase pair is bounded
at the same per-unit limits of its nominal voltage ([OPF labels](opf.md)).

| Key | Type | Default | Description |
|---|---|---|---|
| `networks.voltage_limits.vmin_pu` | number > 0 | `0.94` | Lower limit; below `vmax_pu`. |
| `networks.voltage_limits.vmax_pu` | number > 0 | `1.1` | Upper limit. |
| `networks.voltage_limits.v_nev_max_v` | null, a number > 0 (V), `iec_touch_dry`, `iec_touch_wet` or `ieee1695_stray` | null | Cap (V) on the voltage to earth of every explicit neutral node (but ideal grounds and `ground_by_convention` nodes) in the OPF, its verification and its evaluation; null: none, as in OpenDSS and PowerModelsDistribution. Presets: `iec_touch_dry` 50 V, `iec_touch_wet` 25 V (IEC 60364-4-41 touch voltage), `ieee1695_stray` 10 V (IEEE Std 1695-2016). |

### `networks.custom[]`

A local OpenDSS circuit, outside the catalog, that `include` selects by its id like a
catalog network ([Networks](networks.md#custom-networks)): the recipe keys of a catalog
network, and its licence and citation. Its row of `catalog/networks` has source `local` and
the fingerprint of the master and the files it includes.

| Key | Type | Default | Description |
|---|---|---|---|
| `networks.custom[].id` | string: `/`-separated names of letters, digits, `.`, `_`, `-` | required | Network id, unique and not a catalog network's; each name starts with a letter or digit. |
| `networks.custom[].master` | string of at least 1 character | required | Path of the OpenDSS master file; a relative one is resolved against the config file's folder (the working directory for a mapping) and stored absolute. |
| `networks.custom[].neutral` | one of `explicit`, `kron`, `mixed` or null | null | Expected neutral representation (check C6); null: any. |
| `networks.custom[].extra_commands` | list of strings | `[]` | OpenDSS commands run right after the master. |
| `networks.custom[].master_stop_before` | string or null | null | Compile only the lines of the master before this line (compared stripped, ignoring case); the cut is written to a temporary folder, not next to the master. |
| `networks.custom[].base_loads` | one of `as_is`, `loadshape_coincident_peak` | `as_is` | `loadshape_coincident_peak`: each load's base kW and kvar from its loadshape, scaled to the network's coincident peak ([Networks](networks.md#how-a-network-is-prepared)). |
| `networks.custom[].nominal_kv_ln` | mapping of number (kV, line to line) to number (kV) | `{}` | Nominal phase-to-neutral voltage (kV) of the buses of a voltage level, keyed by the level's line-to-line base (kV), where it differs from the base. |
| `networks.custom[].load_level` | boolean | `true` | Whether its variants draw the load level `loads.variant_scale`. |
| `networks.custom[].license` | string | `custom` | Licence (`catalog/networks.license`). |
| `networks.custom[].citation` | string | `` | Citation (`catalog/networks.citation`). |

## `loads`

Where the loads come from. One of the following, by `provider` (default `synthetic`).

### `loads` with `provider: synthetic`

`P = L · g · m · P_nominal`, lagging `Q = P · tan(acos(pf))`
([Scenarios](scenarios.md#loads)).

| Key | Type | Default | Description |
|---|---|---|---|
| `loads.variant_scale` | value spec, > 0 | `{distribution: log_uniform, low: 0.3787878787878788, high: 2.64}` | Load level `L`, drawn per variant; networks with catalog `load_level: false` keep 1 ([Networks](networks.md#load-level)). |
| `loads.global_scale` | value spec, ≥ 0 | `{distribution: uniform, low: 0.1, high: 1.2}` | Factor `g` on every load, drawn per scenario. |
| `loads.local_sigma` | number ≥ 0 | `0.3` | Sigma of the mean-1 log-normal factor `m`, drawn per customer and scenario; 0: none. |
| `loads.power_factor` | value spec, > 0 and ≤ 1 | `{distribution: uniform, low: 0.9, high: 0.99}` | Power factor `pf`, drawn per customer and scenario. |

### `loads` with `provider: network_loadshapes`

The loads' daily (else yearly) loadshapes in the source model, at a profile time drawn
per scenario ([Scenarios](scenarios.md#loads)); `generate` refuses a network without them.

| Key | Type | Default | Description |
|---|---|---|---|
| `loads.same_timestamp` | boolean | `true` | `true`: one profile time per scenario, also the PV hour; `false`: one per customer, the PV hour drawn on its own. |

### `loads.zip`

Voltage-dependent customers: each one's `P` and `Q` mix constant impedance (`z`), constant
current (`i`) and constant power (`p = 1 - z - i`), `P = P0 (z_p r^2 + i_p r + p_p)`,
`Q = Q0 (z_q r^2 + i_q r + p_q)`, `r` the voltage across each of its branches over the rated
one and `P0 + j Q0` the scenario's setpoint (OpenDSS `model=8`). The four weights are drawn
per customer and variant, each from its own stream; every draw must leave `p_p, p_q >= 0`
([Variants](variants.md#zip-loads)). The defaults spread each `z` and `i` over [0, 0.5): a
range for training data, not a fitted load class. With any `provider`. Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `loads.zip.z_p` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 0.5}` | Constant-impedance share of `P`. |
| `loads.zip.i_p` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 0.5}` | Constant-current share of `P`. |
| `loads.zip.z_q` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 0.5}` | Constant-impedance share of `Q`. |
| `loads.zip.i_q` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 0.5}` | Constant-current share of `Q`. |

## `variants`

Perturbed copies of each network ([Variants](variants.md)). A fixed `1.0` (null for the
resistance and the added earthing, 0 for the fraction) keeps the source's values and draws
nothing.

| Key | Type | Default | Description |
|---|---|---|---|
| `variants.n_variants` | integer ≥ 1 and ≤ 10000 | `4` | Variants per network (`v0000`-`v9999`). |
| `variants.feeder_length_scale` | value spec, > 0 | `1.0` | Factor on every line's length (switches excluded), drawn once per variant; it multiplies each line's `line_length_scale`. |
| `variants.line_length_scale` | value spec, > 0 | `{distribution: uniform, low: 0.9, high: 1.1}` | Factor on each line's length (switches excluded), drawn per line. |
| `variants.neutral_impedance_scale` | value spec, > 0 | `1.0` | Factor β on each line's neutral self impedance (√β on its phase-neutral mutuals), drawn per line with a neutral. |
| `variants.grounding_resistance_ohm` | value spec, > 0 or null | null | Resistance (Ω) of every earth electrode but the source's neutral bond, drawn per electrode; null: the source's values. |
| `variants.source_impedance_scale` | value spec, > 0 | `1.0` | Factor on the source impedance (`Z1`, `Z2`, `Z0`), drawn per variant. |
| `variants.phase_reallocation_fraction` | number ≥ 0 and ≤ 1 | `0.2` | Share of the single-phase loads moved to another phase of their bus in each variant; 0: none. |

### `variants.neutral_earthing`

Multiple earthing of the neutral (PME, MEN): an earth electrode from the neutral to
ground, `Reactor.pme_<bus>_<node>`, at a share of the neutral nodes not yet earthed, placed
and sized per variant ([Variants](variants.md#multiple-neutral-earthing)). Only on networks
with an explicit neutral; elsewhere nothing is drawn. Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `variants.neutral_earthing.share` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 1.0}` | Probability that an eligible neutral node gets an electrode, drawn per variant; 0: none. |
| `variants.neutral_earthing.resistance_ohm` | value spec, > 0 | `{distribution: log_uniform, low: 1.0, high: 100.0}` | Resistance (Ω) of each electrode, drawn per node and variant. |

### `variants.topology`

Switching of the network's own switches and lines, drawn per variant: the variant's
topology differs from the source's but energises the same nodes
([Variants](variants.md#topology)). Where the network offers fewer candidates than asked,
fewer are switched (none on a radial network without tie switches). Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `variants.topology.switch_reconfigurations` | integer ≥ 0 | `1` | Tie-switch swaps per variant: an open switch with both ends energised is closed and a closed switch on the loop it forms is opened, each drawn uniformly; 0: none. |
| `variants.topology.n_minus_1_outages` | integer ≥ 0 | `0` | Closed lines or switches opened per variant after the swaps, each drawn uniformly among those whose opening leaves every energised node fed; 0: none. |

## `pv`

Rooftop PV units: placed and sized per variant on the customers (every enabled load), output
per scenario from the clear sky at the variant's latitude, a day of the year and the hour,
times a cloud factor ([Variants](variants.md#rooftop-pv),
[Scenarios](scenarios.md#pv-output)).

| Key | Type | Default | Description |
|---|---|---|---|
| `pv.penetration` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 0.8}` | Probability that a customer gets a unit, drawn per variant; 0: no PV. |
| `pv.kwp` | value spec, > 0 | `{distribution: uniform, low: 0.5, high: 10.0}` | Peak power (kW) of each unit, drawn per customer and variant. |
| `pv.inverter_kva_per_kwp` | number > 0 | `1.1` | Inverter rating (kVA) per kWp; active power clips at it. |
| `pv.reactive_fraction` | value spec, ≥ 0 and ≤ 1 | `0.44` | Reactive limit as a fraction of the rating, in the OPF and the power flow (IEEE 1547 Category B: 0.44); drawn per unit and variant. |
| `pv.reactive_threshold` | value spec, ≥ 0 and ≤ 1 | `0.05` | Below this fraction of its rating in available power, a unit gives no reactive power (IEEE 1547 Category B: 0.05); drawn per unit and variant. |
| `pv.latitude` | value spec, ≥ -90 and ≤ 90 | `{distribution: uniform, low: 25.0, high: 55.0}` | Latitude (degrees, north positive) of the PV units, drawn per variant; the default spans the catalog's regions, from southern Florida to Cumbria. |
| `pv.cloudiness` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 1.0}` | Cloud cover `c`, drawn per scenario: output times `1 - 0.75 c^3.4`. |
| `pv.availability` | value spec, ≥ 0 and ≤ 1 | `1.0` | Factor on each unit's available power, drawn per unit and scenario (0: out of service). |

### `pv.reactive`

Reactive power of each inverter in the power flow. One of the following, by `mode` (default `power_factor`).

#### `pv.reactive` with `mode: power_factor`

Reactive power from a power factor: `q = -p · tan(acos(pf))`, within the reactive limit.

| Key | Type | Default | Description |
|---|---|---|---|
| `pv.reactive.power_factor` | value spec, > 0 and ≤ 1 | `1.0` | Power factor of each inverter, drawn per unit and variant. |

#### `pv.reactive` with `mode: uniform`

Reactive power drawn per unit and scenario, uniform across the reactive limit in both
directions (IEEE 1547's constant reactive power mode); power factor 1.

#### `pv.reactive` with `mode: volt_var`

IEEE 1547-2018 volt-var: `q` follows the unit's terminal voltage `v` (pu of nominal) on a
piecewise-linear curve, `+q_max` at or below `v1_pu`, 0 between `v2_pu` and `v3_pu`, `-q_max`
at or above `v4_pu`, linear between; then clipped to the rating circle at the unit's active
power (active power priority: volt-var never curtails). Power factor 1. Defaults: Category B,
`VRef` 1.0 ([Scenarios](scenarios.md#volt-var-and-volt-watt)). Not with `opf`.

| Key | Type | Default | Description |
|---|---|---|---|
| `pv.reactive.v1_pu` | number > 0 | `0.92` | End of full injection (pu). |
| `pv.reactive.v2_pu` | number > 0 | `0.98` | Start of the deadband (pu). |
| `pv.reactive.v3_pu` | number > 0 | `1.02` | End of the deadband (pu). |
| `pv.reactive.v4_pu` | number > 0 | `1.08` | Start of full absorption (pu). |

### `pv.trip`

Over- and under-voltage disconnection of the PV inverters, thresholds drawn per variant: a
unit beyond one in a solved scenario trips (`p = q = 0`) and the scenario is solved again
([Scenarios](scenarios.md#pv-voltage-trip)). Not with `opf`. Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `pv.trip.ov_pu` | value spec, > 0 | `{distribution: choice, values: [1.1, 1.14], weights: [0.5, 0.5]}` | Over-voltage threshold (pu of nominal). |
| `pv.trip.uv_pu` | value spec, > 0 | `{distribution: choice, values: [0.7, 0.8, 0.85, 0.88], weights: [0.25, 0.25, 0.25, 0.25]}` | Under-voltage threshold (pu of nominal); every value below every `ov_pu`. |

### `pv.volt_watt`

IEEE 1547-2018 volt-watt: a ceiling on each unit's active power,
`p_lim = s_rated · (1 - (1 - p_min_pu) · clip((v - v1_pu) / (v2_pu - v1_pu), 0, 1))`, so
`p = min(p_avail, p_lim)` ([Scenarios](scenarios.md#volt-var-and-volt-watt)). Not with
`opf`. Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `pv.volt_watt.v1_pu` | number > 0 | `1.06` | Voltage (pu) above which the ceiling falls. |
| `pv.volt_watt.v2_pu` | number > 0 | `1.1` | Voltage (pu) of the lowest ceiling. |
| `pv.volt_watt.p_min_pu` | number ≥ 0 and < 1 | `0.0` | Lowest ceiling, as a fraction of the rating `s_rated`. |

## `wind`

Small wind turbines behind an inverter (`Generator.wind_<load>`): placed and sized per
variant on the customers, output per scenario from a capacity factor shared by the network
times each unit's availability; inverter limits as PV's, in the power flow and the OPF
([Variants](variants.md#wind-turbines), [Scenarios](scenarios.md#wind-output)). Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `wind.penetration` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 0.3}` | Probability that a customer gets a unit, drawn per variant; 0: no wind. |
| `wind.kw` | value spec, > 0 | `{distribution: uniform, low: 5.0, high: 50.0}` | Rated power (kW) of each unit, drawn per customer and variant; the default spans small wind up to 50 kW, large for an LV customer ([Variants](variants.md#wind-turbines)). |
| `wind.inverter_kva_per_kw` | number > 0 | `1.1` | Inverter rating (kVA) per kW; active power clips at it. |
| `wind.power_factor` | value spec, > 0 and ≤ 1 | `1.0` | Power factor of each inverter in the power flow (absorbing below 1, within the reactive limit), drawn per unit and variant. |
| `wind.reactive_fraction` | value spec, ≥ 0 and ≤ 1 | `0.44` | Reactive limit as a fraction of the rating, in the OPF and the power flow (as `pv.reactive_fraction`); drawn per unit and variant. |
| `wind.reactive_threshold` | value spec, ≥ 0 and ≤ 1 | `0.05` | Below this fraction of its rating in available power, a unit gives no reactive power (as `pv.reactive_threshold`); drawn per unit and variant. |
| `wind.capacity_factor` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 1.0}` | Output per unit of rated power, one for every unit of the network, drawn per scenario. |
| `wind.availability` | value spec, ≥ 0 and ≤ 1 | `1.0` | Factor on each unit's available power, drawn per unit and scenario (0: out of service). |

## `storage`

Battery storage units at PV customers (`Generator.bess_<load>`), placed and sized per
variant, at a signed active set-point per scenario in the power flow and the OPF; with
`reactive_control` the OPF dispatches their reactive power within the inverter's limits
([Variants](variants.md#storage), [Scenarios](scenarios.md#storage-set-points),
[OPF labels](opf.md#the-problem)). Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `storage.share` | value spec, ≥ 0 and ≤ 1 | required | Probability that a PV customer gets a unit, drawn per variant. |
| `storage.kw` | value spec, > 0 or null | null | Rating (kW) of each unit, drawn per unit and variant; null: from its customer's kWp by the SMART-DS rule. |
| `storage.setpoint` | value spec, ≥ -1 and ≤ 1 | `{distribution: uniform, low: -1.0, high: 1.0}` | Active power as a fraction of the rating (positive discharging), drawn per unit and scenario. |
| `storage.reactive_control` | boolean | `true` | Whether the OPF dispatches each unit's reactive power, its active power fixed at the set-point; false: zero reactive power, as in the power flow. |
| `storage.inverter_kva_per_kw` | number ≥ 1 | `1.1` | Inverter rating (kVA) per kW of the unit's rating. |
| `storage.reactive_fraction` | value spec, ≥ 0 and ≤ 1 | `0.44` | Reactive limit in the OPF as a fraction of the inverter rating (as `pv.reactive_fraction`); drawn per unit and variant. |

## `dg`

Dispatchable generators (`Generator.dg_<load>`) at every 4th load, as in Geth, Claeys and
Deconinck (PSCC 2022): capacity `P^max` per network, set-point and availability `a` per
scenario; the OPF dispatches `0 <= p <= a · P^max` and `|q| <= q_max` within the capability
circle `p² + q² <= S²`, `S = a · inverter_kva_per_kw · P^max`,
`q_max = reactive_fraction · S` ([Variants](variants.md#dispatchable-generators),
[Scenarios](scenarios.md#dispatchable-generators), [OPF labels](opf.md#the-problem)). Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `dg.capacity_scale` | number > 0 | `1.0` | Total capacity as a multiple of the customers' total nominal apparent power, split equally. |
| `dg.setpoint` | value spec, ≥ 0 and ≤ 1 | `{distribution: uniform, low: 0.0, high: 1.0}` | Power-flow active power as a fraction of `a · P^max`, drawn per unit and scenario. |
| `dg.availability` | value spec, ≥ 0 and ≤ 1 | `1.0` | Availability `a`, drawn per unit and scenario (0: out of service). |
| `dg.inverter_kva_per_kw` | number ≥ 1 | `1.1` | Apparent-power rating (kVA) per kW of capacity. |
| `dg.reactive_fraction` | value spec, ≥ 0 and ≤ 1 | `0.44` | Reactive limit in the OPF as a fraction of the rating at the scenario's availability (as `pv.reactive_fraction`); drawn per unit and variant. |

## `scenarios`

None One of the following, by `mode` (default `snapshot` when omitted).

### `scenarios` with `mode: snapshot`

Independent operating points of each variant ([Scenarios](scenarios.md)); each scenario
draws from its own streams. The default temporal mode (``mode: snapshot``, omitted from the
hashed dump so existing snapshot runs keep their ``config_hash``).

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.n_scenarios_per_variant` | integer ≥ 1 and ≤ 2147483648 | required | Scenarios per variant of each network. |
| `scenarios.source_voltage_pu` | value spec, > 0 | `{distribution: uniform, low: 0.98, high: 1.05}` | Positive-sequence magnitude of the source's ideal voltage, drawn per scenario. |
| `scenarios.source_unbalance` | value spec, ≥ 0 and ≤ 1 | `0.0` | Ratio of the negative- to the positive-sequence magnitude of the source's ideal voltage, drawn per scenario with a uniform angle; needs a three-phase source ([Scenarios](scenarios.md#source-voltage)). |

### `scenarios.controls`

Regulator taps and capacitor states per scenario; ignored on a network without them. One of the following, by `mode` (default `static_settle`).

#### `scenarios.controls` with `mode: static_settle`

`ControlMode=STATIC` settles regulators and capacitors at the scenario's setpoints, the
regulated taps are jittered and settle again, and the state is frozen; a load ramp is the
fallback ([Scenarios](scenarios.md#controls)).

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.controls.tap_jitter_steps` | integer ≥ 0 | `2` | Largest jitter (tap steps) of each regulated winding's settled tap; 0: settle once. |

#### `scenarios.controls` with `mode: as_is`

The taps and capacitor states as compiled.

### `scenarios` with `mode: qsts`

Chronological trajectories of each variant (QSTS); selected by ``mode: qsts``.

The source voltage and unbalance, the PV units' cloud cover and the wind units' capacity
factor are slowly varying processes (:class:`Ar1Process`) advanced once per input row from
the trajectory seed streams, not drawn per independent scenario. The path
count ``R`` and the total observations ``R * T`` are derived from ``trajectories``;
``n_scenarios_per_variant`` is the derived ``R * T`` in the resolved config, for existing
consumers; a config may give it only with that value (a stored resolved config validates
again).

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.solar_day_of_year` | integer ≥ 1 and ≤ 365 or null | null | Synthetic day of the year of the source's first row, for the sun position only; it advances with the profile time across midnight. Null: drawn uniformly per trajectory. |

### `scenarios.trajectories`

The trajectory plan of a QSTS run: ``R`` equal-length paths over one source profile.

``start_indices[r]`` is the first warm-up source row (zero-based) of path ``r``; each path
then consumes ``warmup_steps`` warm-up rows and reports ``steps`` outputs, each closing
``M = output_step_s / input_step_s`` input rows. All durations are integer seconds;
``input_step_s`` must be a multiple of the control tick (``scenarios.controls.step_s``) and
``output_step_s`` a multiple of ``input_step_s``.

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.trajectories.start_indices` | list of integers, at least 1 item | required | First warm-up source row (zero-based) of each trajectory; its length is the path count R. Non-negative, non-empty. |
| `scenarios.trajectories.warmup_steps` | integer ≥ 0 | `0` | Warm-up input rows per path, consumed but never reported (W). |
| `scenarios.trajectories.steps` | integer ≥ 1 | required | Reported outputs per path (T >= 1). |
| `scenarios.trajectories.input_step_s` | integer > 0 | required | Duration of one input row in seconds (d); a multiple of the control tick. |
| `scenarios.trajectories.output_step_s` | integer > 0 | required | Duration of one output step in seconds: a multiple M of `input_step_s`; each output observes the end of its M input rows and stores their energies. |
| `scenarios.trajectories.calendar_origin` | string or null | null | ISO 8601 date or date-time of the source's first row (the start of row 0), recorded in `trajectories/paths` as given; null: the source is not dated. Metadata only: no season, weekday or sun position is derived from it. |

### `scenarios.controls`

The external control clock of a QSTS run: ticks of ``step_s`` seconds.

``mode: time`` advances the engine clock by integer ticks. ``adaptive`` (event-driven) solves
only the mandatory stops: each input row's first tick, each reported instant and the first
tick at or after each queued control action; it reproduces the fixed ticks and is accepted
only for RegControl (not inverse-time or reversible) and voltage or kvar CapControl devices,
refused before the first solve for any other control. Static settling and tap jitter are
snapshot controls and are rejected on the QSTS path.

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.controls.mode` | one of `time` | `time` |  |
| `scenarios.controls.step_s` | integer > 0 | required | Control tick in seconds (h); `trajectories.input_step_s` must be a multiple of it. |
| `scenarios.controls.adaptive` | boolean | `false` | Event-driven clock: solve only each input row's first tick, each reported instant and the first tick at or after each queued control action (the fixed ticks' results with fewer solves). Only for RegControl (not inverse-time or reversible) and voltage or kvar CapControl; any other enabled control is refused. |

### `scenarios.source_voltage_pu`

Positive-sequence magnitude of the source's ideal voltage (pu), slowly varying.

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.source_voltage_pu.mean` | number > 0 | `1.0` | Stationary mean (pu). |
| `scenarios.source_voltage_pu.sigma` | number ≥ 0 | `0.0` | Stationary standard deviation; 0: constant. |
| `scenarios.source_voltage_pu.tau_s` | number > 0 or null | null | Correlation time (s): lag-`d` correlation `exp(-d / tau_s)`; required when the process varies. |
| `scenarios.source_voltage_pu.lower` | number > 0 or null | null | Lower clipping bound (pu); required when varying. |
| `scenarios.source_voltage_pu.upper` | number or null | null | Upper clipping bound; null: none. |

### `scenarios.source_unbalance`

Negative- over positive-sequence magnitude of the source's ideal voltage, slowly varying;
its angle starts uniform on ``[0, 2 pi)`` per trajectory and drifts as a zero-mean AR(1)
with ``angle_sigma_rad`` and the same ``tau_s``, wrapped (never clipped).

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.source_unbalance.mean` | number ≥ 0 and ≤ 1 | `0.0` | Stationary mean. |
| `scenarios.source_unbalance.sigma` | number ≥ 0 | `0.0` | Stationary standard deviation; 0: constant. |
| `scenarios.source_unbalance.tau_s` | number > 0 or null | null | Correlation time (s): lag-`d` correlation `exp(-d / tau_s)`; required when the process varies. |
| `scenarios.source_unbalance.lower` | number ≥ 0 and ≤ 1 | `0.0` | Lower clipping bound. |
| `scenarios.source_unbalance.upper` | number ≥ 0 and ≤ 1 | `1.0` | Upper clipping bound. |
| `scenarios.source_unbalance.angle_sigma_rad` | number ≥ 0 | `0.0` | Standard deviation of the angle's drift (rad); 0: fixed. |

### `scenarios.cloudiness`

A fraction shared by a network's sites plus a residual per site: the common AR(1) value
plus a zero-mean AR(1) residual per unit (``residual_sigma``, ``residual_tau_s``), clipped
per unit; one clipped unit-row counts once. Lag-0 correlation between two sites before
clipping: ``sigma^2 / (sigma^2 + residual_sigma^2)``.

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.cloudiness.mean` | number ≥ 0 and ≤ 1 | `0.0` | Stationary mean. |
| `scenarios.cloudiness.sigma` | number ≥ 0 | `0.0` | Stationary standard deviation; 0: constant. |
| `scenarios.cloudiness.tau_s` | number > 0 or null | null | Correlation time (s): lag-`d` correlation `exp(-d / tau_s)`; required when the process varies. |
| `scenarios.cloudiness.lower` | number ≥ 0 and ≤ 1 | `0.0` | Lower clipping bound. |
| `scenarios.cloudiness.upper` | number ≥ 0 and ≤ 1 | `1.0` | Upper clipping bound. |
| `scenarios.cloudiness.residual_sigma` | number ≥ 0 | `0.0` | Standard deviation of each site's residual; 0: none. |
| `scenarios.cloudiness.residual_tau_s` | number > 0 or null | null | Correlation time of the residuals (s); null: `tau_s`. |

### `scenarios.wind_capacity_factor`

A fraction shared by a network's sites plus a residual per site: the common AR(1) value
plus a zero-mean AR(1) residual per unit (``residual_sigma``, ``residual_tau_s``), clipped
per unit; one clipped unit-row counts once. Lag-0 correlation between two sites before
clipping: ``sigma^2 / (sigma^2 + residual_sigma^2)``. Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.wind_capacity_factor.mean` | number ≥ 0 and ≤ 1 | `0.0` | Stationary mean. |
| `scenarios.wind_capacity_factor.sigma` | number ≥ 0 | `0.0` | Stationary standard deviation; 0: constant. |
| `scenarios.wind_capacity_factor.tau_s` | number > 0 or null | null | Correlation time (s): lag-`d` correlation `exp(-d / tau_s)`; required when the process varies. |
| `scenarios.wind_capacity_factor.lower` | number ≥ 0 and ≤ 1 | `0.0` | Lower clipping bound. |
| `scenarios.wind_capacity_factor.upper` | number ≥ 0 and ≤ 1 | `1.0` | Upper clipping bound. |
| `scenarios.wind_capacity_factor.residual_sigma` | number ≥ 0 | `0.0` | Standard deviation of each site's residual; 0: none. |
| `scenarios.wind_capacity_factor.residual_tau_s` | number > 0 or null | null | Correlation time of the residuals (s); null: `tau_s`. |

### `scenarios.inverter`

Time-dependent local behaviour of the PV inverters on a QSTS path: their trip
delays, return to service and ramp with ``pv.trip``, and the settling of their volt-var and
volt-watt curves (``pv.reactive``, ``pv.volt_watt``) at each tick. The thresholds and curves
themselves are ``pv``'s. A synthetic setting patterned on IEEE 1547-2018's Category II
defaults: no grid-code compliance is claimed.

The state advances once per accepted control tick of ``h`` seconds, on the voltages a unit's
protection reads (every terminal pair, phase to neutral and phase to phase, per unit of its
nominal: the snapshot trip's); a decision taken on the solution of tick ``t`` applies from tick
``t + h``. A unit trips once its voltage has been above ``pv.trip.ov_pu`` for ``ov_delay_s``
(below ``uv_pu`` for ``uv_delay_s``), each accepted tick counting ``h`` seconds and a tick
back within the threshold resetting the count; a tripped unit injects nothing. It returns
once every voltage it reads has stayed within ``[reconnect_v_min_pu, reconnect_v_max_pu]``
for ``reconnect_delay_s`` without a break, then its active power is capped at
``min(1, s / ramp_s)`` of its rating ``s`` seconds after the return. The band lies strictly
inside the trip thresholds (hysteresis); the curves have none.

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.inverter.ov_delay_s` | number ≥ 0 | `2.0` | Time (s) above the over-voltage threshold (`pv.trip.ov_pu`) before a unit trips; each accepted tick counts `controls.step_s`. |
| `scenarios.inverter.uv_delay_s` | number ≥ 0 | `10.0` | Time (s) below the under-voltage threshold (`pv.trip.uv_pu`) before a unit trips. |
| `scenarios.inverter.reconnect_v_min_pu` | number > 0 | `0.917` | Lower edge (pu) of the band every voltage of a tripped unit must stay in to return; above every `pv.trip.uv_pu`. |
| `scenarios.inverter.reconnect_v_max_pu` | number > 0 | `1.05` | Upper edge (pu) of the return band; below every `pv.trip.ov_pu`. |
| `scenarios.inverter.reconnect_delay_s` | number ≥ 0 | `300.0` | Time (s) a tripped unit's voltages must stay in the band, without a break, before it returns. |
| `scenarios.inverter.ramp_s` | number ≥ 0 | `300.0` | Return ramp (s): after returning, a unit's active power is capped at `min(1, elapsed / ramp_s)` of its rating; 0: full output at once. |
| `scenarios.inverter.tolerance` | number > 0 and ≤ 0.001 | `1e-06` | Volt-var and volt-watt have settled at a tick when no unit is further than this from its curves, as a fraction of its rating. |
| `scenarios.inverter.max_iterations` | integer ≥ 1 | `500` | Damped steps of volt-var and volt-watt at one tick before the path fails there (`not_converged`). |
| `scenarios.inverter.relaxation` | number > 0 and ≤ 1 | `1.0` | First and largest damping `w` of the steps `x <- (1 - w) x + w T(x)`; it halves when the residual grows or turns, and regrows by 1.25 up to this value. |

### `scenarios.storage`

The energy of the generated storage units (``storage``) on a QSTS path: each
unit's capacity, usable range, charge and discharge ratings and efficiencies, its energy at the
start of each path's warm-up and the baseline policy that requests its active power. The
placement, power rating, inverter rating and reactive limit are ``storage``'s; its drawn
``setpoint`` is not used. A unit of rating ``P`` kW has the capacity ``energy_kwh_per_kw · P``
kWh (3.6e6 J per kWh), the usable range ``[soc_min, soc_max]`` of it, the charge and discharge
ratings ``charge_rating · P`` and ``discharge_rating · P`` (W at its terminals), and stores
``eta_charge`` of the energy it charges and delivers ``eta_discharge`` of the energy it
discharges. Every request is clipped to what the unit can hold for the tick, and the energy
advances once per accepted control tick. Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.storage.energy_kwh_per_kw` | number > 0 | required | Energy capacity (kWh) per kW of the unit's power rating. |
| `scenarios.storage.soc_min` | number ≥ 0 and ≤ 1 | `0.0` | Lowest usable energy, as a fraction of capacity. |
| `scenarios.storage.soc_max` | number ≥ 0 and ≤ 1 | `1.0` | Highest usable energy, as a fraction of capacity. |
| `scenarios.storage.charge_rating` | number ≥ 0 and ≤ 1 | `1.0` | Largest charging power as a fraction of the unit's power rating. |
| `scenarios.storage.discharge_rating` | number ≥ 0 and ≤ 1 | `1.0` | Largest discharging power as a fraction of the unit's power rating. |
| `scenarios.storage.eta_charge` | number > 0 and ≤ 1 | required | Charging efficiency: the share of the energy taken at the terminals that is stored. |
| `scenarios.storage.eta_discharge` | number > 0 and ≤ 1 | required | Discharging efficiency: the share of the stored energy drawn that reaches the terminals. |
| `scenarios.storage.initial_soc` | number or list of numbers | required | Energy of every unit at the start of each path's warm-up, as a fraction of capacity within `[soc_min, soc_max]`; a list: one value per path (`start_indices`). |
| `scenarios.storage.policy` | one of `idle`, `scripted`, `load_following` | `idle` | Baseline request of each unit's active power: `idle` (none), `scripted` (`schedule`) or `load_following` (its customer's demand minus its PV unit's output, as drawn: discharging to cover a net import, charging from a surplus). |
| `scenarios.storage.schedule` | list of numbers or null | null | With `scripted`: the requested active power of every unit as a fraction of its power rating (positive discharging), one per input row from the first warm-up row (`warmup_steps + steps * M` values), held over the row. |
| `scenarios.storage.strict` | boolean | `false` | With `scripted`: refuse a schedule that any unit cannot follow exactly on any path, before the first solve; false: clip it and record the limit. |

### `scenarios.plans`

Multi-period storage planning windows on every QSTS trajectory (``plans/*`` tables). Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.plans.run_id` | string matching `^[A-Za-z0-9_]+$` | `plan` | Identifier of this planning run in `plans/*` (`[A-Za-z0-9_]+`). |
| `scenarios.plans.horizon` | integer ≥ 2 | required | Consecutive trajectory outputs per planned window (H >= 2). |
| `scenarios.plans.stride` | integer ≥ 1 or null | null | Step between consecutive window starts (`0, stride, 2*stride, ...` while `j0 + horizon <= steps`); null: non-overlapping (`stride = horizon`). Mutually exclusive with `start_steps`. |
| `scenarios.plans.start_steps` | list of integers or null | null | Explicit zero-based output step `j0` where each window starts; mutually exclusive with `stride`. |
| `scenarios.plans.storage_mode` | one of `relaxed`, `prescribed` | `relaxed` | `relaxed`: continuous charge and discharge variables (simultaneous use is flagged as unverified); `prescribed`: fixed per-period direction from `charging`. |
| `scenarios.plans.charging` | list of boolean or null | null | With `storage_mode: prescribed`: length-`horizon` flags (`true` admits charging, `false` admits discharging; zero power admitted in both), applied to every storage unit. |
| `scenarios.plans.terminal_rule` | one of `cyclic`, `cyclic_min`, `free`, `band`, `value` | `cyclic` | Terminal energy rule at boundary `H`: `cyclic` (`E[H] = E[0]`), `cyclic_min` (`E[H] >= E[0]`), `free` (within usable limits), `band` (`terminal_soc_band`) or `value` (`terminal_value_eur_per_mwh`). |
| `scenarios.plans.terminal_soc_band` | list of 2 numbers or null | null | With `terminal_rule: band`: `(soc_lo, soc_hi)` fraction of capacity at boundary `H`, within `[storage.soc_min, storage.soc_max]`. |
| `scenarios.plans.terminal_value_eur_per_mwh` | number or null | null | With `terminal_rule: value`: value of remaining stored energy at boundary `H` (EUR/MWh, subtracted from the objective). |
| `scenarios.plans.replay` | boolean | `true` | Replay each solved window live on the trajectory with free controls and record `plans/executions` (windows with `start_step > 0` require `scenarios.storage.policy: idle`). |

#### `scenarios.plans.tariff`

EUR/MWh tariff of a planned window: import, export and AC storage throughput. Each price
is either one constant or a list of ``horizon`` values.

| Key | Type | Default | Description |
|---|---|---|---|
| `scenarios.plans.tariff.buy_eur_per_mwh` | number or list of numbers | required | Net import price at the source (EUR/MWh); scalar or list of length `horizon`. |
| `scenarios.plans.tariff.sell_eur_per_mwh` | number or list of numbers | `0.0` | Net export price at the source (`>= 0`, EUR/MWh): below `buy_eur_per_mwh` in every period or equal to it in every period, never a mix; scalar or list of length `horizon`. |
| `scenarios.plans.tariff.use_eur_per_mwh` | number or list of numbers | `0.0` | Storage AC throughput price (`>= 0`, EUR/MWh); scalar or list of length `horizon`. |

## `opf`

OPF labels: the minimum-cost OPF of every scenario, verified in OpenDSS, next to the
power-flow labels ([OPF labels](opf.md)). Needs the `opf` extra (CasADi). Optional: off when null (the default).

| Key | Type | Default | Description |
|---|---|---|---|
| `opf.time_limit_s` | number > 0 | `300.0` | Wall-clock limit (s) of each Ipopt solve; a retry from the power flow can double it ([OPF labels](opf.md#reproducibility)). |
| `opf.zip_objective` | one of `import_cost`, `loss_aware` | `import_cost` | `import_cost`: the source's power at its cost, as PowerModelsDistribution; `loss_aware`: minus the source's `c1` times the ZIP loads' deviation from their set-points, so that lowering the voltages to shed load gains nothing ([OPF labels](opf.md#the-problem)). The same without ZIP loads. |
| `opf.source_power_at` | one of `terminal`, `ideal` | `terminal` | Where the source's power (`opf_meta.source_p_w`) is read: `terminal`, into the network at the source bus; `ideal`, behind the source impedance, its losses included, as PowerModelsDistribution's reference generator. |

### `opf.costs`

Cost coefficients. One of the following, by `preset` (default `economic`).

#### `opf.costs` with `preset: economic`

Source 1 per W, PV and wind units 0 (minimum import), dispatchable generators 0.1, with a
small quadratic tie-break on each unit's output per unit of its rating
([OPF labels](opf.md#the-problem)).

| Key | Type | Default | Description |
|---|---|---|---|
| `opf.costs.p_tiebreak_pu` | number ≥ 0 | `0.0001` | `c2 = p_tiebreak_pu / s_rated` per W² of each PV unit, wind unit and dispatchable generator (`s_rated`: `scenarios/der.s_rated_va`): a strictly convex cost in its active power, the marginal cost at the rating `2 p_tiebreak_pu`; 0: none. |
| `opf.costs.q_tiebreak_pu` | number ≥ 0 | `1e-05` | `q_tiebreak_pu / s_rated` per var² on the reactive power of each PV unit, wind unit, storage unit and dispatchable generator; 0: none. |
| `opf.costs.export_price_ratio` | number ≥ 0 and ≤ 1 | `1.0` | The source's price of export over its price of import: power the source takes back from the network costs `-export_price_ratio · source_c1` per W, and the source's `c2` applies to import alone; 1 with `c2 = 0`: export counts as negative import ([OPF labels](opf.md#the-problem)). |

#### `opf.costs` with `preset: sampled`

Coefficients of `c2 p^2 + c1 p` (`p` in W) drawn per scenario: one pair for the source,
one per PV unit, one per dispatchable generator, one per wind unit (drawn last: enabling wind
leaves the others unchanged).

| Key | Type | Default | Description |
|---|---|---|---|
| `opf.costs.source_c1` | value spec, ≥ 0 | `1.0` | Source, per W. |
| `opf.costs.source_c2` | value spec, ≥ 0 | `0.0` | Source, per W². |
| `opf.costs.pv_c1` | value spec, ≥ 0 | `{distribution: uniform, low: 0.0, high: 1.0}` | PV unit, per W. |
| `opf.costs.pv_c2` | value spec, ≥ 0 | `0.0` | PV unit, per W². |
| `opf.costs.dg_c1` | value spec, ≥ 0 | `0.1` | Generator, per W. |
| `opf.costs.dg_c2` | value spec, ≥ 0 | `0.0` | Generator, per W². |
| `opf.costs.wind_c1` | value spec, ≥ 0 | `{distribution: uniform, low: 0.0, high: 1.0}` | Wind unit, per W (as `pv_c1`). |
| `opf.costs.wind_c2` | value spec, ≥ 0 | `0.0` | Wind unit, per W². |
| `opf.costs.export_price_ratio` | number ≥ 0 and ≤ 1 | `1.0` | The source's price of export over its price of import: power the source takes back from the network costs `-export_price_ratio · source_c1` per W, and the source's `c2` applies to import alone; 1 with `c2 = 0`: export counts as negative import ([OPF labels](opf.md#the-problem)). |

## `settings`

How the run is executed and written. `data_dir`, `num_processes` and `overwrite` are
execution-only: outside the config hash, overridden by `generate`'s options.

| Key | Type | Default | Description |
|---|---|---|---|
| `settings.data_dir` | string of at least 1 character | `./data` | Parent directory of the dataset, `<data_dir>/<dataset_name>`. |
| `settings.seed` | integer ≥ 0 | required | Root of the seed tree: every draw is keyed by seed, network id, indices and quantity, never by the order of work ([Scenarios](scenarios.md#seeds-and-reproducibility)). |
| `settings.num_processes` | integer ≥ 1 or null | null | Worker processes; null: one per CPU core. |
| `settings.chunk_size` | integer ≥ 1 | `500` | Scenarios per work unit: one Parquet part per table, the unit of resume. |
| `settings.residual_sample_rate` | number ≥ 0 and ≤ 1 | `0.01` | Share of converged scenarios whose Kirchhoff residual is stored (`scenario_meta.residual_rel`). |
| `settings.overwrite` | boolean | `false` | Replace a dataset of another config hash or versions; `false` refuses. |
| `settings.validation_tolerance` | number > 0 and ≤ 1e-08 | `1e-10` | OpenDSS `Tolerance` of every solve; at most 1e-8 for the 1e-6 setpoint check. |
