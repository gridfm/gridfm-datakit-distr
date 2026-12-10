# Variants

A *variant* is a perturbed copy of a catalog network: its parameters, the phases of some customers
and its rooftop PV and storage units are drawn once, then many [scenarios](scenarios.md) are solved on it.
Variant `k` of network `n` is stored as `n/v{k:04d}` with what was drawn
([Outputs §4](outputs.md#4-variant-level)). Keys: [`variants`](config.md#variants),
[`variants.admittance`](config.md#variantsadmittance),
[`variants.phase_reallocation`](config.md#variantsphase_reallocation), [`der.pv`](config.md#derpv),
[`der.storage`](config.md#derstorage), [`der.dg`](config.md#derdg).

**Defaults.** 4 variants per network, each with every line length scaled by its own factor
uniform in 0.9–1.1, 20 % of the movable single-phase customers moved to another phase, and PV at a
share of the customers drawn uniformly in 0–0.8; no storage, no dispatchable generators and the
source impedance as compiled. Earthing resistances and neutral impedances stay as in the source. The source network itself is never a variant; this gives one variant equal to it:

```yaml
variants:
  n_variants: 1
  admittance: {line_length_scale: 1.0}
  phase_reallocation: {enabled: false}
der:
  pv: {penetration: 0}
```

## Perturbations

Every value is drawn independently per element (a value spec gives its distribution; a number
fixes it).

| Perturbation | Key | Elements | What changes |
|---|---|---|---|
| Line length | `variants.admittance.line_length_scale` | every enabled line that is not a switch | the length × a factor `a`: series impedance and shunt admittance scale by exactly `a` |
| Neutral impedance | `variants.admittance.neutral_impedance_scale` | lines with neutral conductors (models with an explicit neutral) | the neutral self impedances × `β`, the phase-neutral mutual impedances × `√β`, so the line stays passive for any `β > 0`; capacitances unchanged |
| Source impedance | `variants.admittance.source_impedance_scale` | the voltage source (every network) | its `Z1`, `Z2`, `Z0` × a factor `s`, one per variant: its admittance and short-circuit power divided by exactly `s`, [below](#source-impedance) |
| Earthing resistance | `variants.admittance.grounding_resistance_ohm` | existing earth electrodes: wye transformer windings grounded through `Rneut ≥ 0`, grounding reactors (neutral to ground) | their resistance (Ω); `null` keeps the source's |
| Phase reallocation | `variants.phase_reallocation` | enabled single-phase loads with one phase conductor, at a bus that has another phase | `fraction` of them (rounded), chosen uniformly, each moved to one of the other phases of its bus, chosen uniformly; its neutral connection is kept |
| Rooftop PV | `der.pv` | every enabled load (a *customer*) | PV units: [below](#rooftop-pv) |
| Storage | `der.storage` | the customers with PV | storage units: [below](#storage) |
| Dispatchable generators | `der.dg` | every 4th customer | not drawn: the same units in every variant, [below](#dispatchable-generators) |

Not perturbed: switches (impedance and state; topology never changes), a grounding reactor that
bonds the neutral to a source's star point (CSIRO's `Reactor.grounding`, which carries the whole
return current), neutrals tied solidly to node 0 in a bus definition, phase-to-phase and
multi-phase loads. A perturbation without elements to act on does nothing, and in the catalog:

- neutral impedances exist only on four-wire lines: the CSIRO feeders and the EDP networks;
- earth electrodes exist only in the EDP networks (the wye windings of their LV transformers,
  grounded through `Rneut`). The IEEE feeders have none, and the CSIRO feeders' only grounding
  element is the neutral's bond at the source bus: on both, `grounding_resistance_ohm` changes
  nothing;
- IEEE 37, IEEE 8500 and EDP industrial have no movable single-phase loads.

## Rooftop PV

- **Placement.** The penetration `ρ` (`der.pv.penetration`) is drawn once per variant; each customer
  then gets PV when its own uniform draw is below `ρ`, so the realised share
  (`scenario_meta.der_penetration`) scatters around `ρ`. Placement is monotone in the penetration:
  a customer with PV at 20 % has it, with the same size, at 40 %. `penetration: 0` places none.
- **Default density.** Uniform on [0, 0.8), median 0.40. Electricity North West's 14 374
  distribution substations with 5 or more customers have a median of 0.043 MCS-certified PV
  installations per customer (SP Electricity North West open data, MCS installations per
  substation), a lower bound since MCS certifies only part of the installations: the default's
  median is about 9 times it, and 32.5 % of its draws lie within the substations' 5–95 % range
  (0.003–0.263). The default therefore describes mostly networks with far more PV than today's,
  hence frequent reverse flow: at the default config the load of most of the catalog's CSIRO
  networks, all feeders summed as at their substation, is negative at its 10th percentile over
  scenarios, against 0.7 % of the substations Electricity North West monitors (SP Electricity
  North West open data, LV load duration curves).
- **Unit.** An OpenDSS generator `Generator.pv_<load>` on its customer's nodes (after any phase
  move), with the customer's phases, voltage and wye or delta connection; constant P and Q within
  the load voltage window ([`normalisation.loads`](config.md#normalisationloads)).
- **Size and inverter.** `kwp` per unit; inverter rating `inverter_kva_per_kwp` × kWp (1.1 kVA per
  kWp by default); `power_factor` per unit (1 by default; below 1 the inverter absorbs reactive
  power within its rating).
- **Default size.** Uniform on [0.5, 10) kWp: 10th percentile 1.45 kW, median 5.25 kW, 90th
  percentile 9.05 kW. It covers UK installed sizes at both ends. The measured 10th percentile is
  about 1.5 kW in the PV size histogram of Electricity North West's Low Voltage Network Solutions
  project (2014, from UK statistics, none above 4 kW). The measured 90th percentile is 6.3 to
  8.9 kW in DESNZ's solar photovoltaics deployment table (ET 6.3, to September 2026, installations
  below 50 kW: 64.9 % below 4 kW, 30.7 % from 4 to 10 kW, 4.4 % from 10 to 50 kW), 8.9 with
  sizes uniform within the 4–10 kW band and 6.3 with a truncated exponential matching that band's
  mean (5.33 kW). The default covers the range; it does not match today's mean (domestic stock
  4.04 kW in the same table, the default's 5.25 kW). No source found ties a unit's size to its
  customer's consumption, so the size is drawn independently of the load. There is no export
  limit: a unit injects up to its inverter rating, also above 3.68 kW per phase, the limit of the
  UK's EREC G98 (larger units need an EREC G99 application).
- **Reactive limits.** `reactive_fraction` and `reactive_threshold`, per unit, bound the reactive
  power the OPF may dispatch ([OPF labels](opf.md#the-problem)) and, with `reactive_mode:
  uniform`, the reactive power drawn for the power flow ([Scenarios](scenarios.md#inverter)).
- **Trip thresholds.** With `der.pv.trip`, one over- and one under-voltage threshold per variant
  for all its units ([Scenarios](scenarios.md#pv-voltage-trip)).

The output of each unit is drawn per scenario ([Scenarios](scenarios.md#pv-output)).

## Storage

- **Placement.** The share (`der.storage.share`, 0 by default: no storage) is drawn once per
  variant; each customer with PV then gets a storage unit when its own uniform draw is below it.
  As for PV, placement is monotone in the share, with the same rating at every share.
- **Unit.** An OpenDSS generator `Generator.bess_<load>` on its customer's nodes, connected as its
  PV unit, constant P within the load voltage window, with a signed set-point per scenario
  ([Scenarios](scenarios.md#storage-set-points)). Not an OpenDSS `Storage` element: that element
  idles itself silently when its stored energy reaches a limit, which a snapshot cannot track.
- **Rating.** By default (`kw` null) from the peak power of the customer's PV unit, by the rule for
  customer batteries of NREL's SMART-DS, a synthetic dataset of US distribution networks
  ([documentation](https://github.com/openEDI/documentation/blob/main/SMART-DS/Readme.md),
  Appendix 1): below 4 kWp 4 kW, from 4 to 10 kWp 8 kW, from 10 to 150 kWp 25 kW, from 150 kWp
  100 kW. The source gives the bands of installed PV capacity (kW) as `<4`, `4-10`, `10-150` and
  `>150`; that each lower bound belongs to the band above it is our reading. With the default PV
  sizes (0.5–10 kWp) a unit is 4 or 8 kW; a 0.5 kWp unit gets 4 kW, as the table gives. SMART-DS
  sizes the stored energy at twice the rating (kWh = 2 × kW); a snapshot has no state of charge,
  so it is not used. A value spec for `kw` draws the rating per unit and
  variant instead, e.g. `{distribution: uniform, low: 3.0, high: 5.0}`. The rating is stored as
  the unit's `s_rated_va`.

## Dispatchable generators

The DG case study of Geth, Claeys and Deconinck ("Optimal power flow in four-wire distribution
networks: formulation and benchmarking", PSCC 2022, §IV-B): "a single-phase DG at every 4th
load", every DG with the same capacity `P^max`, "sized such that [...] the DGs can congest the
network", with `0 ≤ p ≤ P^max` and `0 ≤ q ≤ P^max` in the OPF. `der.dg.enabled` (off by default)
places them in every variant of every network. What the paper does not fix is ours:

- **Sites.** The 4th, 8th, 12th, ... enabled load in name order (a string sort: `h1`, `h10`, `h2`,
  ...), the order of the customers everywhere in this package; the paper gives no order and no
  start. A unit takes its load's phases, so it is single-phase where the load is.
- **Unit.** An OpenDSS generator `Generator.dg_<load>` on its customer's nodes (after any phase
  move), connected as the load, constant P within the load voltage window, set per scenario
  ([Scenarios](scenarios.md#dispatchable-generators)).
- **Capacity.** One `P^max` per network, computed once per dataset: the smallest equal capacity at
  which the units congest the unperturbed network, at its nominal loads, without PV and storage,
  every unit at `p = P^max`, `q = 0`, controls off (the taps as compiled), solved in OpenDSS.
  *Congest*: a bounded voltage of the OPF ([OPF labels](opf.md#the-problem): phase to neutral,
  `networks.voltage_limits`) reaches the upper bound, a coil of a transformer reaches its share
  of the rating, or a conductor of a line or switch with a declared ampacity reaches it (the
  OPF's branch limits), counting only transformers, lines and switches below their rating
  without DG. A scan of `P = s · 2^k`, `k = 0 … 6` (`s`: the customers' total nominal apparent
  power per unit) brackets the first point at a limit, and a bisection narrows it to 0.1 % of
  `P`; the scan is needed because a branch's flow first falls, then rises with `P`. A step that jumps over
  the limit to a point where the power flow diverges is bisected in turn, so a limit before the
  divergence is still found. Each solve starts from the previous solution, except after a
  divergence: a diverged state can keep a point that converges from a fresh start from
  converging, so the next solve starts as in a new context (OpenDSS `Set Mode=Snap`). On EDP
  urban, one of whose transformers is above its rating without DG and is ignored
  ([Networks](networks.md#known-differences-and-exclusions)), the scan converges at 1.3 and 2.5 kW
  per unit below every bound and diverges at 5.0 kW; the bisection finds the voltage bound at
  2.94 kW per unit, close to where the power flow stops converging (it diverges from 3.15 kW).
- **Record.** `manifest.json` (`networks[].dg`): `status`, `n_units`, `p_max_w` (W), `binding`
  (`voltage`, or the name of the transformer, line or switch) and `ignored` (transformers, lines
  and switches above their rating without DG); the dataset card lists them, and
  `variants/variants.perturbation` holds `dg_kw` per load.
  A network without a capacity gets no DG, with its status: `no_site` (fewer than 4 loads),
  `voltage_at_bound` (a voltage at or above the upper bound without DG), `no_binding_limit`
  (nothing reached at the largest `P` of the scan), `not_converged` (the power flow diverges
  before a limit is reached) or `off_setpoint`.

## Source impedance

The catalog's sources are Thevenin equivalents of the upstream grid, some of them almost ideal (the
CSIRO feeders: `ISC3 = ISC1 = 100000` A at 0.416 kV), so voltage drop and PV voltage rise are
measured from a fixed, often stiff, point. `variants.admittance.source_impedance_scale` (fixed at 1
by default: nothing drawn, no edit) draws a factor `s` per variant from its own stream and gives
the Vsource `s` times its compiled `Z1`, `Z2` and `Z0` (Ω, read from the engine at full precision):
its admittance, `variants/source_yprim`, is the compiled one divided by `s`, and its short-circuit
power too. It applies to every network: no element, node or base is added, and the slack, the
source unbalance ([Scenarios](scenarios.md#source-voltage)) and the OPF act on it as on any
source. Above 1 the upstream grid is weaker, below 1 stiffer; the factor is recorded as
`source_impedance_scale` in `variants/variants.perturbation`. No source gives a distribution for
it: choose one for coverage, e.g. `{distribution: log_uniform, low: 0.5, high: 20}`.

## Checks and failures

1. **The edits are read back.** A variant is the network compiled with its catalog recipe plus an
   OpenDSS edit script. After compiling it, every line's Yprim must match the drawn perturbation
   within 1e-12 (relative), as must the source admittance against the compiled one divided by
   the drawn factor, and the earthing resistances, load connections, PV and storage units and
   dispatchable generators must be exactly as drawn. A mismatch is a bug: the variant's units fail with `VariantError`; it is never
   redrawn.
2. **The base case must hold.** With its nominal loads and no DER output, the variant must converge
   (C1) and pass the Kirchhoff residual check (C2) ([conformance suite](networks.md#conformance-suite)).
   If not, the whole variant is drawn again from fresh random streams: three attempts in all. The
   accepted attempt is recorded (`attempt` in `variants/variants.perturbation`). After three
   failures every unit of the variant is `failed` in `manifest.json` with
   `variant failed: attempt 0: …; attempt 1: …; attempt 2: …`, and the variant has no scenarios.

## Seeds

Variant `k` depends only on `settings.seed`, the network's id and `k`: not on the other networks
of the dataset, on `n_variants` or on the order of the work. Each perturbation draws from its own
random stream, so changing one key does not change what the others draw (unless the base-case
check then rejects an attempt). Details: [seeds and reproducibility](scenarios.md#seeds-and-reproducibility).
