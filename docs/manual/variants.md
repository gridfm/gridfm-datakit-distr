# Variants

A *variant* is a perturbed copy of a catalog network: its parameters, the phases of some customers
and its rooftop PV, wind and storage units are drawn once, then many [scenarios](scenarios.md) are solved on it.
Variant `k` of network `n` is stored as `n/v{k:04d}` with what was drawn
([Outputs §4](outputs.md#4-variant-level)). Keys: [`variants`](config.md#variants),
[`pv`](config.md#pv), [`wind`](config.md#wind), [`storage`](config.md#storage),
[`dg`](config.md#dg), [`loads.zip`](config.md#loads).

**Defaults.** 4 variants per network, each with every line length scaled by its own factor
uniform in 0.9–1.1, 20 % of the movable single-phase customers moved to another phase, and PV at a
share of the customers drawn uniformly in 0–0.8; no wind, no storage, no dispatchable generators, every
load at constant power (no ZIP) and the source impedance as compiled. No feeder-wide length factor is drawn and no earth electrode is
added; earthing resistances and neutral impedances stay as in the source, and so does the
topology. The source network itself is never a variant; this gives one variant equal to it:

```yaml
variants:
  n_variants: 1
  line_length_scale: 1.0
  phase_reallocation_fraction: 0
pv: {penetration: 0}
```

## Perturbations

Every value is drawn independently per element (a value spec gives its distribution; a number
fixes it).

| Perturbation | Key | Elements | What changes |
|---|---|---|---|
| Feeder length | `variants.feeder_length_scale` | every enabled line that is not a switch | the length × one factor `f` per variant, times the line's own `a`: [below](#feeder-length) |
| Line length | `variants.line_length_scale` | every enabled line that is not a switch | the length × a factor `a`: series impedance and shunt admittance scale by exactly `a` (`f · a` with a feeder factor) |
| Neutral impedance | `variants.neutral_impedance_scale` | lines with neutral conductors (models with an explicit neutral) | the neutral self impedances × `β`, the phase-neutral mutual impedances × `√β`, so the line stays passive for any `β > 0`; capacitances unchanged |
| Source impedance | `variants.source_impedance_scale` | the voltage source (every network) | its `Z1`, `Z2`, `Z0` × a factor `s`, one per variant: its admittance and short-circuit power divided by exactly `s`, [below](#source-impedance) |
| Earthing resistance | `variants.grounding_resistance_ohm` | existing earth electrodes: wye transformer windings grounded through `Rneut ≥ 0`, grounding reactors (neutral to ground) | their resistance (Ω); `null` keeps the source's |
| Multiple earthing | `variants.neutral_earthing` | neutral nodes not yet earthed (models with an explicit neutral) | new earth electrodes at a share of them: [below](#multiple-neutral-earthing) |
| Phase reallocation | `variants.phase_reallocation_fraction` | enabled single-phase loads with one phase conductor, at a bus that has another phase | that fraction of them (rounded; 0: none), chosen uniformly, each moved to one of the other phases of its bus, chosen uniformly; its neutral connection is kept |
| Rooftop PV | `pv` | every enabled load (a *customer*) | PV units: [below](#rooftop-pv) |
| Wind | `wind` | every customer | wind units: [below](#wind-turbines) |
| Storage | `storage` | the customers with PV | storage units: [below](#storage) |
| Dispatchable generators | `dg` | every 4th customer | not drawn: the same units in every variant, [below](#dispatchable-generators) |
| ZIP loads | `loads.zip` | every customer | its voltage dependence: OpenDSS `model=8` with drawn ZIP weights, [below](#zip-loads) |
| Topology | `variants.topology` | open switches with both ends energised (ties), closed switches and lines on a loop | ties closed and switches opened in pairs, lines and switches opened, every node kept fed: [below](#topology) |

Not perturbed: switches' impedance (their state only with `variants.topology`), a grounding reactor that
bonds the neutral to a source's star point (CSIRO's `Reactor.grounding`, which carries the whole
return current), neutrals tied solidly to node 0 in a bus definition, phase-to-phase and
multi-phase loads. A perturbation without elements to act on does nothing, and in the catalog:

- neutral impedances exist only on four-wire lines: the CSIRO feeders and the EDP networks;
- earth electrodes exist only in the EDP networks (the wye windings of their LV transformers,
  grounded through `Rneut`). The IEEE feeders have none, and the CSIRO feeders' only grounding
  element is the neutral's bond at the source bus: on both, `grounding_resistance_ohm` changes
  nothing;
- electrodes can be added on the CSIRO feeders (every neutral node but the source's, 906 of
  907 on `n01_f1`) and on the EDP networks' LV neutrals (535 of 557 on `industrial`: the
  others are earthed by their winding's `Rneut`); the IEEE feeders have no neutral node;
- IEEE 37, IEEE 8500 and EDP industrial have no movable single-phase loads.

## Feeder length

`variants.line_length_scale` draws one factor per line, independently. Along a path of `n`
segments of similar impedance the drop is set by the sum of their factors, whose relative
spread shrinks as `1/√n`: with the default (uniform on 0.9–1.1, standard deviation
`0.2/√12 = 0.058`) a path of 100 segments has a total impedance within about ±0.6 % (one
standard deviation) of the source's. Per-line factors perturb the shape of a feeder, not its
extent. `variants.feeder_length_scale` (fixed at 1 by default: nothing drawn, no edit) draws one
factor `f` per variant from its own stream; each line's length becomes `L · f · a`, with `a` its
own factor (1 when `line_length_scale` is fixed at 1), and its series impedance and shunt
admittance scale by exactly `f · a`, also with `neutral_impedance_scale`. The edit check holds
every line's Yprim to `f · a` times the source's within 1e-12. Every impedance along a radial
path scales by `f`, so the voltage drop and the neutral rise scale by about `f` at fixed load: on
`csiro_enwl/n21_f3` at nominal load, `f = 1.2` takes the largest phase-to-neutral drop from
3.37 % to 4.05 % and the largest neutral voltage from 3.22 V to 3.90 V. The factor is recorded
as `feeder_length_scale` in `variants/variants.perturbation`. No source gives a distribution
for it: choose one for coverage, e.g. `{distribution: uniform, low: 0.8, high: 1.25}`.

## Multiple neutral earthing

The catalog's four-wire feeders are earthed sparsely: the CSIRO feeders at the source alone (the
bond, `Reactor.grounding`, carries the whole return current), the EDP LV networks at their
transformers' star points. Real LV networks are often earthed at many more points: in protective
multiple earthing (PME, UK) the distributor adds electrodes along the main; in multiple earthed
neutral (MEN) systems each installation has its own electrode bonded to the neutral. Part of the
return current then flows through the earth, and the neutral voltage drops. A
`variants.neutral_earthing` section (null by default: none; `{}`: the defaults below) adds such
electrodes.

- **Eligible nodes.** Every neutral node (conductor `n`) not yet earthed: without an admittance to
  ground of at least 1e-3 S (`variants/nodes.is_grounded`: a grounding reactor, a winding's
  `Rneut`) and not at a bus where the source has its star point on node 0. The electrodes that
  `grounding_resistance_ohm` redraws are therefore never at an eligible node: both can be on.
  Networks without neutral nodes (the IEEE feeders) draw nothing.
- **Placement.** The share (`share`) is drawn once per variant; each eligible node then gets an
  electrode when its own uniform draw is below it. As for PV, placement is monotone in the share,
  with the same resistance at every share.
- **Electrode.** `New Reactor.pme_<bus>_<node> phases=1 bus1=<bus>.<node> bus2=<bus>.0 R=<r> X=0`:
  a resistance `r` from the neutral node to ground. It appears in the variant's elements; its node
  becomes grounded, with `r_ground_ohm` equal to `r` (plus any cable shunt at the node).
- **Default share.** Uniform on [0, 1): from the source's sparse earthing (near 0) to an
  electrode at every node (near 1), dense as in an MEN system. Our choice, for coverage: the
  share has no physical counterpart, since a node of these models is a joint of the cable, a
  customer's connection or both. For reference, the UK's ENA ER G12/4 limits the neutral's
  combined resistance to earth to 20 Ω and asks for the earth to be within 40 m of the
  customer's intake, as reported by the IET (Wiring Matters, March 2021); we have not checked the
  standard itself.
- **Default resistance.** Log-uniform on [1, 100) Ω, drawn per node: median 10 Ω, two decades.
  A rod of length `L` and radius `a` in soil of resistivity `ρ` has `R = ρ / (2πL) ·
  (ln(4L/a) - 1)` (Dwight, 1936); a 2.4 m rod of 8 mm radius gives `R = 0.40 ρ` (Ω, `ρ` in Ω m),
  4 to 400 Ω across soils of 10 to 1000 Ω m. The range is our choice: its lower end stands for
  several rods or bonded metalwork at a node, its upper end for one rod in 250 Ω m soil.
- **Record.** `neutral_earthing_share` and `neutral_earthing_ohm` (electrode → Ω) in
  `variants/variants.perturbation`.

On `csiro_enwl/n21_f3` at nominal load (measured): an electrode at every neutral node lowers the
largest neutral voltage from 3.22 V to 1.28 V at 10 Ω each and to 0.72 V at 1 Ω, and raises the
lowest phase-to-neutral voltage from 0.9663 to 0.9687 pu (10 Ω); at 10 Ω the electrodes carry
20 A to earth, against 83 A through the source's bond without them. The Kron view ignores the
electrodes, as it ignores the neutral; the positive-sequence export counts their losses
(`|V_n|² / r`) in the equivalent demand of their bus.

## Rooftop PV

- **Placement.** The penetration `ρ` (`pv.penetration`) is drawn once per variant; each customer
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
- **Latitude.** `pv.latitude`, drawn once per variant (stored as `pv_latitude_deg`), places the
  whole variant for the clear sky ([Scenarios](scenarios.md#clear-sky)).
- **Unit.** An OpenDSS generator `Generator.pv_<load>` on its customer's nodes (after any phase
  move), with the customer's phases, voltage and wye or delta connection; constant P and Q within
  the load voltage window ([`networks.load_vminpu`, `load_vmaxpu`](config.md#networks)).
- **Size and inverter.** `kwp` per unit; inverter rating `inverter_kva_per_kwp` × kWp (1.1 kVA per
  kWp by default); with `reactive.mode: power_factor` (default), `reactive.power_factor` per unit
  (1 by default; below 1 the inverter absorbs reactive power within its rating).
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
  power the OPF may dispatch ([OPF labels](opf.md#the-problem)) and, with `reactive.mode:
  uniform`, the reactive power drawn for the power flow ([Scenarios](scenarios.md#inverter)).
- **Trip thresholds.** With `pv.trip`, one over- and one under-voltage threshold per variant
  for all its units ([Scenarios](scenarios.md#pv-voltage-trip)).

The output of each unit is drawn per scenario ([Scenarios](scenarios.md#pv-output)).

## Wind turbines

Small wind turbines behind the meter, connected through an inverter. A `wind` section (null by
default: none) places them; `wind: {}` takes the defaults below.

- **Placement.** As PV's, from its own streams: the penetration `ρ` (`wind.penetration`, default
  uniform on [0, 0.3)) is drawn once per variant and each customer gets a unit when its own
  uniform draw is below `ρ`. Monotone in `ρ`, with the same size at every penetration. Wind and
  PV draw independently: a customer may have either, both or neither. `scenario_meta.der_penetration`
  stays the PV share.
- **Unit.** An OpenDSS generator `Generator.wind_<load>` on its customer's nodes (after any phase
  move), connected as the customer's PV unit would be, constant P and Q within the load voltage
  window. In the edit script and in every table, wind units follow the PV units.
- **Size and inverter.** `kw` per unit and variant (rated power); inverter rating
  `inverter_kva_per_kw` × kW (1.1 kVA per kW by default), at which the active power clips;
  `power_factor`, `reactive_fraction` and `reactive_threshold` per unit, with the meaning of PV's
  `reactive.mode: power_factor` and reactive limits. A small turbine's generator connects through
  a full converter, so its grid side is an inverter like PV's; the model carries nothing of the
  rotor.
- **Default size.** Uniform on [5, 50) kW. 50 kW is the upper limit of microgeneration in the UK
  (Energy Act 2004), the scope of MCS certification; IEC 61400-2 calls a turbine small up to a
  rotor swept area of 200 m², of the order of 50 kW at rated wind. The default is a coverage
  choice, not a fit to installed sizes: none was found. It is large for an LV customer — a 25 kW
  unit against a few kW of load — so on an LV feeder with PV as well the units can raise the
  voltages above the load window, where OpenDSS no longer holds them at their set-points
  (`pf_status` `off_setpoint`, [Scenarios](scenarios.md#power-flow-and-statuses)). Domestic
  turbines are 1–10 kW: set `kw` there for an LV study.
- **No trip.** `pv.trip` trips PV units only; wind units always stay connected.
- **Record.** `variants/variants.perturbation` holds `wind_penetration` and `wind_kw` per load,
  and `wind_power_factor`, `wind_reactive_fraction` and `wind_reactive_threshold` per load when
  drawn (absent when fixed); the read-back check confirms each unit on its customer's nodes.

The output of each unit is drawn per scenario ([Scenarios](scenarios.md#wind-output)).

## Storage

- **Placement.** The share (`storage.share`; `storage: null`, the default, places none) is drawn once per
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
  variant instead, e.g. `{distribution: uniform, low: 3.0, high: 5.0}`.
- **Inverter.** Rated `inverter_kva_per_kw` × kW (1.1 kVA per kW by default), stored as the
  unit's `s_rated_va`. With `reactive_control` (default) the OPF dispatches its reactive power,
  `|q| ≤ min(reactive_fraction · S, sqrt(S² − p²))` at its active set-point, `reactive_fraction`
  (0.44 by default) per unit as PV's; with `reactive_control: false` it stays at `q = 0`
  ([OPF labels](opf.md#the-problem)).

## Dispatchable generators

The DG case study of Geth, Claeys and Deconinck ("Optimal power flow in four-wire distribution
networks: formulation and benchmarking", PSCC 2022, §IV-B): "a single-phase DG at every 4th
load", every DG with the same capacity `P^max`, "sized such that [...] the DGs can congest the
network", with `0 ≤ p ≤ P^max` and `0 ≤ q ≤ P^max` in the OPF. A `dg` section (null by default: none)
places them in every variant of every network. What the paper does not fix is ours:

- **Sites.** The 4th, 8th, 12th, ... enabled load in name order (a string sort: `h1`, `h10`, `h2`,
  ...), the order of the customers everywhere in this package; the paper gives no order and no
  start. A unit takes its load's phases, so it is single-phase where the load is.
- **Unit.** An OpenDSS generator `Generator.dg_<load>` on its customer's nodes (after any phase
  move), connected as the load, constant P within the load voltage window, set per scenario
  ([Scenarios](scenarios.md#dispatchable-generators)).
- **Capacity.** One `P^max` per network, computed once per dataset without a power flow: the
  units together have `dg.capacity_scale` (default 1) times the customers' total nominal
  apparent power, split equally, `P^max = capacity_scale · Σ |S_nominal| / n_units`. Our choice:
  the paper's "can congest the network" names no number, and at 1 the units can together supply
  the nominal load. Whether they congest a given network depends on it; raise `capacity_scale`
  for more binding OPF limits.
- **Capability.** The paper's `0 ≤ q ≤ P^max` lets a unit deliver `√2 P^max` and absorb nothing.
  Ours is an inverter's: rated `S = inverter_kva_per_kw · P^max` (1.1 kVA per kW by default,
  stored as `s_rated_va`), the OPF dispatches `|q| ≤ reactive_fraction · S` (0.44 by default, per
  unit) within the circle `p² + q² ≤ S²`, both scaled by the availability `a`
  ([OPF labels](opf.md#the-problem)).
- **Record.** `manifest.json` (`networks[].dg`): `status`, `n_units` and `p_max_w` (W); the
  dataset card lists them, and `variants/variants.perturbation` holds `dg_kw` per load. A network
  with fewer than 4 loads gets no DG, with status `no_site`.

## ZIP loads

A `loads.zip` section (null by default: every load at constant power) makes each customer's power
depend on its voltage; `loads.zip: {}` takes the defaults below.

- **Model.** OpenDSS's ZIP load (`model=8`, `ZIPV`), per branch of the load (wye: each phase to
  the last conductor, its neutral or ground; delta: each phase to the next, two branches for a
  two-phase delta; [Outputs](outputs.md#scenariosloads)):

    `P = (P0/n) (z_p r² + i_p r + p_p)`, `Q = (Q0/n) (z_q r² + i_q r + p_q)`, `r = |V_branch| / V_0`

    with `P0 + jQ0` the scenario's setpoint (`scenarios/loads`), `n` the number of branches and
    `V_0` OpenDSS's rated voltage of the load: `kV`·1000/√3 for a wye of two or three phases,
    `kV`·1000 otherwise (delta, and every one-phase load: to neutral, to ground or between two
    phases). At `r = 1` the load draws its setpoint whatever its weights.
- **Checked against OpenDSS.** On wye loads on one phase to neutral and to ground, on two and
  three phases with and without a neutral conductor, delta loads on one and three phases, with
  pure Z, pure I, pure P and mixed weights at source voltages of 0.93, 1.0 and 1.08 pu, the
  power OpenDSS delivers equalled the formula to its solution tolerance (largest relative
  difference 5e-10). `tests/test_zip_loads.py` checks every connection of the catalog's loads,
  the 120 V and 240 V loads of a split-phase service included, at 1.04 pu to 1e-8. A two-phase
  delta load with mixed weights at 0.93 pu matched the formula on its two branches to 1.5e-12 kVA
  in three node orders and with its third conductor on ground.
- **Weights.** `z_p`, `i_p`, `z_q`, `i_q` are drawn per customer and variant, the active pair
  from the stream `load_zip_p`, the reactive pair from `load_zip_q` (one child stream per weight,
  so that fixing one does not shift the other); `p_p = 1 - z_p - i_p`, `p_q = 1 - z_q - i_q`.
  The config refuses specs whose largest draws sum above 1 (`p` would be negative). **Default:**
  each of the four uniform on [0, 0.5), so `p` lies in (0, 1]: a range that covers mostly
  constant-power to mostly voltage-dependent customers for training data. It is not fitted to
  measured load classes and no source is claimed for it; for a specific class set fixed weights
  (`z_p: 1, i_p: 0` is a constant impedance).
- **Voltage window.** Outside [`networks.load_vminpu`, `load_vmaxpu`] (0.6, 1.5 pu) OpenDSS draws
  a ZIP load as a constant impedance, as any load. The set-point check compares each ZIP load's
  delivered power with its ZIP power at its own voltages (relative tolerance 1e-6), so a scenario
  that leaves the window is `off_setpoint` ([Scenarios](scenarios.md#power-flow-and-statuses));
  a pure-Z load draws the same either way and passes.
- **Record.** `variants/variants.perturbation` holds `load_zip` (per load: `[z_p, i_p, p_p, z_q,
  i_q, p_q]`) only when `loads.zip` is set; `variants/elements` stores each load's weights and
  `V_0` ([Outputs](outputs.md#variantselementspart-parquet)). The edit
  `Edit Load.<name> model=8 zipv=[…]` follows the phase moves in the edit script; the load
  normalisation runs before the script, so it does not undo it. The read-back check compares the
  weights extracted from OpenDSS with the drawn ones, exactly.

## Source impedance

The catalog's sources are Thevenin equivalents of the upstream grid, some of them almost ideal (the
CSIRO feeders: `ISC3 = ISC1 = 100000` A at 0.416 kV), so voltage drop and PV voltage rise are
measured from a fixed, often stiff, point. `variants.source_impedance_scale` (fixed at 1
by default: nothing drawn, no edit) draws a factor `s` per variant from its own stream and gives
the Vsource `s` times its compiled `Z1`, `Z2` and `Z0` (Ω, read from the engine at full precision):
its admittance (`variants/variants.source_yprim_*`) is the compiled one divided by `s`, and its short-circuit
power too. It applies to every network: no element, node or base is added, and the slack, the
source unbalance ([Scenarios](scenarios.md#source-voltage)) and the OPF act on it as on any
source. Above 1 the upstream grid is weaker, below 1 stiffer; the factor is recorded as
`source_impedance_scale` in `variants/variants.perturbation`. No source gives a distribution for
it: choose one for coverage, e.g. `{distribution: log_uniform, low: 0.5, high: 20}`.

## Topology

`variants.topology` (null by default: the source's topology) switches the network's own switches
and lines, per variant; `topology: {}` makes one tie-switch swap per variant. A variant's topology
differs from the source's but the source still energises exactly the same nodes.

- **Swaps** (`switch_reconfigurations`, default 1 when the section is set). A *tie* is an open
  switch (no coupling between its terminals: OpenDSS `Open`, not `enabled=false`) between two buses
  whose every node is energised. Closing it forms a loop; a closed switch on that loop (in its
  block, the biconnected component of the bus graph: two branches share a block when a loop passes
  through both) is opened. On a radial network the result is radial again. Each swap draws a
  uniform permutation of the ties and, for each in turn, a uniform permutation of the closed
  switches on its loop; the first pair that keeps every node fed is taken: the tie is uniform over
  the ties with such a switch, the switch uniform over those of its loop.
- **Outages** (`n_minus_1_outages`, default 0), after the swaps. A closed line or switch on a loop
  (not a bridge of the bus graph) is opened, drawn the same way among those whose opening keeps
  every node fed: an N-1 outage that islands no bus and no customer.
- Fed is not within voltage limits: a swap or outage may leave the variant without an OPF label
  (below).
- **Fed** is per conductor: a line, switch, series reactor or capacitor joins each conductor's two
  ends, a transformer all its nodes, a shunt nothing, from the nodes of the source buses. A
  three-phase line in parallel with a single-phase one lies on a loop of the bus graph, yet
  opening it leaves two phases unfed: it is never drawn.
- Each swap and outage acts on the topology the previous ones left, and an element changes state
  at most once per variant. Where the network offers fewer than asked, fewer are made, none on a
  radial network without ties. Two streams: `topology_switch`, `topology_outage`.
- **Edits**, after every other edit: `Close <e> term=1` and `Close <e> term=2` for a tie (it may
  be open at either end), `Open <e> term=1` for an opened element. An opened line keeps its shunt
  admittance at its closed end, and its other perturbations (its length is still drawn).
- **Record.** `variants/variants.perturbation` holds `"topology": {"closed": [...], "opened":
  [...]}` (names in order) when something was switched; `elements` and `yprim` hold the switched
  state. The schema is unchanged.

In the catalog: no network has a tie switch. IEEE 123's normally open switches Sw7 and Sw8 end at
the dangling buses `300_OPEN` and `94_OPEN`, its eight switches are closed and it is radial: a
no-op there. A [custom](networks.md#custom-networks) copy tying Sw7 to bus 300 and Sw8 to bus 94
(`extra_commands: [Edit Line.Sw7 bus2=300, Edit Line.Sw8 bus2=94.1, Open Line.Sw7 term=1, Open
Line.Sw8 term=1]`) passes the conformance suite and swaps Sw7 with one of Sw2–Sw5; Sw8, a
single-phase tie, cannot replace the three-phase Sw4 on its loop
(`integrationtests/test_topology_catalog.py`). Opening Sw3 or Sw5 keeps its nodes at 0.96 pu or
more; opening Sw2 or Sw4 feeds their section from bus 300 through Sw7, its nodes fall to 0.80–0.92
pu and the OPF finds no feasible point (seeds 1–5, two variants of two scenarios each). Lines on loops for outages: IEEE 37's phase-b
jumper of its open-delta regulators, one mesh of four lines in EDP rural, 183 lines in EDP
industrial. IEEE 8500's loops are the per-phase feeds of its capacitor banks, never opened (each
leaves a phase fed through the capacitor only).

## Checks and failures

1. **The edits are read back.** A variant is the network compiled with its catalog recipe plus an
   OpenDSS edit script. After compiling it, every line's Yprim must match the drawn perturbation
   within 1e-12 (relative), as must the source admittance against the compiled one divided by
   the drawn factor and each added electrode's Yprim against its drawn resistance (from its
   neutral node to ground), and the earthing resistances, load connections, ZIP weights, PV and
   storage units and dispatchable generators must be exactly as drawn; a switched element must be in its drawn
   state (a line the topology opens is read back instead of its Yprim), and every node the base
   case feeds must still be fed. A mismatch is a bug: the variant's units fail with `VariantError`; it is never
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
