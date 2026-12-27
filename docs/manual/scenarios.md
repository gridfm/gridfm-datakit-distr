# Scenarios

A *scenario* is one operating point of a [variant](variants.md): load setpoints, PV and wind
output, storage and dispatchable-generator set-points, source voltage and the state of regulators and
capacitors, solved in OpenDSS. Keys:
[`scenarios`](config.md#scenarios), [`loads`](config.md#loads), [`pv`](config.md#pv),
[`wind`](config.md#wind), [`storage`](config.md#storage), [`dg`](config.md#dg),
[`scenarios.controls`](config.md#scenarioscontrols), [`opf`](config.md#opf).

Each scenario, in order:

1. draws its loads, PV and wind output, storage and DG set-points, source voltage and source unbalance;
2. sets them in OpenDSS;
3. resets the controls to the variant's compiled state, then settles and freezes them, or keeps
   them ([controls](#controls));
4. solves the power flow with the controls frozen (`ControlMode=OFF`); with volt-var, volt-watt
   or a PV trip, steps 2 to 4 repeat until the PV units hold
   ([Volt-var and volt-watt](#volt-var-and-volt-watt), [PV voltage trip](#pv-voltage-trip));
5. checks that every load and generator delivers its setpoint and, on a sample, the Kirchhoff
   residual;
6. stores its row in `scenarios/scenario_meta`, its setpoints and, if converged, its voltages.

## Loads

The customers are the enabled loads of the variant. `loads.provider` decides their
setpoints:

| Provider | Setpoints |
|---|---|
| `synthetic` (default) | `P = L · g · m · P_nominal`: `L` per variant (`variant_scale`, log-uniform on [1/2.64, 2.64], below), `g` per scenario (`global_scale`, uniform 0.1–1.2), `m` per customer, lognormal with mean 1 (`exp(σz − σ²/2)`, `σ = local_sigma` = 0.3), so the mean load is `L · E[g] · P_nominal`. `Q = P · tan(acos(pf))`, lagging, with `pf` drawn per customer (`power_factor`, uniform 0.9–0.99): the source's nominal Q is not used. No time of day. |
| `network_loadshapes` | the loads' own daily (else yearly) loadshapes, as OpenDSS reads them (in the EDP networks, the smart-meter files). A time is drawn uniformly over the profile window (the length of the shortest multi-point shape): one for all customers (`same_timestamp: true`, default, coincident demand) or one per customer (`false`). Without a Q curve, Q keeps the load's kvar/kW ratio. A customer with a one-point shape keeps that value, one without a shape its nominal value. |

**Default load scale.** The CSIRO feeders' nominal loads (about 0.9 kW per customer) behave like an
after-diversity design peak, not a typical demand: with `L = 1`, `g = 1` is the design peak. The
figures of this paragraph are for `g` alone (`L = 1`); the load level below spreads the networks
around them. The default
`global_scale`, uniform 0.1–1.2, is chosen to cover the states measured today and plausible heavier
ones, not to reproduce today's distribution. Against Electricity North West's measured substation
loads (open data, `lv_load_duration`, CC BY 4.0: a year of half-hourly load at each secondary
substation; per customer, on the about 6 200 substations with at least 20 customers): at the
lightest 5 % of substations a year's 10th percentile is about 0.14 of the nominal or less, which the
floor 0.1 covers; the ceiling 1.2 lies above a year's 90th percentile at 86 % of the substations and
leaves room for more electric heating and vehicles. The density is not matched to today: drawn
uniformly, a dataset holds more heavy states than a year measured now; narrow the range for today's
typical level. On every network the nominal loads stand for a peak, so `g = 1` means the same
thing everywhere: the IEEE test cases' published loads (the peak by OpenDSS's convention for base
kW; the files do not say), the European LV feeder's placeholders (55 kW, 0.96 of its profiles'
coincident peak over the day) and the EDP networks' coincident peak over their profile window
([Networks](networks.md#networks)).

**Load level per network.** `g` moves a network's demand in time against its own peak; it cannot
say that one network's customers consume more than another's. They do: the customers of one
feeder share building type, era and heating, so a network's level has a common part, and an
independent factor per customer (`m`) averages out over a feeder instead of producing it (with
`σ = 0.3`, about 8 % on a feeder of 14 customers). Measured, the peak load per customer varies
widely across networks: the 99th percentile of the 15-minute load per
housing unit of 24 residential LV feeders of FeederBW (Netze BW, Zenodo
10.5281/zenodo.17831177, CC BY 4.0) runs from 0.44 to 2.99 kW, and the 90th percentile of the
half-hourly load per customer at Electricity North West's substations from 0.43 to 2.10 kW (5–95 %
range), while at `L = 1` the middle half of the catalog's CSIRO feeders lies within 1.10–1.23 kW
on the FeederBW index. Each variant therefore draws a load level `L`
(`loads.variant_scale`) that multiplies every nominal load of the variant
and is recorded as `variant_scale` in `variants/variants.perturbation`. A variant stands for a network of
the same topology with other customers. The default, log-uniform on [1/k, k] with k = 2.64, has
median 1 (half the variants below their nominal level, half above) and mean
(k − 1/k) / (2 ln k) = 1.165, so the mean load is about 16 % above that of `L = 1`; summed over
the feeders of a substation, whose levels are drawn independently, the 90th percentile of the
load per customer rises by about a fifth (measured on the CSIRO networks without PV: median 0.98
against 0.80 kW). k is the widest of the measured ratios to the CSIRO feeders' median at `L = 1`:
0.38–2.58 (FeederBW) and 0.52–2.53 (Electricity North West), rounded to two decimals.
`variant_scale: 1` turns it off.

- The networks with catalog `load_level: false` keep `L = 1`; nothing is drawn for them
  ([Networks](networks.md#load-level)): the EDP networks, whose nominal load is the measured
  coincident peak, and the IEEE MV feeders (13, 34, 37, 123, 8500), whose loads are spot or
  aggregate loads over many substation areas while `L` is measured on LV feeders of one area
  each. A loadshape provider draws none either.
- `L` does not enter the variant's checks (the base case at the nominal loads) or the dispatchable
  generators' capacity: they stay as without it, so heavier networks meet the same DG as lighter
  ones.
- Why not a wider `g` instead: `g` drawn over a wider range gives every network the same spread of
  states around its own peak, so the networks stay alike, and it stretches `g`, time against the
  network's own peak, beyond 1.2 times that peak.

Only the EDP networks and the IEEE European LV feeder (`ieee_eulv`: one day at 1-minute steps)
carry loadshapes. `generate`, with or without `--dry-run`, refuses a loadshape provider on any
other network before any work (exit 2), naming the networks. No source dates its profiles:
`profile_time_s` counts seconds from the start of the profile. The keys of the synthetic loads
(`variant_scale`, `global_scale`, `local_sigma`, `power_factor`) may be set only with
`provider: synthetic`.

**Load model.** Every load draws constant P and Q (OpenDSS `model=1`, whatever its model in the
source) between `networks.load_vminpu` and `load_vmaxpu` (0.6 and 1.5 pu): OpenDSS's default window is
widened because outside it a load silently becomes a constant impedance (the scenario would then
be `off_setpoint`). With `loads.zip` each customer is a ZIP load instead (OpenDSS `model=8`, same
window): its setpoint `P0 + jQ0` is drawn as above, and it draws
`(P0/n)(z_p r² + i_p r + p_p) + j(Q0/n)(z_q r² + i_q r + p_q)` per branch at `r = |V_branch| / V_0`,
with weights drawn per variant ([Variants](variants.md#zip-loads)). The stored setpoints (and the
ZIP weights) therefore determine the voltages ([Outputs](outputs.md#scenariosloads)).

## PV output

For each PV unit ([Variants](variants.md#rooftop-pv)), per scenario, the available power is
`p_avail = kWp · (output per kWp) · a`, the output per kWp from a modelled clear sky at the
variant's latitude, the scenario's day of the year and hour, times a cloud factor.

**Against measured penetration.** The share of customers with PV
([`pv.penetration`](variants.md#rooftop-pv)) is drawn per variant uniform on [0, 0.8) by
default, median 0.40. Electricity North West's 14 374 distribution substations with 5 or more
customers have a median of 0.043 MCS-certified PV installations per customer (SP Electricity North
West open data, MCS installations per substation), a lower bound since MCS certifies only part of
the installations: the default's median is about 9 times it, and 32.5 % of its draws lie within
the substations' 5–95 % range (0.003–0.263). A default dataset therefore describes mostly networks
with far more PV than today's. Hence frequent reverse flow: at the default config the load
of most of the catalog's CSIRO networks, all feeders summed as at their substation, is negative at
its 10th percentile over scenarios,
against 0.7 % of the substations Electricity North West monitors (SP Electricity North West open
data, LV load duration curves).

### Clear sky

- available power `p_avail = kWp · clear_sky(h, n, φ) · (1 − 0.75 c^3.4) · a`;
- `clear_sky`, the clear-sky irradiance on the plane of the panels over 1000 W/m² (the STC
  irradiance at which a module gives its kWp), from textbook solar geometry (Duffie and Beckman,
  *Solar Engineering of Thermal Processes*, 4th ed., ch. 1–2): declination (Cooper 1969), hour
  angle `ω = 15° (h − 12)`, zenith angle `θ_z`, angle of incidence on the plane. The beam is
  `G_on · τ_b`, `τ_b = 0.7^(AM^0.678)` (Meinel and Meinel 1976, with the day's extraterrestrial
  irradiance `G_on` in place of Meinel's 1353 W/m²; `AM` the air mass of Kasten and Young 1989),
  the diffuse
  `G_on cos θ_z (0.271 − 0.294 τ_b)` on the horizontal (Liu and Jordan 1960), transposed to the
  plane with Liu and Jordan's isotropic sky and a ground reflectance of 0.2. Zero when the sun is
  below the horizon; no beam when it is behind the plane (diffuse light only);
- every plane faces the equator at a tilt of 30°, the tilt Killinger et al. (ISES Solar World
  Congress 2017) assume for a rooftop system without metadata; their later survey of about
  2.8 million systems (Solar Energy 173, 2018) reports national mean tilts of 16–36° (from its
  abstract);
- `φ`, the latitude (`pv.latitude`), drawn per variant (stored as `pv_latitude_deg` in
  `variants/variants.perturbation`): uniform on 25–55° N by default, from southern Florida (the
  IEEE feeders are in the United States, place unknown) through Portugal (EDP, 38–42° N) to
  Cumbria (the ENWL feeders of the CSIRO collection are in Electricity North West's area, about
  53.5° N). One location for a whole variant;
- `n`, the day of the year, uniform on 1–365 per scenario: no load profile source is dated, so
  the day is independent of the loads;
- `h`, the time of day of the load profile when all customers share one time (the profile's start
  taken as midnight). Otherwise (`synthetic` loads, or `same_timestamp: false`) `h` is uniform
  over 24 h, independent of the loads: about half of such scenarios fall at night and have no PV
  output. `h` is used as solar time: longitude within the time zone, the equation of time and
  daylight saving are ignored (by the clock, solar noon falls at about 13:10 in Manchester and
  13:35 in Lisbon in summer);
- `c`, the cloud cover (`pv.cloudiness`, uniform 0–1), one per scenario for the
  whole network; `1 − 0.75 c^3.4` is the Kasten–Czeplak relation for global horizontal
  irradiance, applied here to the plane's irradiance (an approximation: clouds cut the beam more
  than the diffuse light);
- `a`, the unit's availability (`pv.availability`), drawn per unit and scenario
  independently: shading, or 0 for a unit out of service. The default 1 gives every unit of a
  variant the same share of its kWp in a scenario, so their outputs are proportional across
  scenarios; a distribution breaks that, e.g. `{distribution: choice, values: [0, 1], weights:
  [0.05, 0.95]}` puts one unit in twenty out of service.

At Manchester (53.48° N) the day lasts from 7.2 h in December to 16.8 h in June (sunrise to
sunset of the sun's centre, without refraction), and the clear sky at noon gives 0.42 kW per kWp
at the December solstice, 0.98 at the June one.

**Against measured weather.** PVGIS 5.3 hourly irradiance on a 30° equator-facing plane
(SARAH-3, 2005–2023, no horizon; UTC converted to solar time), compared, per month and solar
hour, with the range the model can give over every cloud cover and every day of the month:

| | inside the range (all hours) | of daylight hours | below | above |
|---|---|---|---|---|
| Manchester (53.48° N) | 88.8 % | 80.6 % | 8.1 % | 3.0 % |
| Manchester, equinox shape before 2.4.0 | 73.1 % | 51.6 % | 19.9 % | 7.0 % |
| Lisbon (38.72° N) | 92.2 % | 86.2 % | 2.3 % | 5.5 % |
| Lisbon, equinox shape before 2.4.0 | 87.1 % | 75.6 % | 7.3 % | 5.6 % |

The model misses in two ways. Overcast hours darker than a quarter of the clear sky (Manchester:
about one daytime hour in four with the sun well up; in the December noon hour 44 % of the hours
are below the model's least, 0.10 kW per kWp, one in twenty below 0.024): the Kasten–Czeplak
factor is a mean over each cloud amount and never falls below 0.25. Clear hours in clean air
brighter than the clear-sky model (by a median 28 W/m², at most about 190 W/m²; at Lisbon 40 % of
the hours from 11 to 13 h solar time): Meinel's beam describes one hazy atmosphere. Averaged over the year, with the default cloudiness the
model gives 0.19 kW per kWp over all hours and 0.63 kW in the solar noon hour at Manchester
(PVGIS: 0.12 and 0.39), 0.22 and 0.76 at Lisbon (PVGIS: 0.23 and 0.75).

### Inverter

The unit injects `p = min(p_avail, s_rated)` (an inverter smaller than its panels clips). The
power flow curtails only under volt-watt ([below](#volt-var-and-volt-watt)); otherwise curtailing
is the OPF's job ([OPF labels](opf.md)). Its reactive power follows `pv.reactive.mode`:

Every mode keeps `|q| ≤ q_lim = min(q_max, √(s_rated² − p²))`. `q_max` is the OPF's limit:
`reactive_fraction · s_rated`, and 0 when `p_avail < reactive_threshold · s_rated` (0.44 and 0.05
by default, IEEE 1547-2018 Category B; [OPF labels](opf.md#the-problem)), so the power flow and
the OPF share one reactive range and the power flow's operating point is one the OPF can take.

An inverter with zero availability is out of service and always has `p = q = q_max = 0`.
When `reactive_threshold` is zero, an inverter in service can supply reactive power even at
night or in still air. This rule applies to PV and wind units in both the power flow and the OPF.

- `power_factor` (default): `q = −min(p · tan(acos(pf)), q_lim)`, `pf` from `pv.reactive.power_factor`. At the default power factor 1,
  `q = 0`; below about 0.915 (`tan(acos(pf)) > 0.44`) the OPF's limit, not the power factor,
  sets `q` at high output, and just after sunrise or before sunset (below the threshold) `q = 0`.
- `uniform`: `q = u · q_lim`, with `u` drawn per unit and scenario, uniform on [−1, 1). Positive
  `q` is injected, negative absorbed. This is IEEE 1547-2018's constant reactive power mode, with
  its setpoint drawn per scenario within the limits the OPF applies.
- `volt_var`: `q` follows the unit's voltage on IEEE 1547-2018's volt-var curve, power factor 1
  ([below](#volt-var-and-volt-watt)).

Limit of `uniform`: `q` does not follow the voltage. An inverter in IEEE 1547-2018's volt-var
mode injects only below the zero point of its curve and absorbs only above it; the draw also
gives reactive power injected at high voltage, absorbed at low voltage, and inside a volt-var
deadband, states that `volt_var` never produces.

### Volt-var and volt-watt

`pv.reactive.mode: volt_var` and the `pv.volt_watt` section (null by default; `{}` for the
defaults) make each unit's output a function of its own voltage `v`, either alone or together.
The settings are fixed numbers, the same for every unit and network; nothing is drawn.

**Volt-var.** `q = clip(f(v) · q_max, −√(s_rated² − p²), √(s_rated² − p²))`, with `f` piecewise
linear: 1 at or below `v1_pu`, falling to 0 at `v2_pu`, 0 up to `v3_pu`, falling to −1 at
`v4_pu`, −1 above. Positive `q` is injected. `q_max` is the reactive limit above
(`reactive_fraction · s_rated`, 0 below `reactive_threshold`). The defaults, 0.92, 0.98, 1.02 and
1.08 pu with `q_max` 44 % of the rating, are IEEE 1547-2018's Category B curve with `VRef` at
nominal; `VRef` does not adapt.

**Volt-watt.** A ceiling on active power, `p = min(p_avail, s_rated, p_lim(v))` with
`p_lim(v) = s_rated · (1 − (1 − p_min_pu) · clip((v − v1_pu) / (v2_pu − v1_pu), 0, 1))`. The ceiling
is a share of the rating, as IEEE 1547-2018's curve is of rated power, not of the available
power: a unit producing half its rating is cut only once the ceiling falls below that, above 1.08
pu with the defaults (`v1_pu` 1.06 and `v2_pu` 1.10, IEEE 1547-2018's defaults; `p_min_pu` 0, the
ceiling reaching zero output; set it to an area's floor). `p_avail_w` keeps the available power,
so the curtailment of a unit is `min(p_avail_w, s_rated_va) − p_w`. With `power_factor` or
`uniform` reactive power, `q` is that mode's at the curtailed `p`.

**Active power priority.** `q` is clipped to the rating circle at the unit's `p`: volt-var never
curtails, as in the other modes and in the OPF's feasible set, and volt-watt's cut frees room on
the circle for volt-var. IEEE 1547-2018 asks for the opposite, reactive power priority (active
power must not constrain reactive power), which curtails `p` to deliver `q`. The two differ only
where the circle binds: at the default sizing (1.1 kVA per kWp, `q_max` 0.484 kWp) above `p` =
0.988 kWp. The clear sky on the tilted plane reaches 1.03 kWp at the default latitudes (1.06 at
any latitude), where this gives up to 20 % (38 %) of `q_max` and reactive priority would curtail
up to 4.1 % (6.7 %) of `p`; with a smaller `inverter_kva_per_kwp` the gap grows.

**What a unit measures.** The mean magnitude of the voltages across its own terminals, each per
unit of its nominal: phase to neutral on the four-wire feeders, phase to ground where the neutral
is the ground (Kron-reduced and MV feeders), phase to phase for a delta unit. A unit on several
phases responds to the average of its phase voltages, as IEEE 1547-2018 has multiphase units do.
The trip reads more pairs (phase to phase too) and acts on the extreme one: protection acts on
the worst phase, regulation on the average.

**The label: a fixed point.** The draw is the uncontrolled start, `p = min(p_avail, s_rated)` and
the mode's `q` (0 under volt-var). After each converged solve at its setpoints `x`, the curves
give `T(x)` at the solved voltages; while a unit is more than 1e-6 of its rating off its curves,
the setpoints move a damped step, `x ← (1 − ω) x + ω T(x)`, and the scenario is solved again from
the start of its controls, as a trip pass is. The label is the last solve: its stored `p_w` and
`q_var` are within 1e-6 of their rating from the curves at its stored voltages. `ω` starts at 1,
halves when the residual `T(x) − x` grows or turns against the last one (an oscillation, whose
norm can fall very slowly), and grows back by 1.25 (up to 1) otherwise. Damping is
needed: linearised, the loop gain is a curve's slope times the voltage's sensitivity to the
unit's power, and on an LV feeder, mostly resistive, volt-watt's gain is well above 1, where the
undamped iteration oscillates (it never settled on the four-wire test feeder of the tests at the
default curves); `ω` below `2 / (1 + gain)` contracts it. Each step is a convex combination of two
operating points within `p_avail`, `q_max` and the rating circle, so every pass is one too. A
scenario not settled after 500 steps is `not_converged`, its `pf_message` saying so.

**With a trip and with regulators.** A trip is decided on settled passes only: the units settle,
then those beyond a threshold trip, and the others settle again from where they were (the curves
act within seconds; the trip thresholds are the ones that hold for minutes). With regulators and
capacitors each pass settles them again at its setpoints, so the label is a state the controls
hold with the units on their curves; a tap that flips from pass to pass can keep the loop from
settling (`not_converged`).

**Checked without the engine.** `validate/closed_loop.py`: `closed_loop` solves the stored
scenario again from its stored setpoints, `droop_check(reader, scenario)` measures the stored
setpoints against their curves at the stored voltages and solves the controls again from the
uncontrolled start with the Z-bus iteration and the same damped loop.

**Measured.** Two CSIRO four-wire LV feeders, 2 variants of 100 scenarios each, `pv.penetration`
0.6, seed 21, the other keys at their defaults; `vmax` is the highest voltage a PV unit measures in
a scenario. On `csiro_enwl/n01_f1`, uncontrolled, `vmax` reaches 1.196 pu and is above 1.10 in
27.5 % of the scenarios; volt-var alone lowers it by 0.003 pu on average where it was above 1.06
(at most 0.030, raised in 30 of 127) and leaves 26.5 % above 1.10; with volt-watt it falls by
0.021 pu on average (at most 0.098), to at most 1.1003 pu (1.5 % above 1.10), curtailing 29 % of
the available power summed over the scenarios. On `csiro_enwl/n05_f2`: 1.136 pu and 8 % above
1.10 uncontrolled; volt-var alone changes nothing on average (−0.0002 pu, raised in 42 of 120:
the neutral shift below); with volt-watt at most 1.098 pu, none above 1.10, 20 % curtailed. Every
scenario converged. The stored labels solve again without the engine within 6e-8 pu
(`closed_loop`), sit within 1e-6 of their ratings from their curves, and the engine-free droop
solve finds them again within 6e-8 pu and 1.4e-6 of the ratings. In one variant of each feeder
the scenarios the curves act on took a median of 23 and 10 damped steps, at most 30 and 14
(steeper curves take more: up to 235 with both ramps over 0.005 pu); generation took 2 to 4 times
as long as uncontrolled.

**Limits.** A snapshot, not a dynamic study: no response times, ramp rates or hysteresis, and
the loop's path does not matter, only its fixed point (on a QSTS path the curves are settled at
every tick: [Local inverter behaviour](#local-inverter-behaviour)). One setting for the whole dataset (no
area-by-area settings, nothing drawn). On LV feeders reactive power moves the voltage little (R
much larger than X): volt-var absorbs at its limit with a small effect, volt-watt does most of the
work. On a four-wire feeder the reactive current of one phase shifts the neutral, so absorbing on
one phase can raise another phase's voltage. Volt-var, volt-watt and OPF labels exclude each
other (a config error): the OPF dispatches `p` and `q` itself.

### PV voltage trip

With a `pv.trip` section (null by default: no trip) the inverters disconnect on over- and under-voltage. Each variant
draws one over-voltage threshold `OV` and one under-voltage threshold `UV` (pu of the nominal
voltage), shared by all its units and recorded as `pv_trip` in `variants/variants.perturbation`:

`OV` from `ov_pu` and `UV` from `uv_pu`, drawn independently, each from its own stream. Either
is any value spec, a number fixing it (`ov_pu: 1.14`, `uv_pu: 0.80`), every `UV` value below
every `OV` value. The defaults are uniform over {1.10, 1.14} and {0.70, 0.80, 0.85, 0.88}, the
published settings below. The same specs apply to every network.

**What a unit reads.** The voltages across its own terminals, each per unit of its nominal: phase
to neutral where the unit connects to a neutral conductor (the four-wire feeders), phase to ground
where its neutral is the ground (Kron-reduced and MV feeders), phase to phase for a delta unit.
A wye unit on several phases also reads its phase-to-phase voltages, as EN 50549-1 (4.9.3)
measures every phase-to-phase and phase-to-neutral voltage; a unit trips when any of them is
above `OV` or below `UV`. The nominal is the phase node's nominal line-to-neutral voltage
(`variants/nodes.kv_nominal_ln`, else its base, as for the voltage limits), √3 times it between
two phases and 2 times it across the two halves of a split-phase service (240 V on IEEE 8500).

**The label.** A converged solve at its setpoints is checked: every unit beyond a threshold trips,
all at once, to `p = q = 0` (its available power `p_avail_w` kept). The scenario is then solved
again from the start, its controls settled from the variant's compiled state with the same tap
jitter ([Controls](#controls)), until no unit is added. A tripped unit stays out even if its
voltage comes back within the thresholds (latched): an inverter reconnects only after a delay,
which a snapshot does not have. The tripped set only grows, so the result does not depend on the
order of the units. The label is the power flow, at a state the controls hold, of the scenario
with the tripped units out; `scenarios/der.tripped` flags them and
`scenario_meta.n_pv_tripped` counts them. A trip is decided on power-flow solutions only: when a
pass does not converge or is off its setpoints the scenario ends with that status, and after a trip
`pf_message` says how many units tripped. Each pass is one more settling and label solve.

**A snapshot, not a protection study.** A power flow has no time, so the trip delays are not
represented: a unit beyond a threshold in a solved state is taken to have tripped. On a QSTS path
the same thresholds act with delays, a return and a ramp
([Local inverter behaviour](#local-inverter-behaviour)). The thresholds
are therefore the effective ones of a steady state: the lowest over-voltage setting, the
10-minute mean included (a voltage that holds is held for ten minutes), and the highest
under-voltage setting. The published settings the defaults are drawn over:

| Profile | `OV` | `UV` | Source (as read) |
|---|---|---|---|
| IEEE 1547-2018, Categories I and II | 1.10 | 0.70 | Tables 11 and 12, default OV1 and UV1 (via the NRECA and NERC guides) |
| IEEE 1547-2018, Category III | 1.10 | 0.88 | the same |
| GB, EREC G98 Issue 2 and G99 Issue 2 (2025) | 1.14 | 0.80 | G98 Table 2, G99 Table 10.1; per phase, phase to neutral (G99 10.6.8) |
| ES, RD 1699/2011 as amended by RD 647/2020 | 1.10 | 0.85 | art. 14.1.d) Table 1, OV1 (OV2 1.15) and UV; no 10-minute stage; the article names the voltage between phases |
| DE, VDE-AR-N 4105:2018 | 1.10 | 0.80 | 10-minute mean and U<, from two device certificates |
| IT, CEI 0-21:2022-03 | 1.10 | 0.85 | Table 13, 10-minute mean and U< stage 1 |
| BE, C10/11 ed. 2.4 | 1.10 | 0.70 | Table 9 (0.80 in Table 8, integrated protection up to 30 kVA) |

EN 50549-1:2019 sets only ranges (4.9.2: over-voltage down to 1.0 pu, under-voltage up to
1.0 pu), whose edges would trip at nominal voltage, so the union is taken over the published
settings, not over the ranges. The discrete uniform covers each published setting; it does not
follow how common each is. One pair per variant stands for one setting per network area, as a
grid code or an area operator gives; mixed settings within a feeder are not drawn. With volt-var or
volt-watt the units settle before a trip is decided ([above](#volt-var-and-volt-watt)). Trip and
OPF labels exclude each other (a config error): the OPF moves
the voltages a trip was decided on, and its default voltage limits (0.94 to 1.10 pu) lie within the
default thresholds, so its labels could not keep the units the power flow tripped.

## Wind output

For each wind unit ([Variants](variants.md#wind-turbines)), per scenario, the available power is
`p_avail = kW · cf · a`:

- `cf`, the capacity factor (`wind.capacity_factor`, uniform on [0, 1] by default): the output
  per unit of rated power, one per scenario for the whole network (stream `wind_output`). The
  units of a feeder are a few hundred metres apart and see the same wind; a fault, shelter or
  maintenance is the unit's own, in `a`;
- `a`, the unit's availability (`wind.availability`, 1 by default), drawn per unit and scenario
  (stream `wind_availability`), as PV's: 0 for a unit out of service, between 0 and 1 for a
  sheltered or derated one;
- no time of day: the draw does not depend on the profile's time, the cloud cover or the loads.
  Wind blows at night: a night scenario has PV at 0 and wind at `p_avail`.

The inverter is PV's in `reactive.mode: power_factor` ([Inverter](#inverter)):
`p = min(p_avail, s_rated)` and `q = −min(p · tan(acos(pf)), q_lim)`, with `q_lim` from the unit's
`reactive_fraction` and `reactive_threshold`, so the power flow and the OPF share one reactive
range. There is no `uniform` reactive mode and no voltage trip for wind. In `scenarios/der` the
rows have `der_type` `wind`, `p_avail_w` the available power, `s_rated_va` the inverter rating
and `tripped` null.

**Why a capacity factor, not a wind speed.** The alternative draws a wind speed `v` per scenario
and maps it through a power curve: 0 below the cut-in speed `v_ci`, `(v³ − v_ci³)/(v_r³ − v_ci³)`
between it and the rated speed `v_r`, 1 up to the cut-out speed, 0 above. That needs a
wind-speed distribution (a Weibull shape and scale), a hub height and three speeds per turbine
model, all site-specific, and what reaches the power flow and the OPF is one number per scenario,
`P(v)/P_r`. Drawing that number directly leaves one key, as PV's `cloudiness`, and loses no
generality for a feeder whose units share a power curve: any wind-speed distribution through any
power curve is a distribution of `cf` on [0, 1], which a `choice` spec tabulates (values the
curve's output at binned speeds, weights the bins' probabilities). What it does not represent:
different power curves within a network, and speeds that differ from unit to unit beyond the
factor `a`.

**The default.** Uniform on [0, 1] is a coverage choice: it spans calm to rated output evenly, so
the labels cover every level. It is not a site's distribution: in service, turbines spend most
hours well below rated output, and their yearly mean is below the default's 0.5. For a site,
tabulate its distribution as above; for example (illustrative values, not a measurement)
`{distribution: choice, values: [0, 0.1, 0.3, 0.6, 1], weights: [0.3, 0.3, 0.2, 0.1, 0.1]}`.

## Storage set-points

Each storage unit ([Variants](variants.md#storage)) is fixed at `p = setpoint · kW` per scenario,
with `setpoint` (`storage.setpoint`, uniform in −1 to 1 by default) drawn per
unit and scenario: positive discharging into the network, negative charging; `q = 0`. A snapshot
has no state of charge, so any set-point within the rating is admitted, at any hour; its active
power is fixed in the power flow and in the OPF, which dispatches its reactive power with
`storage.reactive_control` ([OPF labels](opf.md#the-problem)). In `scenarios/der` its
rows have `der_type` `bess` and `p_avail_w` equal to `p_w`. On a QSTS path the units have an energy
and follow a baseline instead ([Storage energy](#storage-energy)); `storage.setpoint` is not used.

## Dispatchable generators

Each dispatchable generator ([Variants](variants.md#dispatchable-generators)) is set in the power
flow to `p = setpoint · a · P^max`, with `setpoint` (`dg.setpoint`, uniform in 0
to 1 by default) drawn per unit and scenario, and `q = 0`. This operating point is an assumption:
the source of the DG setup gives only the OPF's bounds, in which the OPF then dispatches the units
([OPF labels](opf.md#the-problem)).

`a`, the unit's availability (`dg.availability`), is drawn per unit and
scenario: the unit has `a · P^max` available, in the power flow and as the OPF's bound of `p`, and
a capability circle of radius `a · s_rated_va` in the OPF. A unit with `a = 0` is out of service, at `p = q = 0` in both; between 0 and 1 it is derated.
The default 1 keeps every unit available in every scenario; a distribution takes units out, e.g.
`{distribution: choice, values: [0, 1], weights: [0.05, 0.95]}` puts one unit in twenty out of
service. No outage rate is assumed by default.

In `scenarios/der` the rows have `der_type` `dg`, `p_avail_w` equal to `a · P^max` and
`s_rated_va` equal to `dg.inverter_kva_per_kw · P^max`, the circle's radius at availability 1.

## Source voltage

`scenarios.source_voltage_pu`: the magnitude of the variant's voltage source, drawn per scenario
(uniform 0.98–1.05 pu), angle 0; with a negative sequence it is the magnitude of the positive one.

`scenarios.source_unbalance`: the negative-sequence ratio `u2` of the source's ideal voltage, drawn
per scenario (default 0: balanced, and nothing below applies). The angle of the negative sequence
relative to the positive one is uniform in [0, 2π) per scenario: no source prefers an angle, and
the standards treat `u2` as a ratio of magnitudes. The scenario's ideal source voltages are then
`E_s = source_v_pu · (E + u2 · exp(j θ) · N)`, `E` the source's voltages at 1 pu and `N` their
negative sequence ([Outputs §4](outputs.md#variantsvariantspart-parquet)). There is no zero
sequence: IEC TR 61000-3-13 defines no compatibility level for it, and the descriptions of EN 50160
we found (secondary sources) bound the negative sequence only.

`u2` is the ratio behind the source impedance, not at the source bus: there the drop of the source
current across the source impedance, itself unbalanced by single-phase loads, moves the ratio by up
to about 2e-4 on the stiff CSIRO sources and 5e-5 on IEEE 13 (at 0.5–2 % drawn; at no load the bus
has the drawn ratio); it grows with the source impedance
([`source_impedance_scale`](variants.md#source-impedance)). The stored `source_u2` and `source_u2_angle_rad` and the source tables give
the source exactly, as the power flow and the OPF see it.

For coverage of the background unbalance that real supply voltages carry from upstream, set
`source_unbalance: {distribution: uniform, low: 0, high: 0.02}`. EN 50160 bounds the 10-minute
negative-sequence ratio at 2 % for 95 % of a week, and the CIGRE/CIRED C4.103 survey found about
95 % of MV and LV sites below 2 % at their weekly 95th percentile; both figures come from secondary
sources (the standard's text was not available to us). The uniform distribution is a coverage
choice, not a measured one: no source gives the distribution of `u2` over time.

In OpenDSS the negative sequence is a current source (`Isource`, `sequence=neg`) at the voltage
source's nodes that injects `Y_s E_2`: with the voltage source it acts as one source `E_1 + E_2`
behind the source impedance, and it adds no node. The extracted model, its node and element tables
and the source columns of `variants/variants` are the same as with a balanced source; the Kron view
([Outputs §7.1](outputs.md#71-kron-view-viewskronpy-not-stored-in-the-dataset)) solves with the
same source.
It needs a three-phase voltage source: with a non-zero `source_unbalance`, every variant of a
network without one fails, with the reason in `manifest.json`. The positive-sequence view
([`export-posseq`](outputs.md#72-positive-sequence-export-export-posseq-not-stored-in-the-dataset)) keeps its source at `|V1|`, the positive sequence of the full
model's source-bus voltages, and so ignores the negative sequence by construction.

## Controls

`scenarios.controls.mode: static_settle` (default): with the scenario's setpoints applied, the
regulators and switched capacitors settle within one solve (`ControlMode=STATIC`). Then each regulated tap moves
by a uniform integer number of steps in `[−J, J]` (`J = tap_jitter_steps`, default 2), clipped to
its limits, and the controls settle again from there. A regulator does not move while its voltage
is inside its band, so where it stops depends on where it starts: the jitter varies the taps across
scenarios, and every state is one the controls hold. The state is then frozen and the label is the
power flow at that state (`ControlMode=OFF`). Capacitor steps are not jittered. `as_is`: taps and
capacitor steps as compiled. On a network without control elements nothing settles.

States are stored once per variant, by content (`states/`, `state_id`); a scenario records its
`state_id` and how it got there (`origin`: `static_settle`, `static_settle+jitter` when the jitter
led to another state, `as_is`, and the `+ramp` forms below).

**Load ramp.** Settling starts from the variant's initial taps, and OpenDSS moves a control only
after a converged solve. When the scenario's load cannot be carried at those taps, settling fails
twice (the second time with five times the iterations) and the scenario is reached by a load ramp:
every load and PV setpoint is raised from a tenth of its value to its value in ten steps with the
controls active, the taps carried from step to step; then the controls settle, jitter and freeze as
above (`origin` `static_settle+ramp` or `static_settle+ramp+jitter`). If the ramp fails too, the
scenario is `not_converged` and `pf_message` says how far the ramp got. A scenario that settles
directly never enters the ramp.

**Not a time series.** Each scenario's taps are settled from the compiled state, not carried over
from an earlier time. A real regulator keeps its tap while the voltage stays in its band, so its
position depends on how the load got there. Compared with a quasi-static time series over a week
of hourly household profiles on IEEE 13 and IEEE 34, the default (`J = 2`) visits every tap
position the time series visits, but with different frequencies, and the per node-phase voltage
quantiles (1 %, 50 %, 99 %) differ by one to two tap steps (0.006 to 0.012 pu). Every label is the
exact power flow at its state; the mix of states is not the one a feeder goes through over time.
Only networks with regulators are affected.

## Power flow and statuses

Every solve starts from the same point (`Set Mode=Snap`), with OpenDSS `Tolerance` =
`settings.validation_tolerance` (1e-10) and at most 200 iterations; a solve that does not converge
is retried once with 1000. Every scenario gets a row in `scenarios/scenario_meta`, whatever
happens:

| `pf_status` | Meaning | Voltages stored |
|---|---|---|
| `converged` | converged, and every load and generator delivers its setpoint within 1e-6 (relative); a ZIP load its ZIP power at its voltages | yes |
| `off_setpoint` | converged, but `n_off_setpoint` loads or generators do not deliver their setpoint (for instance a load outside its voltage window) | no |
| `not_converged` | no converged solution, or volt-var/volt-watt not settled; `pf_message` reports the load ramp if it was tried, or the loop | no |
| `error` | an exception; `pf_message` holds its type and message | no |

Setpoints (`scenarios/loads`, `scenarios/der`) are stored for every scenario whose draws were made;
with `pv.trip`, a tripped unit's are zero ([PV voltage trip](#pv-voltage-trip)); with volt-var or
volt-watt, the settled ones ([Volt-var and volt-watt](#volt-var-and-volt-watt)).
A sample of scenarios (`settings.residual_sample_rate`, 1 %, chosen by a hash of the scenario id)
gets the full Kirchhoff residual check of the stored solution; its value is recorded in
`residual_rel` and does not change `pf_status`.

**Kron view.** Not generated: the view with every neutral at 0 V is solved afterwards from the
stored tables, with the scenario's setpoints, source and network state
([Outputs §7.1](outputs.md#71-kron-view-viewskronpy-not-stored-in-the-dataset)).

## Chronological trajectories (QSTS)

With `scenarios.mode: qsts` ([config](config.md#scenarios-with-mode-qsts)) the scenarios of a
variant are not independent draws but the outputs of `R` chronological trajectories
(`trajectories.start_indices`), each `T` outputs long (`trajectories.steps`), read off the network's
own load shapes (`loads.provider: network_loadshapes`). `scripts/config/qsts_sample.yaml` runs two
trajectories of eight one-minute outputs on the IEEE European LV feeder.

Each trajectory, on its own:

1. starts from the variant's compiled control state with an empty control queue;
2. consumes `W` warm-up rows (`trajectories.warmup_steps`), which are never reported;
3. for each output, consumes `M = output_step_s / input_step_s` source rows (`M = 1` by default:
   one row per output), holding each row's inputs (loads, source voltage and unbalance, PV and wind
   set-points: [drivers](#qsts-drivers)) for the `d / h` control ticks of its interval
   (`trajectories.input_step_s`, `controls.step_s`), lets regulators and capacitors act at their
   own delays on that clock, and observes the state at the end of the last row; the energy
   delivered by the source and lost in the network over the `M` rows is stored with the
   observation (`energy_source_j`, `energy_losses_j`);
4. labels that state with a separate frozen power flow (controls held, `ControlMode=OFF`) checked
   against the live one, so a label never moves the live path; with an `opf` section, the same frozen
   state also gets its snapshot OPF ([OPF labels](opf.md#qsts-trajectories)).

Reporting every `M` rows (`output_step_s = M·d`) thins the reports, not the path: the inputs, the
control actions and the states are those of `M = 1`, observed at every `M`-th instant, and an
event between two reports (a load pulse, a tap that moves and returns) leaves the reported state
unchanged but shows in the interval's energies. The label is the state at the instant, never an
average over the interval.

A failed warm-up makes every output of the trajectory `unreachable`; a live step that diverges
keeps that output's inputs (`transition_status = diverged`) and makes the later ones `unreachable`
(null `source_v_pu`, no setpoint rows). Every planned output keeps its row, keys and times
([Outputs §6.1](outputs.md#61-qsts-trajectories)); `trajectories/paths` records each trajectory's
counts, first failed step and reason, and the dataset card summarises them per network.

### Control events and the event-driven clock

Every control action of the live path is a row of `trajectories/events`
([Outputs](outputs.md#trajectorieseventspart-parquet)): after each solved tick the taps of the
regulated transformers and the steps of the controlled capacitors are compared with the previous
tick's, and each device that moved gets its tick, previous and new value and the controls acting
on it, warm-up included. Several movements between two reports are all kept. An action
executes in the solve at the first tick at or after its due time; one whose condition clears
before then is cancelled and leaves no row. Two limits come from what the engine exposes: the
execution order of simultaneous actions (rows of one tick follow the state's order), and steps
taken within one solve, which only a zero delay (`TapDelay=0`) produces and which show as one net
difference.

By default the live path solves every tick of `controls.step_s` seconds. With
`controls.adaptive: true` it solves only the ticks at which something can happen: the first tick
of every input row, the end tick of every reported row, and the first tick at or after the due time
of each action in the engine's control queue. In between, the inputs are held and no device moves,
so every skipped tick would solve the same network and its controls would sample the same values;
the interval energies weigh each solved tick by the time to the next one. The result is that of
the fixed ticks: the same rows in `trajectories/events`, states and statuses, voltages within
1e-6 pu (measured: below 5e-12) and energies within 1e-6 relative (measured: 1.1e-8; after a device
moves, the fixed clock's next re-solves still refine the solution at the solver's tolerance).

An empty queue certifies an idle interval only for devices whose every timer goes through the
queue, so the event-driven clock is accepted only for the validated devices below and refused
before the first solve, naming the element, for any other enabled control; the fixed ticks
accept them all.

| Device | Fixed ticks | Event-driven clock | Validated on |
|---|---|---|---|
| No control element | yes | yes | IEEE European LV |
| `RegControl` (`Delay`, `TapDelay`, zero or fractional) | yes | yes | regulated lateral: threshold crossing, cancellation, reversal, simultaneous actions, zero and fractional delays, an action across an hour; IEEE 13 and IEEE 34 regulators (one week of hourly rows, 1 s ticks) |
| `RegControl` inverse-time or reversible | yes | refused | |
| `CapControl` type `voltage` or `kvar` (`Delay`, `DelayOff`, `DeadTime`) | yes | yes | switched capacitor: reversal, dead time, an action due exactly at an input boundary, simultaneous with a regulator |
| `CapControl` type `current`, `pf` or `time` | yes | refused | |
| Generated PV inverters' trip, return, volt-var and volt-watt (`pv.trip`, `pv.reactive`, `pv.volt_watt`; [below](#local-inverter-behaviour)) | yes | refused (config error) | over-voltage trip, return and ramp across warm-up, rows and parts; volt-var and volt-watt with a delayed regulator |
| Generated storage units' energy (`storage` with `scenarios.storage`; [below](#storage-energy)) | yes | refused (config error) | charge and discharge on 900, 300, 100 and 60 s ticks, a unit filled during the warm-up, resumed paths, with volt-var |
| A network's own inverter, switch and protection controls (`InvControl`, `SwtControl`, ...) | unsupported | unsupported | |

Validated cadences: ticks (`controls.step_s`) of 1 s and 10 s, input rows of 20 s, 60 s and
3600 s, `M` = 1 to 3 rows per output; any tick dividing `input_step_s` is accepted, since the
event-driven clock rounds each due time up to the same tick grid as the fixed clock.

### QSTS drivers

A trajectory's inputs change together and slowly. Every driver advances once per source row the
trajectory consumes, warm-up included, from streams keyed by the trajectory and the source row
([seeds](#seeds-and-reproducibility)): thinning the reports, `chunk_size`, the number of processes
and solver retries change no value.

| Driver | Config | Units | Correlation | Initial value | Streams | Bounds and clipping | Missing data |
|---|---|---|---|---|---|---|---|
| Meter demand | `loads` (`network_loadshapes`) | W, var | the measured series, all customers at the same row | the start row `a[r]` | none | none | refused at the window check (never wrapped or resampled: the interval must equal `input_step_s`); a missing reading is not filled, the live step fails there |
| Source voltage | `scenarios.source_voltage_pu` | pu | AR(1), `tau_s` | stationary draw at `a[r]` | `source_voltage` | `[lower, upper]`, `n_clipped_source_v` | none (synthetic) |
| Source unbalance | `scenarios.source_unbalance` | ratio; angle in rad | AR(1) ratio; the angle drifts by a zero-mean AR(1) (`angle_sigma_rad`, same `tau_s`) | stationary ratio; angle uniform on [0, 2π) | `source_unbalance`, `source_unbalance_drift`; path `source_unbalance_angle` | ratio in `[lower, upper]` ⊆ [0, 1], `n_clipped_source_u2`; angle wrapped | none |
| Irradiance | `scenarios.cloudiness`, `scenarios.solar_day_of_year` | cloud cover | AR(1) cover common to the feeder plus an AR(1) residual per unit (`residual_sigma`, `residual_tau_s`) | stationary | `cloudiness`, `cloudiness_residual`; path `pv_day`, `pv_availability`, `pv_q` | cover in `[lower, upper]` ⊆ [0, 1] per unit, `n_clipped_cloudiness` | none |
| Wind | `scenarios.wind_capacity_factor` (required with `wind`) | capacity factor | as irradiance | stationary | `wind_capacity_factor`, `wind_capacity_factor_residual`; path `wind_availability` | in `[lower, upper]` ⊆ [0, 1] per unit, `n_clipped_wind` | none |

A synthetic driver is a stationary Gaussian AR(1) sampled exactly on the input grid: with
`rho = exp(-d / tau_s)`, `x_i = mean + rho (x_{i-1} - mean) + sigma sqrt(1 - rho^2) z_i`, its value
`x_i` clipped to the bounds (the latent `x_i` itself is not clipped). A number is a constant
(`sigma = 0`): the defaults are a 1 pu balanced source and a clear sky, which reproduce the
trajectories of a fixed source without DER. PV output is the [clear sky](#pv-output) at the
variant's latitude and the profile time of day (the source's first row is solar midnight) on a
**synthetic** day of the year (`solar_day_of_year`, else drawn per trajectory), advanced when the
profile time crosses midnight, times `1 - 0.75 c^3.4` of each unit's cover `c`: exactly 0 below
the horizon. Each unit's availability (and, with `pv.reactive.mode: uniform`, its reactive draw)
is drawn once per trajectory. `trajectories/paths` records the synthetic day and the clipped
values per driver (a unit-row counts once). Dispatchable generators have no chronological
set-points yet and are refused with `scenarios.mode: qsts`; storage units carry their energy from
tick to tick ([below](#storage-energy)). `pv.trip`, volt-var and volt-watt act on the live path
with their own timing ([below](#local-inverter-behaviour)).

**Windows.** Every trajectory must lie inside its source: `max(start_indices) + W + M·T` rows at
most, at the source's own interval (`input_step_s`); a profile is never wrapped, and with meters of
different lengths the shortest one bounds the window (EDP industrial: 480 common hours, its
one-reading meters present at every step). `generate` and `--dry-run` refuse a window one row too
long before writing anything, naming the network and both ranges. No source is dated: give
`trajectories.calendar_origin` to record a known date in `trajectories/paths`; it is metadata
only, never a season or a weekday.

A trajectory is the unit of scheduling and of resume: its parts are written and recorded together,
and an interrupted trajectory is rerun from its start and warm-up, never continued from a stored
state (a state holds taps and capacitor positions, not the pending control actions). The same
config, seed and versions give the same values and keys whatever the number of processes,
`chunk_size` or interruptions. Trajectories reading overlapping source rows are correlated: split
them with the temporal splits ([Evaluation](evaluation.md#temporal-splits-qsts-datasets)).

### Local inverter behaviour

With `pv.trip`, volt-var (`pv.reactive.mode: volt_var`) or volt-watt (`pv.volt_watt`) the PV units
of a QSTS path act on their own voltages in time. The thresholds and curves are those of the
snapshot sections above; their timing and settling are `scenarios.inverter`
([config](config.md#scenariosinverter)). The defaults are a **synthetic setting** patterned on
IEEE 1547-2018's Category II defaults (over-voltage trip after 2 s, under-voltage after 10 s,
return once the voltage has stayed within 0.917 to 1.05 pu for 300 s, then a linear 300 s ramp of
active power); the implementation samples the voltage once per control tick and has one delay per
side, so no grid-code compliance is claimed.

**One tick in two phases.** Each control tick first finds the units' set-points without any
physical time passing: with volt-var or volt-watt, the damped fixed point of
[the snapshot's loop](#volt-var-and-volt-watt) (tolerance `inverter.tolerance` of the rating, at
most `inverter.max_iterations` steps, first and largest damping `inverter.relaxation`), over power
flows solved with `ControlMode=OFF`, which neither sample, queue, cancel nor execute a regulator or
capacitor action. Then the tick is solved once with `ControlMode=TIME` at those set-points:
regulators and capacitors sample and act on that solution, which is the tick's accepted state.
Last, each unit's protection reads that accepted solution and its timers advance once. However
many solves the curves take, no controller ticks twice in one instant. A tap that moves in the
TIME solve leaves the units off their curves by that tap's effect until the next tick, as the
units sample their voltage once per tick. If the curves do not settle within the cap, the path
fails at that tick (`not_converged`, the reason in `pf_message` and in `trajectories/paths`), as
for a diverged solve.

**What a unit reads.** Volt-var and volt-watt read the mean of the unit's terminal voltages; the
trip reads every terminal pair and, for a wye unit on several phases, every phase-to-phase pair,
each per unit of its nominal (phase to neutral on four-wire feeders, phase to ground where the
neutral is the ground, phase to phase for a delta unit, 2 × line-to-neutral across a split-phase
service), as in the [snapshot trip](#pv-voltage-trip). No filter: the accepted solution of the tick.

**Trip, return and ramp.** The solution of a tick stands for the `controls.step_s` seconds that end
at it, so a timer gains one tick for each accepted tick in its condition and restarts at 0 on the
first tick out of it. A unit trips once its highest voltage has been strictly above `pv.trip`'s
`ov_pu` for `inverter.ov_delay_s`, or its lowest strictly below `uv_pu` for `inverter.uv_delay_s`
(delays rounded up to whole ticks, at least one); a decision taken on the solution of a tick applies
from the next tick. A tripped unit injects nothing (`p = q = 0`, its available power kept). It
returns once every voltage it reads has stayed in `[reconnect_v_min_pu, reconnect_v_max_pu]` for
`reconnect_delay_s` without a break; `s` seconds after its return its active power is capped at
`min(1, s / ramp_s)` of its rating and its reactive power follows its mode at that power; it can
trip again while it ramps. The return band lies strictly inside the trip thresholds (checked
against every value `pv.trip` can draw): that is the only hysteresis, the curves have none. Each
status change (tripped, reconnecting, connected) is a row of
[`trajectories/events`](outputs.md#trajectorieseventspart-parquet) with its tick and cause.

**Command order.** The local loop is the one writer of the PV units' set-points on the live path:
the input frame gives their available power, then come the rating, volt-watt's ceiling, the return
ramp, the reactive mode at the resulting active power (active power priority, as in the snapshot),
then the protection (a tripped unit's command is 0). `scenarios/der` stores the applied
set-points and the frozen label is solved at them, so it reproduces the live state (within
1e-6 pu). Not modelled: response times of the curves, a central set-point overriding them, and a
network's own `InvControl`, which is refused.

**Restart.** The units' state belongs to the trajectory: an interrupted trajectory is rerun from
its warm-up, so a timer or a ramp running across a row, a part or an interruption gives the same
rows as an uninterrupted run, whatever `chunk_size` or the number of processes. The event-driven
clock (`controls.adaptive`) is refused with these controls: their timers do not pass through the
engine's control queue.

### Storage energy

With `storage` a QSTS path gives each generated storage unit (`Generator.bess_<load>`,
[Variants](variants.md#storage)) an energy, carried from tick to tick, and a baseline it follows;
`scenarios.storage` ([config](config.md#scenariosstorage)) is then required. A unit of power rating
`P` (kW, `storage.kw` or the SMART-DS rule) has the capacity `E_cap = energy_kwh_per_kw · P` kWh
(3.6e6 J per kWh), the usable range `[soc_min, soc_max] · E_cap`, the charge and discharge ratings
`charge_rating · P` and `discharge_rating · P` at its terminals, the efficiencies `eta_charge` and
`eta_discharge` (converter losses included, no standby loss or degradation), the inverter rating
`S = storage.inverter_kva_per_kw · P` and the reactive limit `Q_max = reactive_fraction · S`.
Capacity, efficiencies and the initial state have no default. Every path starts its warm-up with
each unit at `initial_soc · E_cap` (one value, or one per path).

**Baseline.** Per input row the policy requests an active power, positive discharging: `idle`
(none), `scripted` (`schedule`: one fraction of the rating per input row from the first warm-up
row, `warmup_steps + steps · M` values) or `load_following` (the unit's customer's demand minus its
PV unit's output as drawn: it discharges to cover a net import and charges from a surplus); it
requests no reactive power. Before each tick's solve, the request is clipped to what the unit can
hold for the tick of `h = controls.step_s` seconds from its energy `E`, active power first:

```text
P = P_dis - P_ch,  P_ch, P_dis >= 0, at most one positive
P_ch  <= min(P_ch_max,  (E_max - E) / (eta_c · h), S)
P_dis <= min(P_dis_max, (E - E_min) · eta_d / h,   S)
|Q|   <= min(Q_max, sqrt(S² - P²))
E_next = E + h · (eta_c · P_ch - P_dis / eta_d),   SoC = E / E_cap
```

and the delivered power is written to the unit. The energy advances exactly once per accepted
tick, once the power each unit injects, read back from the engine, matches its command (within
1e-6 of `max(|S|, 1 VA)`, the set-point check's rule; a unit off its command fails the path at that
tick): a retried solve reuses the same command, and a failed solve or the curves' inner solves
(volt-var, volt-watt) never move it. A full unit charges nothing, an empty one discharges nothing,
and a request that would cross a bound within the tick delivers the room left, landing on the bound.
With `strict` (scripted only), a schedule that any unit cannot follow exactly on any path is refused
before the first solve, naming the unit, path, row and bound; without it the request is clipped and
the bound recorded.

**Records.** `scenarios/der` holds each unit's delivered power at the observed tick (`der_type`
`bess`, `q_var` 0), at which the frozen label is solved. `trajectories/storage`
([Outputs](outputs.md#trajectoriesstoragepart-parquet)) has one row per unit for the warm-up and
for each reached output: the energy before and after the interval, the terminal energies charged
and discharged, the last tick's request, delivery and bounds, and the bounds that clipped any tick,
all float64, so the energy trace can be rebuilt from the delivered energies alone. With an `opf`
section each output's snapshot OPF holds the unit's active power at the delivered baseline and may
dispatch its reactive power within `min(Q_max, sqrt(S² − P²))`, on the label context only: the
trajectory and its energy are those of `opf: null` ([OPF labels](opf.md#qsts-trajectories)). The
event-driven clock is refused with storage, and a network's own OpenDSS `Storage` elements still
are on a QSTS path.

**Example** (`tests/test_qsts_storage.py`): a 2 kW, 10 kWh unit at 5 kWh with efficiencies 0.9,
an idle warm-up row, then 2 kW charging and 1.8 kW discharging for 900 s each, ends at 5.45 and
4.95 kWh (49.5 %) on 900, 300, 100 and 60 s ticks.

**Feedback (Python API).** `solve.feedback.FeedbackLoop` attaches a controller to a `QstsRunner`
(`tests/test_qsts_feedback.py`). The warm-up runs the baseline; after it, the controller decides
every `decision_step_s` from the last accepted tick (live voltages, reached control state, source
power, the units' energy and delivered power), or from a declared initial estimate of the
energies for its first decision. Each command carries its observation, issue, effective and expiry
times, `observation <= issue <= effective < expiry`, so a measurement never controls the tick that
produced it. A tick is governed by the latest command whose window holds its start; the units hold
an idle fallback when none does, and for a whole decision when the controller raises or returns an
invalid command, with the reason recorded. Commands pass through the unit's limits as above
(active power only: a reactive request is overridden and recorded). The loop records every command
with its outcome, every accepted tick of every unit (requested, feasible and delivered power,
energy before and after, overrides, fallback) and of the network (state, source power, losses,
PV), in float64 (`solve.feedback_records`). Attached from Python, these records stay in memory and
are not part of the generated dataset; the replay of a planned window, the loop's use inside
`generate` (`scenarios.plans.replay`), writes its storage ticks to `plans/executions`
([Outputs §6.2](outputs.md#62-planned-windows)).

## Seeds and reproducibility

There is no global random state. Every draw comes from a `numpy.random.SeedSequence` fixed by
`settings.seed`, the network's id (via its SHA-256), the variant index, the scenario index and the
quantity drawn (loads, PV, wind, source voltage and unbalance, tap jitter, …). Hence:

- a scenario depends only on the seed, its network's id and its indices: not on the other networks
  of the dataset, on the number of variants or scenarios, or on the order of the work. A dataset
  with more variants or scenarios and the same seed repeats the draws and solutions of a smaller
  one; between datasets with different network lists a network's data differ only in the network
  bits of `scenario_id` and in `config_hash`;
- each quantity has its own stream, named after it (`load_noise`, `pv_output`, `tap_jitter`, …)
  and keyed by the name's 32-bit BLAKE2b digest, the same in every process and on every platform:
  changing the spec of one (say the cloud cover) leaves the draws of the others unchanged.

**On one machine**, the same config, seed and library versions give the same tables value for value
whatever the number of processes, except the measured wall times (`t_solve_s`, `t_extract_s`,
and `opf_meta.t_solve_s`); `manifest.json` also differs in its execution settings and peak memory. **Across machines** with identical library versions, the power-flow voltages agree
within 1e-9 pu (measured between a desktop and a cluster node), not bit for bit; OPF labels:
[OPF reproducibility](opf.md#reproducibility).
