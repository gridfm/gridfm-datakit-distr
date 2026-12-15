# OPF labels

With an `opf` section ([`opf`](config.md#opf); null by default: no OPF), every scenario of a dataset also gets the solution of its optimal power flow (OPF): the dispatch of the PV units, wind units and dispatchable generators that minimises the cost of the power the source and these units deliver, within the voltage limits, the transformer ratings and the declared line ampacities. The power flow of every scenario is still solved and stored, with the uncontrolled dispatch: it sets the OPF's class and its fallback starting point. The OPF tables (`opf/`, [Outputs §8](outputs.md#8-opf)) come next to it.

## Enabling it

Install the `opf` extra (CasADi, which bundles Ipopt: [Installation](../installation.md#optional-extras)) and set in the config:

```yaml
opf:
  costs: {preset: economic}   # or {preset: sampled, ...}: the coefficients drawn
  time_limit_s: 300           # wall-clock limit of one solve
```

The config is refused when the extra is missing. Each scenario with something to dispatch then costs one Ipopt solve (0.2 to 1.5 s on a small CSIRO feeder) and one more OpenDSS power flow. With the OPF off, CasADi is never imported and the dataset has no `opf/` tables. The dataset card (`README.md`) counts the scenarios by OPF status.

## The problem

For one scenario, at the network state, loads and source voltage of its power flow:

- **Controllable:** the source and each PV unit. A PV unit injects `0 ≤ p ≤ p_avail` (its available power in the scenario) and reactive power within its inverter rating, `p² + q² ≤ s_rated²`, and within `|q| ≤ reactive_fraction · s_rated` (default 0.44, IEEE 1547-2018 Category B); no reactive power when its available power is below `reactive_threshold · s_rated` (default 0.05). Both are [`pv`](config.md#pv) value specs, drawn per variant and unit; the limit applied is stored per unit and scenario (`opf_der.q_max_var`). A unit on several phases delivers the same power on each. Each wind unit ([Variants](variants.md#wind-turbines), `wind`) is controlled as a PV unit: `0 ≤ p ≤ p_avail` ([Scenarios](scenarios.md#wind-output)), `p² + q² ≤ s_rated²` and `|q| ≤ q_max` from its own [`wind`](config.md#wind) `reactive_fraction` and `reactive_threshold`; with neither available power nor a reactive range it is fixed at `p = q = 0`, as a PV unit at night with the default reactive threshold. Wind's availability is independent of the time of day, so a night scenario may have the PV units fixed and the wind units dispatched. Each dispatchable generator ([Variants](variants.md#dispatchable-generators), `dg`) injects `0 ≤ p ≤ P^max` and `0 ≤ q ≤ P^max`, box bounds without a rating circle, as in the DG case study of Geth, Claeys and Deconinck (PSCC 2022), with `P^max` times the unit's availability in the scenario ([Scenarios](scenarios.md#dispatchable-generators), 1 by default): a unit out of service (availability 0) is fixed at `p = q = 0`. The bound is stored in `opf_der.q_max_var`.
- **Fixed:** the loads (constant power, or ZIP: **ZIP loads** below), the storage units at their set-points ([Scenarios](scenarios.md#storage-set-points); no reactive power), the source voltage (with its negative sequence when `scenarios.source_unbalance` draws one, [Scenarios](scenarios.md#source-voltage)), taps and capacitor steps. Storage is not a control here: in a single snapshot its stored energy has no value to trade against, so it becomes one only with time sequences of scenarios.
- **Constraints:** Kirchhoff's current law on the network admittance the dataset stores (`Y_state`, [Outputs §5](outputs.md#5-network-state-level): lines, switches, transformers at their taps, capacitors, reactors) with the source as an ideal voltage behind its impedance, its rows written as `E − V − Z_s I = 0` (the same equations, with coefficients of order 1 instead of the source's stiff admittance, which would turn the rounding of a power-flow solution into residuals far above the solver's tolerance); each closed switch (an OpenDSS line with `Switch=yes`, closed on every conductor, neither end at ground) in impedance form, as PowerModelsDistribution's IVR formulation writes a branch: a current per conductor and the row `V_a − V_b − Z_e I_e = 0`, `Z_e` the inverse of its series admittance, its shunt part staying in `Y_state` (the same equations: in a current-law row a switch's near-zero impedance, 1 µΩ on IEEE 123, 5.8e7 per unit of its power base, leaves a rounding floor of about 1e-8, and the solver, which scales such a row down, accepts residuals there far above its tolerance; any other switch stays in `Y_state`); a node tied to ground by an element of at most 1e-8 Ω (the near-zero reactor that grounds a CSIRO feeder's source neutral) is an ideal ground, as OpenDSS's node 0: its voltage is 0 and it has no current-law row, where the element's admittance would be as stiff; in a zone tied to ground only by line capacitance one row is the zone's net current over its common-mode self-admittance ([Scope](#scope)); loads, PV and wind units and dispatchable generators connected in wye or delta on one to three phases (a two-phase delta is open, [Outputs](outputs.md#scenariosloads)); each phase-to-neutral voltage magnitude (phase-to-ground at a bus without a neutral; phase-to-phase there instead in a zone without a ground reference, [Scope](#scope)), and the phase-to-phase voltage across each delta or split-phase unit, within [`networks.voltage_limits`](config.md#networksvoltage_limits); with `v_nev_max_v`, each neutral's voltage to ground at most that cap (**Neutral-to-earth cap** below); every coil of a transformer within its share of the rating (`variants/elements.rating_va`): `n |V_coil| |I_coil| ≤ rating`, `n` the phases of a winding. A coil of a wye winding runs from a phase conductor to the winding's neutral (node 0 when solidly grounded; the other end of a single-phase winding) and carries the phase conductor's current. A delta winding's coil currents are not seen at its terminals (a zero-sequence current may circulate in it): a transformer with a wye winding is held on that winding, which carries the same coil currents; a delta-delta transformer on its delta coils, their currents taken as `(I_k − I_k+1) / 3`, exact since no zero sequence circulates without a wye winding. The apparent power into a winding would only be a lower bound of the loading, its phases cancelling: behind a Dyn transformer, a single-phase load reaches its phase's share of the rating at a third of the rating. One rating per transformer, winding 1's; a third winding and each half of a split-phase secondary are held to it. Every conductor, phases and neutral, of every line or switch with a declared ampacity (`variants/elements.rating_a`) carries at most that current at both ends: `|I| ≤ rating_a`, `I` from the element's primitive admittance at the node voltages (through a closed switch its current `I_e` plus its shunt's current); a line without shunt admittance is held at one end, its ends carrying opposite currents. Lines and switches without a declared ampacity (OpenDSS would assume 400 A) are not bounded.
- **Objective:** `Σ (c2 p² + c1 p)` over the source, the PV units, the wind units and the dispatchable generators, `p` the active power each delivers. The coefficients are stored with every scenario (`opf_meta.source_c1`, `source_c2`, `opf_der.c1`, `c2`, with the source's power in `opf_meta.source_p_w`). Two cost presets (`opf.costs.preset`): `economic` gives the source `c1 = 1` per W and the PV and wind units 0, the minimum import, that is the largest use of the available PV and wind power net of losses, and each dispatchable generator `c1 = 0.1` per W, ten times less than the source as in the paper; `sampled` draws the coefficients per scenario from the other keys of [`opf.costs`](config.md#opfcosts) (by default the source at 1 per W, each PV unit and each wind unit uniform in 0 to 1 per W, each dispatchable generator 0.1 per W; the wind units' coefficients are drawn after all the others, so adding wind leaves the others' draws unchanged), so that the dispatch depends on the costs, as datakit's cost perturbation does for transmission. The source's power is signed: export to the upstream grid counts as negative import, so cheaper dispatchable generators raise their output until a limit is active and may export, as in the paper, where the upstream grid is "an unbounded generator [that] models the import/export". The costs are linear only: fuel-cost models (as PGLib's) would need an import price that no source gives for a distribution feeder.

**ZIP loads.** With [`loads.zip`](variants.md#zip-loads) each branch of a ZIP load (OpenDSS
`model=8`) is a fixed parameter `P0/n + j Q0/n` (its share of the scenario's setpoint) times the
voltage dependence, and its current-law row at the branch's current `I` and voltage
`V_b = V_i − V_j` reads

`Re(V_b conj(I)) = (P0/n)(z_p u² + i_p u + p_p)`, `Im(V_b conj(I)) = (Q0/n)(z_q u² + i_q u + p_q)`,
`u = |V_b| / V_0`,

with `V_0` OpenDSS's rated voltage of the load (`variants/elements.load_v_rated_v`); a
constant-power load keeps its row, so a dataset without ZIP solves the same NLP as before. The
rows are smooth wherever `V_b ≠ 0`; their Jacobian and Hessian are CasADi's exact derivatives,
checked against its automatic differentiation of the NLP at random points
(`tests/test_zip_loads.py`). The verification below then requires each ZIP load in OpenDSS to
deliver its ZIP power at the solved voltages; a load pushed outside [`load_vminpu`,
`load_vmaxpu`] becomes a constant impedance there and the label fails the check.

The problem is the unbalanced AC OPF in current-voltage form with an explicit neutral, written on the node voltages in rectangular coordinates, and solved with Ipopt (through CasADi) from a flat start, at a tolerance of 1e-9; when that start does not end `Solve_Succeeded`, the scenario is solved again from its power-flow solution, a feasible point when the scenario is of class `A`, unless the flat start ran out of time (`Maximum_WallTime_Exceeded`), which a second solve could repeat (`opf_meta.opf_start`). It is scaled to per unit on each node's base voltage and on a power base set by the network's loads (1 kVA on LV feeders, 100 kVA to 1 MVA on MV feeders). Ipopt returns local optima: no label claims global optimality.

**Voltage limits.** `vmin_pu` and `vmax_pu` are per unit of each bus's nominal line-to-neutral voltage (`variants/nodes.kv_nominal_ln`, else the base), as in the statistics. The catalog declares a nominal voltage where it differs from the base ([Networks](networks.md#how-a-network-is-prepared)): the CSIRO feeders and the European LV feeder are nominally 230 V phase-to-neutral on a 416 V base, so the defaults 0.94 and 1.10 (UK ESQCR) give the UK limits of 216.2 to 253.0 V. A phase-to-phase voltage is bounded at the same per-unit limits of its nominal voltage: √3 times the line-to-neutral one between two of the phases a, b, c, twice it between the two halves s1, s2 of a split-phase secondary.

**Neutral-to-earth cap.** [`networks.voltage_limits.v_nev_max_v`](config.md#networksvoltage_limits) (null by default: no cap, as OpenDSS and PowerModelsDistribution) bounds `|V_n| ≤ cap` (V) on every explicit neutral node except an ideal ground and the nodes of a `ground_by_convention` zone, whose voltage to ground is no label. It is a number of volts or a preset: `iec_touch_dry` 50 V and `iec_touch_wet` 25 V, the touch-voltage limits of IEC 60364-4-41, and `ieee1695_stray` 10 V, the stray-voltage level of IEEE Std 1695-2016. The cap has no lower bound (a neutral at 0 V meets it), is verified and counted as an upper voltage bound (`n_vmax_active`), enters `opf_class` and the OPF evaluation, and gives the factor graph's `bounded_pair` edges from each capped neutral to ground. On a four-wire LV test feeder with 15 kW of single-phase PV on one bus, the uncapped optimum leaves that bus's neutral 12.3 V above earth with every phase voltage within its bounds; capped at 10 V, the OPF curtails until the neutral sits at the cap, and the dispatch verifies (`tests/test_opf_verify.py`).

**Verification.** A solved dispatch is set on the PV units, wind units and dispatchable generators in OpenDSS, with the storage units still at their set-points, and the power flow is solved with the controls off. The label is `verified` when every load and generator delivers its set point, every node voltage equals the OPF's within 1e-6 per unit of its base, no bounded voltage (above: phase to neutral, to ground or to phase, and a capped neutral to ground) exceeds its bounds by more than 1e-6 per unit of its nominal voltage (line-to-neutral for a capped neutral), no coil of a transformer the OPF bounds carries more than its share of the rating, no conductor of a line or switch the OPF bounds carries more than its ampacity, and no PV or wind unit delivers more apparent power than its inverter rating, either by more than 1e-6 of it. Ipopt runs with its bounds unrelaxed (`bound_relax_factor` 0): its default relaxes every bound by 1e-8 of its size (at least 1), which would let an inverter far below the power base exceed its rating by a relative 1e-8 (s_base/S)². On a network with regulators or switched capacitors, the label is the optimum at the scenario's taps and steps; one more solve with the controls on tells whether they would hold that state at the solved dispatch (`opf_meta.controls_hold`). The limits active at the solution are counted (`n_vmin_active`, `n_vmax_active`, `n_rating_active`).

**Labels.** A row is an OPF label when its status is `Solve_Succeeded` or `fixed_feasible` and its dispatch is `verified`. Only labels have rows in `opf/opf_der` and `opf/opf_node_results`, a curtailment and active-limit counts; a solve whose dispatch fails the verification keeps its `opf_meta` row with its diagnostics (`verify_reason`, `verify_max_dv_pu`, `verify_max_bound_excess_pu`, `objective`, `source_p_w`, `iterations`, `t_solve_s`, `opf_start`). The splits, the evaluation, the factor-graph view and the statistics read the labels alone (`is_opf_label` and `opf_label_mask` in `gridfm_datakit_distr.opf.support`). The renewable curtailment of a label is `curtailment_w = Σ (min(p_avail, s_rated) − p_opf)` over its PV and wind units: the active power the OPF leaves unused of what each inverter could inject. With an inverter rated below its panels (`pv.inverter_kva_per_kwp` below 1), the power clipped at the rating is the hardware's and is not curtailment; a unit without available power counts 0, so a `fixed_feasible` label curtails nothing. The power flow injects `min(p_avail, s_rated)` too, as trips and voltage controls cannot be set with the OPF ([Configuration](config.md#pv)), so the curtailment is also the power flow's dispatch minus the OPF's.

## Scope

The generator inventory comes from the variant. A generator already present in the input circuit
remains outside the OPF's scope even if its name begins with `pv_`, `wind_`, `bess_` or `dg_`.
For an inverter with zero availability, both active and reactive power are fixed at zero,
including when its reactive threshold is zero.

The OPF covers networks of lines, switches, transformers, capacitors and reactors fed by one voltage source, with loads, PV units, wind units, storage units and dispatchable generators connected in wye or delta on one to three phases. This covers every network in the catalog. Regulators and switched capacitors are held at the scenario's state. In a zone without a ground reference (fed through a delta or ungrounded winding, with no grounded element), a bus without a neutral is bounded on its phase-to-phase voltages, those its delta loads see, at the same per-unit limits of the nominal phase-to-phase voltage; its voltages to ground are held by nothing a dispatch controls. In such a zone that only OpenDSS's anti-float admittance of the transformer windings ties to ground (bus 610 of IEEE 123, behind a delta-delta transformer), the voltage to ground is moreover a numerical convention: the verification compares the voltages relative to the zone's first node, at the same 1e-6 pu, and the nodes are marked `ground_by_convention` in `variants/nodes`. Finding these zones needs every power-delivery element's primitive admittance, so the bounds are those of the model at the scenario's network state. A network with a section no source reaches (a zone floating behind open elements, with no transformer winding in it), or with a PV system, an OpenDSS `Storage` element or a generator other than the PV units, wind units, storage units and dispatchable generators, keeps its power-flow labels and gets the status `not_supported` with the reason, per scenario (`opf_meta.opf_message`) and once in `manifest.json` (`networks[].opf_not_supported`).

**Zones tied to ground by line capacitance.** Behind its delta-delta substation, IEEE 37's three-wire feeder (37 buses, all loads delta) is tied to ground only by its cables' capacitance: 8.7e-4 S, against 2.6e-6 S of anti-float terms. The voltages to ground there are physical, if weakly held: they are verified as they are (no common mode removed) at the same 1e-6 pu, and not marked `ground_by_convention`; they are bounded phase to phase, as in any zone without a ground reference. Their common mode hangs on that weak shunt alone. Ipopt scales each current-law row down to a largest gradient of 100 before asking it to meet its tolerance, so rows of series admittances up to 7.8e4 pu (IEEE 37, power base 100 kVA) do not see a common-mode error below 2.6e-6 pu: written as they are, 2 of 150 IEEE 37 labels failed the verification, by up to 9e-6 pu, all of it common mode. One row of each such zone is therefore the zone's net current over its common-mode self-admittance, an exact combination of its rows (series admittances and delta branches cancel in it) whose residual is the common-mode error itself, which Ipopt's tolerance then holds at 1e-9 pu. A network without such a zone solves the same NLP as before.

On IEEE 37, bus 799, the primary of the open-delta regulators, lies in the zone (a jumper joins their common phase to bus 799r): the regulators' boost of the downstream phase-to-phase voltages shifts its phase-to-ground voltages against the common mode the cables hold, to 0.87 pu in the compiled case, where no dispatch can move them. Up to generator 2.2.0 these voltages were bounded phase to ground: a class-B scenario whose violation sat there ended `Infeasible_Problem_Detected`, and its class and the statistics counted the violation of a voltage no load or winding of the zone sees. Measured on IEEE 37 when these zones were first covered (PV, storage, dispatchable generators out of service in up to a third of the draws, uniform PV reactive power, unbalanced source, economic and sampled linear and quadratic costs; 1 150 scenarios in five configurations, `no_free_variable` scenarios left out of class B), with those bounds:

| Limits | Scenarios | Class A labelled | Class B labelled | Labels verified | Feasible in `evaluate_opf_scenario` | Solve time (median, p95) |
|---|---|---|---|---|---|---|
| 0.94 to 1.10 (default) | 1 050 | 553 of 553 | 396 of 450 | all, \|ΔV\| ≤ 1.6e-9 pu | all | 0.14 s, 0.38 s |
| 0.95 to 1.05 (ANSI A) | 100 | 26 of 26 | 22 of 74 | all, \|ΔV\| ≤ 1.1e-9 pu | all | 0.08 s, 0.14 s |

Every class-B scenario left `Infeasible_Problem_Detected` at the default limits, and 49 of the 52 at ANSI A, had bus 799 outside its bounds in its own power flow.

The same 300 scenarios per limit set (one variant; `pv.penetration` 0.6 with `kwp` uniform on 5 to 60; `storage.share` 0.5; `dg.availability` 0, 0.5 or 1 with probabilities 0.3, 0.3 and 0.4; `scenarios.source_unbalance` uniform on 0 to 0.02; `sampled` costs; seed 7), bounded phase to ground and then phase to phase:

| Limits | Bounds | Class A | Class B (labelled, infeasible) | Labels verified | Feasible in `evaluate_opf_scenario` | Solve time (median, p95) |
|---|---|---|---|---|---|---|
| 0.94 to 1.10 (default) | phase to ground | 146 | 154 (127, 27) | 273 of 273, \|ΔV\| ≤ 1.6e-9 pu | 273 | 0.053 s, 0.28 s |
| 0.94 to 1.10 (default) | phase to phase | 191 | 109 (101, 8) | 292 of 292, \|ΔV\| ≤ 1.6e-9 pu | 292 | 0.050 s, 0.068 s |
| 0.95 to 1.05 (ANSI A) | phase to ground | 71 | 229 (92, 137) | 163 of 163, \|ΔV\| ≤ 1.6e-9 pu | 163 | 0.076 s, 0.45 s |
| 0.95 to 1.05 (ANSI A) | phase to phase | 144 | 156 (93, 63) | 237 of 237, \|ΔV\| ≤ 1.6e-9 pu | 237 | 0.050 s, 0.28 s |

Scenario by scenario at the default limits, 46 move from class B to A (one of them infeasible before), 18 more infeasible ones solve in class B, one moves from A to B (the c–a voltage of the delta loads at buses 711, 740 and 741 below the limit, their voltages to ground within it) and solves, and 8 stay infeasible: 6 with the phase-to-phase voltages of bus 799, the regulators' primary, below the limit, one with undervoltages downstream only and one at a rating. At ANSI A, 75 move from B to A (10 of them infeasible before), 65 more infeasible ones solve in class B, two move from A to B and solve, one solved scenario becomes infeasible, and 63 end infeasible: 35 with the source bus itself (grounded, upstream of the substation) outside the limits, 18 more with bus 799's phase-to-phase voltages below them, 5 with undervoltages downstream only and 5 at a rating. Against the phase-to-phase bounds, 62 of the 273 labels made with the bounds to ground at the default limits, and 89 of 163 at ANSI A, are infeasible: their delta loads see phase-to-phase overvoltages of up to 0.021 pu, which the voltages to ground, offset by the common mode the cables hold, did not show.

## Statuses

`opf_meta.opf_status`, one row per scenario, nothing dropped:

| Status | Meaning |
|---|---|
| `Solve_Succeeded` | solved: a label when `verified` |
| `fixed_feasible` | class A with every PV and wind unit fixed (none placed, or no available power and no reactive range) and no dispatchable generator in service: nothing can move, the NLP's equations are the power flow's and its solution meets every bound, so the power flow is the label (every unit at 0, the power flow's voltages), verified in OpenDSS; not solved (`iterations` 0, `opf_start` null), e.g. at night without dispatchable generators |
| another Ipopt status | e.g. `Infeasible_Problem_Detected` (no dispatch meets the limits: a violation the PV and wind units and dispatchable generators cannot remove), `Maximum_WallTime_Exceeded` (`opf.time_limit_s`), `Solved_To_Acceptable_Level`: not a label |
| `not_supported` | the network is outside the scope above |
| `no_pf_label` | the scenario's power flow gave no label (not converged, or off its set points); not solved |
| `no_free_variable` | class B with every PV and wind unit fixed (none placed, or no available power and no reactive range) and no dispatchable generator in service (none placed, or all with availability 0): nothing can move to remove the violation, e.g. at night when charging storage pulls the voltages below their limits; not solved. A class-A scenario in that case is `fixed_feasible` |
| `error` | building, solving or verifying raised; the message is in `opf_message` |

`opf_class` says what the OPF had to do: `A` when the uncontrolled power flow already keeps the voltages within the limits, every coil of the transformers within its share of the rating and every conductor of the rated lines and switches within its ampacity (with `economic` the OPF then keeps the PV and wind units at their available power and moves the reactive power to reduce the losses), `B` when it does not, `C` without a power-flow label.

[`stats`](cli.md#stats) summarises `opf_meta` per network: statuses, classes, verification,
whether the controls hold, the labels' active bounds and curtailment, and solve times, printed and
in `stats/stats.json` (`opf`).

A class-A scenario has a feasible point by construction (its power flow), yet a few end unsolved:
in the campaign on the default configuration (before generator 0.3.0.dev3, with the load scale
U(0.2, 1.2)), 6 of 6 986 class-A scenarios ended at the iteration
limit, at an acceptable level or with `Feasible_Point_Found`: on IEEE 123 (3) and a CSIRO feeder
(1), all at night with no PV power available, so that nothing can move and the problem is the power
flow's own equations, and on IEEE 8500 (2). Since generator 0.3.0.dev15 the night ones are
`fixed_feasible` and carry their power flow as the label; the others are recorded with their
status and carry no OPF label.

## Reproducibility

The general rules are in [Scenarios](scenarios.md#seeds-and-reproducibility). On one machine
the OPF labels are the same whatever the number of processes or the thread count of the linear
algebra (OpenBLAS at 1 or 6 threads: identical voltages and dispatches, measured on two machines);
`opf_meta.t_solve_s` is a wall time and differs.

Across machines the numbers agree within the solvers' accuracy, not bit for bit. Measured between
a desktop (Intel i5-9400F) and a cluster node (Intel Xeon Gold 6530) with identical library
versions: OPF dispatches that both machines solve within 2e-8 of the largest voltage, 1e-5 W in the
objective and 3e-7 W per PV unit, well inside the 1e-6 pu verification. Rare borderline OPF solves
can end with a different status. Before the source rows were written in impedance form (generator
0.3.0.dev2), 3 of 11 hard EDP rural scenarios ended `Solve_Succeeded` on one machine and
`Infeasible_Problem_Detected` or `Solved_To_Acceptable_Level` on the other; since, the EDP rural
scenarios of that comparison end `Solve_Succeeded` on both, though not always from the same start
or in the same number of iterations: the solver's path still depends on the machine. Rows that do
not end `Solve_Succeeded` and verified are recorded with their status and never become labels, so a regenerated
dataset can differ from the original in which of such borderline scenarios carry OPF labels.

`opf.time_limit_s` is a wall-clock limit, so a solve that ends with
`Maximum_WallTime_Exceeded` depends on the machine and its load. Such scenarios carry that status
and no label; a flat start that ends so is not solved again from the power flow, which could
take as long again. The iteration limit (3000 Ipopt iterations, not configurable) is the deterministic
bound.
