# Third-party code

Code adapted from other projects, with its origin, licence and changes. Each adapted file says so
in its docstring.

| File | Origin | Licence | Changes |
|---|---|---|---|
| `gridfm_datakit_distr/config/value_spec.py` | [gridfm-datakit](https://github.com/gridfm/gridfm-datakit) `gridfm_datakit/utils/value_spec.py`, commit 1b974c0 | Apache License 2.0 | typed for `mypy --strict`; path-less parser `parse_spec`; `to_config` |
| `tests/test_value_spec.py` | gridfm-datakit `tests/test_value_spec.py`, commit 1b974c0 | Apache License 2.0 | imports and paths adapted; tests of the additions |
| `gridfm_datakit_distr/io/datakit_columns.py` | gridfm-datakit `gridfm_datakit/utils/column_names.py` (column lists, verbatim), `gridfm_datakit/save.py` (`INT_COLUMNS`, the `scenario` and `scenario_partition` columns) and `gridfm_datakit/utils/utils.py` (`n_scenario_per_partition`), commit 1b974c0 | Apache License 2.0 | lists unchanged; constants named; `FILES` added |

The Apache License 2.0 text is in `LICENSE`. If the project's own licence changes, a copy of the
Apache License 2.0 stays with these files.

# Third-party data

Numbers derived from other parties' data. Only the derived numbers are in this repository.

| File | Origin | Licence | Derivation |
|---|---|---|---|
| `gridfm_datakit_distr/variants/upstream.py` (`RATING_COUNTS`) | SP Electricity North West Open Data Portal: the distribution-transformer capacity register (`sp-enw-capacity-distribution-tx`) and the smart-meter installation counts per substation (`smart-meter-installation`), both published under CC BY 4.0 | CC BY 4.0 | the two joined on the substation number; single-transformer substations with a customer count, ratings of 25 kVA and above; counted per rating and per octave of the customer count |

# External data fetched at runtime

Nothing of these is shipped in the package: `fetch` downloads them, with checksums, into a local
cache, and a generated dataset records what it used.

- **Catalog network models** (sources `epri_ieee`, `csiro_enwl`, `edp`): each source's licence and
  citation are in [docs/manual/networks.md](docs/manual/networks.md) and in the passport of every
  network (`catalog/passports/` of a dataset).
- **PVGIS 5.3** (European Commission, Joint Research Centre), only with
  `scenarios.pv_profile.provider: pvgis`: PVGIS outputs are distributed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (European Commission reuse policy,
  Decision 2011/833/EU); attribution "PVGIS © European Communities, 2001-2026". The hourly series
  of `seriescalc` are computed from:
  - **PVGIS-SARAH3**, satellite solar radiation from EUMETSAT's Satellite Application Facility on
    Climate Monitoring (CM SAF; SARAH-3, https://doi.org/10.5676/EUM_SAF_CM/SARAH/V003), free and
    open under EUMETSAT's data policy, with acknowledgement of EUMETSAT/CM SAF;
  - **PVGIS-ERA5** (radiation where SARAH3 does not reach) and ERA5 meteorology, reanalysis of
    ECMWF for the Copernicus Climate Change Service, under the Copernicus Products Licence:
    worldwide, royalty-free, commercial and non-commercial use, with attribution to Copernicus and
    ECMWF ("Contains modified Copernicus Climate Change Service information") and no suggestion
    of endorsement.

  A dataset with PVGIS series names them in `manifest.json` (`networks[].pvgis`), its card and
  `croissant.json` (licence and citations).
